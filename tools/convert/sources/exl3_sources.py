"""EXL3 (ExLlamaV3) matrix and expert-bank sources, imported bit-exactly into ``.infernix``.

A checkpoint stores every EXL3 linear as four tensors under ``<prefix>``: ``.trellis`` int16
``[k/16, n/16, 8 * bits_x2]``, ``.suh`` FP16 ``[k]``, ``.svh`` FP16 ``[n]`` and the ``.mul1``
int32 codebook marker. :class:`Exl3Matrix` exposes the logical ``[n, k]`` matrix (output rows,
input columns) for reference values, and :func:`import_exl3_matrix` writes the stored bytes into
``exl3_mul1_v1``. :class:`Exl3ExpertBank` gathers one layer's expert matrices
(``...experts.E.w1/w2/w3``) into ``exl3_expert_mul1_v1`` records.

Both importers copy the trellis, suh and svh words verbatim; the only bytes they synthesize are
the layout's zero alignment padding. The codec and reference decoder live in
``tools/artifact/codecs/exl3.py``.
"""

from __future__ import annotations

import torch

from tools.artifact.codecs.exl3 import (
    dequant,
    validate_mul1_constant,
    words_per_tile,
)
from tools.artifact.formats import EXL3_FORMATS, Exl3Mul1Format, get_format
from tools.artifact.layouts import exl3_dense_geometry, exl3_expert_geometry

from ..methods import PrepareRequest, PreparedMethod
from .safetensors import SafetensorsSource

_READ_CHUNK_ELEMS = 8 << 20  # 16 MiB of binary16/int16 words per read
_BANK_CHUNK = 8


def format_from_bits_x2(bits_x2: int) -> Exl3Mul1Format:
    for fmt in EXL3_FORMATS.values():
        if fmt.bits_x2 == int(bits_x2):
            return fmt
    raise ValueError(f"unregistered EXL3 bitrate bits_x2={bits_x2}")


def infer_format(store: SafetensorsSource, prefix: str) -> Exl3Mul1Format:
    info = store.describe(prefix + ".trellis")
    if info.dtype != "I16" or not info.shape or info.shape[-1] % 8:
        raise ValueError(f"{prefix}.trellis: not an EXL3 trellis tensor: {info.dtype} {info.shape}")
    return format_from_bits_x2(info.shape[-1] // 8)


def format_for_bits(bits: float | str) -> Exl3Mul1Format:
    """The registered ``exl3_mul1_*`` format of a checkpoint bitrate (2.5, 3, 5, 6 ...)."""

    if isinstance(bits, str):
        name = bits if bits.startswith("exl3_") else f"exl3_mul1_{bits.replace('.', '_')}"
        fmt = get_format(name)
    else:
        name = f"exl3_mul1_{str(float(bits)).rstrip('0').rstrip('.').replace('.', '_')}"
        fmt = get_format(name)
    if not isinstance(fmt, Exl3Mul1Format):
        raise ValueError(f"{fmt.name} is not an EXL3 mul1 format")
    return fmt


def _validate_matrix(store: SafetensorsSource, prefix: str, n: int, k: int,
                     bits_x2: int) -> None:
    """Check one EXL3 linear's four stored tensors and the mul1 codebook marker."""

    if n % 128 or k % 128:
        raise ValueError(f"{prefix}: EXL3 matrix [{n}, {k}] is not 128-aligned")
    trellis = store.describe(prefix + ".trellis")
    expected_trellis = (k // 16, n // 16, words_per_tile(bits_x2))
    if trellis.dtype != "I16" or trellis.shape != expected_trellis:
        raise ValueError(
            f"{prefix}.trellis: expected I16 {expected_trellis}, found {trellis.dtype} {trellis.shape}"
        )
    suh = store.describe(prefix + ".suh")
    if suh.dtype != "F16" or suh.shape != (k,):
        raise ValueError(f"{prefix}.suh: expected F16 [{k}], found {suh.dtype} {suh.shape}")
    svh = store.describe(prefix + ".svh")
    if svh.dtype != "F16" or svh.shape != (n,):
        raise ValueError(f"{prefix}.svh: expected F16 [{n}], found {svh.dtype} {svh.shape}")
    marker = store.describe(prefix + ".mul1")
    if marker.dtype != "I32" or marker.shape != ():
        raise ValueError(
            f"{prefix}.mul1: expected an I32 scalar, found {marker.dtype} {marker.shape}"
        )
    try:
        value = int(store.read_flat(prefix + ".mul1").reshape(()).item()) & 0xFFFFFFFF
        validate_mul1_constant(value)
    except ValueError as error:
        raise ValueError(f"{prefix}.mul1: {error}") from None


def _raw_chunks(store: SafetensorsSource, name: str, elements: int):
    for begin in range(0, elements, _READ_CHUNK_ELEMS):
        end = min(elements, begin + _READ_CHUNK_ELEMS)
        values = store.read_flat(name, begin, end).contiguous()
        yield values.view(torch.uint8).numpy().tobytes()


def _write_tensor(output, store: SafetensorsSource, name: str, offset: int, elements: int) -> None:
    """Copy a stored tensor's raw little-endian words to ``output`` in bounded chunks."""

    cursor = offset
    for raw in _raw_chunks(store, name, elements):
        output.write_bytes(cursor, raw)
        cursor += len(raw)


def _write_matrix_payload(output, store: SafetensorsSource, prefix: str, n: int, k: int,
                          bits_x2: int, base: int) -> int:
    """Write one matrix payload at ``base``; returns its payload byte size."""

    fmt = format_for_bits(bits_x2 / 2)
    geom = exl3_dense_geometry(fmt, (n, k))
    _write_tensor(output, store, prefix + ".trellis", base, k // 16 * (n // 16) * words_per_tile(bits_x2))
    if geom.suh_offset > geom.trellis_bytes:
        output.write_bytes(base + geom.trellis_bytes,
                           bytes(geom.suh_offset - geom.trellis_bytes))
    _write_tensor(output, store, prefix + ".suh", base + geom.suh_offset, k)
    gap = geom.svh_offset - (geom.suh_offset + geom.suh_bytes)
    if gap > 0:
        output.write_bytes(base + geom.suh_offset + geom.suh_bytes, bytes(gap))
    _write_tensor(output, store, prefix + ".svh", base + geom.svh_offset, n)
    return geom.payload_bytes


class Exl3Matrix:
    """One EXL3 linear's logical ``[n, k]`` matrix from a checkpoint (native trellis [k/16, n/16])."""

    def __init__(self, store: SafetensorsSource, prefix: str, shape: tuple[int, int],
                 bits: float | str | Exl3Mul1Format = None):
        self.store = store
        self.prefix = prefix
        self.shape = tuple(shape)
        self.format = bits if isinstance(bits, Exl3Mul1Format) else (
            infer_format(store, prefix) if bits is None else format_for_bits(bits))
        self.label = f"{store.path}:{prefix}"
        self.read_encoded = None
        self.weight_divisor = None
        self.input_divisor = None
        _validate_matrix(store, prefix, self.shape[0], self.shape[1], self.format.bits_x2)

    def values(self, begin: int = 0, end: int | None = None) -> torch.Tensor:
        """Exact binary64 values of the logical [n, k] matrix (reference only; slow)."""

        n, k = self.shape
        elements = n * k
        end = elements if end is None else end
        if begin == 0 and end == elements:
            trellis = self.store.read_flat(self.prefix + ".trellis").numpy()
            suh = self.store.read_flat(self.prefix + ".suh").numpy()
            svh = self.store.read_flat(self.prefix + ".svh").numpy()
            w = dequant(trellis, suh, svh, self.format.bits_x2)
            return torch.from_numpy(w.reshape(-1)[begin:end])
        # Partial reads decode the whole matrix when its storage fits; small matrices only in practice.
        return self.values(0, elements)[begin:end]

    def payload_bytes(self) -> int:
        return exl3_dense_geometry(self.format, self.shape).payload_bytes

    def __repr__(self) -> str:
        return f"Exl3Matrix({self.label}, {self.shape}, {self.format.name})"


class Exl3ExpertBank:
    """One layer's EXL3 routed experts: ``...experts.{e}.w1/w3 [I,H]`` and ``w2 [H,I]``."""

    def __init__(self, store: SafetensorsSource, prefix: str, shape: tuple[int, int, int],
                 bits: float | str | Exl3Mul1Format = None):
        self.store = store
        self.prefix = prefix
        self.shape = tuple(shape)
        self.format = bits if isinstance(bits, Exl3Mul1Format) else (
            infer_format(store, f"{prefix}0.w1") if bits is None else format_for_bits(bits))
        self.label = f"{store.path}:{prefix}[{shape[0]} experts]"
        self.read_encoded = None
        self.weight_divisor = None
        self.input_divisor = None
        experts, hidden, intermediate = self.shape
        if experts <= 0:
            raise ValueError(f"{self.label}: no experts")
        # Validate the first and last expert eagerly; the importer checks each one it writes.
        for e in (0, experts - 1):
            self._validate_expert(e)

    def _validate_expert(self, e: int) -> None:
        _, hidden, intermediate = self.shape
        b = self.format.bits_x2
        leaf = f"{self.prefix}{e}."
        _validate_matrix(self.store, leaf + "w1", intermediate, hidden, b)
        _validate_matrix(self.store, leaf + "w3", intermediate, hidden, b)
        _validate_matrix(self.store, leaf + "w2", hidden, intermediate, b)

    def expert_leaf(self, e: int) -> str:
        return f"{self.prefix}{e}."

    def values(self, begin: int = 0, end: int | None = None) -> torch.Tensor:
        raise ValueError(f"{self.label}: an EXL3 expert bank is imported exactly, never as values")

    def __repr__(self) -> str:
        return f"Exl3ExpertBank({self.label}, {self.shape}, {self.format.name})"


def _validate_dense_request(request: PrepareRequest) -> tuple[Exl3Matrix, Exl3Mul1Format]:
    if len(request.inputs) != 1 or not isinstance(request.inputs[0].source, Exl3Matrix):
        raise ValueError("import_exl3_matrix requires one EXL3 matrix source")
    if request.parameters:
        raise ValueError("import_exl3_matrix accepts no numerical parameters")
    source = request.inputs[0].source
    fmt = get_format(request.target.format)
    if not isinstance(fmt, Exl3Mul1Format):
        raise ValueError("import_exl3_matrix requires an exl3_mul1_* target format")
    if request.target.layout != "exl3_mul1_v1":
        raise ValueError("import_exl3_matrix requires layout exl3_mul1_v1")
    if fmt.name != source.format.name:
        raise ValueError(
            f"{source.label}: target format {fmt.name} differs from source {source.format.name}"
        )
    if tuple(request.target.shape) != source.shape:
        raise ValueError(f"{source.label}: target shape {request.target.shape} differs from {source.shape}")
    return source, fmt


def import_exl3_matrix(request: PrepareRequest) -> PreparedMethod:
    """Write one EXL3 matrix verbatim in ``exl3_mul1_v1`` (trellis, suh, svh + zero padding)."""

    source, fmt = _validate_dense_request(request)
    n, k = source.shape

    def produce(output):
        _write_matrix_payload(output, source.store, source.prefix, n, k, fmt.bits_x2, 0)

    return request.job(produce=produce)


def import_exl3_expert_bank(request: PrepareRequest) -> PreparedMethod:
    """Write one layer's EXL3 experts verbatim as ``exl3_expert_mul1_v1`` records."""

    if len(request.inputs) != 1 or not isinstance(request.inputs[0].source, Exl3ExpertBank):
        raise ValueError("import_exl3_expert_bank requires one EXL3 expert-bank source")
    if request.parameters:
        raise ValueError("import_exl3_expert_bank accepts no numerical parameters")
    source = request.inputs[0].source
    fmt = get_format(request.target.format)
    if not isinstance(fmt, Exl3Mul1Format) or fmt.name != source.format.name:
        raise ValueError(f"{source.label}: target format {request.target.format} differs from {source.format.name}")
    if request.target.layout != "exl3_expert_mul1_v1":
        raise ValueError("import_exl3_expert_bank requires layout exl3_expert_mul1_v1")
    if tuple(request.target.shape) != source.shape:
        raise ValueError(f"{source.label}: target shape {request.target.shape} differs from {source.shape}")
    geom = exl3_expert_geometry("exl3_expert_mul1_v1", fmt, source.shape)
    experts, hidden, intermediate = source.shape
    bits_x2 = fmt.bits_x2
    geometry_gate = exl3_dense_geometry(fmt, (intermediate, hidden))
    geometry_down = exl3_dense_geometry(fmt, (hidden, intermediate))
    zero_record = bytes(geom.record_stride)

    def produce(output):
        for first in range(0, experts, _BANK_CHUNK):
            count = min(_BANK_CHUNK, experts - first)
            blob = bytearray(zero_record) * count
            for i in range(count):
                e = first + i
                leaf = source.expert_leaf(e)
                source._validate_expert(e)
                base = i * geom.record_stride
                for role, offset, matrix_shape, g in (
                    ("w1", geom.gate_offset, (intermediate, hidden), geometry_gate),
                    ("w3", geom.up_offset, (intermediate, hidden), geometry_gate),
                    ("w2", geom.down_offset, (hidden, intermediate), geometry_down),
                ):
                    prefix = leaf + role
                    n, k = matrix_shape
                    _write_tensor_into(blob, source.store, prefix + ".trellis", base + offset,
                                       k // 16 * (n // 16) * words_per_tile(bits_x2))
                    _write_tensor_into(blob, source.store, prefix + ".suh", base + offset + g.suh_offset, k)
                    _write_tensor_into(blob, source.store, prefix + ".svh", base + offset + g.svh_offset, n)
            output.write_bytes(first * geom.record_stride, bytes(blob))

    return request.job(produce=produce)


def _write_tensor_into(buffer: bytearray, store: SafetensorsSource, name: str, offset: int,
                       elements: int) -> None:
    """Copy a stored I16/F16 tensor's raw words into ``buffer`` at byte ``offset``."""

    cursor = offset
    for raw in _raw_chunks(store, name, elements):
        buffer[cursor : cursor + len(raw)] = raw
        cursor += len(raw)


__all__ = [
    "Exl3Matrix", "Exl3ExpertBank", "format_for_bits", "format_from_bits_x2", "infer_format",
    "import_exl3_matrix", "import_exl3_expert_bank",
]
