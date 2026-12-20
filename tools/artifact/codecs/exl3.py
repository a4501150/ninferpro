"""EXL3 ``mul1`` trellis format: exact codec, reference dequantization and validation.

An EXL3 matrix of logical shape ``[n, k]`` (output rows, input columns; the checkpoint stores
its trellis natively with the input axis first) is

    W = diag(suh) H_k W_hat H_n diag(svh)

where ``H`` is the 128 x 128 normalized Sylvester Hadamard matrix, ``suh`` FP16 [k] and ``svh``
FP16 [n] are the per-axis scales, and ``W_hat[k, n]`` is decoded from the packed trellis tiles
(``tools/artifact/layouts.py`` ``exl3_dense_geometry``).

Each 16 x 16 tile is a ring of 256 codebook windows. Position ``i`` advances the bitstream by
``D(i)`` bits: ``K`` for integer bitrates, and ``floor(K) + bit(i & 15, 0xAAAA)`` for the
half-integer rates (mul1 only). Window ``i`` is the 16 ring bits ending at ``S(i) = D(0)+..+D(i)``
(MSB first, tail-biting). Packed tiles hold the ring as little-endian uint16 pairs of 32-bit
words, ring bit 0 at the MSB of word 0; ring position ``i`` holds row-major tile element
``tile_perm()[i]``.

The mul1 codebook value of a 16-bit window ``w`` is
    x = uint32(w * 0x83DCD12D)
    bits = 0x6400 + (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + ((x >> 24) & 0xff)
    value = fp16(bits) * fp16(0x1EEE) + fp16(0xC931)        (one fp16 FMA rounding)
where ``fp16(bits)`` is the half word ``bits`` interpreted as an IEEE binary16 value.

The byte layout and formulas are ExLlamaV3's (MIT); the independent reference used to qualify the
converter and kernels is the format description above, evaluated in NumPy/torch FP64.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..formats import Exl3Mul1Format, get_format
from ..layouts import _format, _shape, exl3_dense_geometry

MUL1_MULTIPLIER = 0x83DCD12D
MUL1_K_INV_BITS = 0x1EEE
MUL1_K_BIAS_BITS = 0xC931
FRAC_MASK = 0xAAAA
TILE_SIDE = 16
TILE_ELEMENTS = TILE_SIDE * TILE_SIDE


def _half_value(bits: int) -> float:
    return float(np.asarray([bits], dtype=np.uint16).view(np.float16)[0])


_MUL1_K_INV = _half_value(MUL1_K_INV_BITS)
_MUL1_K_BIAS = _half_value(MUL1_K_BIAS_BITS)


def step_widths(bits_x2: int) -> np.ndarray:
    """The 256 per-position bit widths D(i)."""

    if bits_x2 <= 0:
        raise ValueError("EXL3 bitrate must be positive")
    if bits_x2 % 2 == 0:
        return np.full(TILE_ELEMENTS, bits_x2 // 2, dtype=np.int64)
    ka = bits_x2 // 2
    return np.array([ka + ((FRAC_MASK >> (i & 15)) & 1) for i in range(TILE_ELEMENTS)], dtype=np.int64)


def ring_words(bits_x2: int) -> int:
    """32-bit words and bytes per tile: R = sum D(i) = 128 * bits_x2 bits."""

    return 4 * bits_x2


def words_per_tile(bits_x2: int) -> int:
    """uint16 words per tile (the last trellis dimension of the stored tensor)."""

    return 8 * bits_x2


def tile_perm() -> np.ndarray:
    """Tile element (row * 16 + col) held at each ring position (ring order)."""

    perm = np.zeros(TILE_ELEMENTS, dtype=np.int64)
    for t in range(32):
        for j in range(8):
            r = (t % 4) * 2 + (j & 1) + (8 if j & 2 else 0)
            c = t // 4 + (8 if j & 4 else 0)
            perm[t * 8 + j] = r * TILE_SIDE + c
    return perm


def tile_ring_index() -> np.ndarray:
    """Inverse of :func:`tile_perm`: ring position of tile element (row * 16 + col)."""

    inv = np.zeros(TILE_ELEMENTS, dtype=np.int64)
    inv[tile_perm()] = np.arange(TILE_ELEMENTS)
    return inv


_TILE_PERM = tile_perm()
_RING_INDEX = tile_ring_index()


def decode_words(windows: np.ndarray) -> np.ndarray:
    """FP16 codebook values for uint16 windows (any shape; only the low 16 bits count)."""

    x = (np.asarray(windows).astype(np.uint64) & 0xFFFF) * np.uint64(MUL1_MULTIPLIER) & np.uint64(0xFFFFFFFF)
    bsum = (
        (x & np.uint64(0xFF))
        + ((x >> np.uint64(8)) & np.uint64(0xFF))
        + ((x >> np.uint64(16)) & np.uint64(0xFF))
        + ((x >> np.uint64(24)) & np.uint64(0xFF))
    ).astype(np.float64)
    return ((1024.0 + bsum) * _MUL1_K_INV + _MUL1_K_BIAS).astype(np.float16)


def unpack_tiles(packed: np.ndarray, bits_x2: int) -> np.ndarray:
    p = np.ascontiguousarray(packed).view(np.uint16).astype(np.uint32)
    leading = p.shape[:-1]
    width = p.shape[-1]
    if width != words_per_tile(bits_x2):
        raise ValueError(f"EXL3 {bits_x2 / 2} bpw tile needs {words_per_tile(bits_x2)} words, found {width}")
    flat = p.reshape(-1, width)
    u32 = flat[:, 0::2] | (flat[:, 1::2] << 16)
    bits = np.unpackbits(u32.astype(">u4").view(np.uint8), axis=1)  # (T, R)
    D = step_widths(bits_x2)
    S = np.cumsum(D)
    R = int(S[-1])
    pos = (S[:, None] - 16 + np.arange(16)[None, :]) % R  # (256, 16)
    out = np.zeros((flat.shape[0], TILE_ELEMENTS), dtype=np.uint16)
    for bit in range(16):
        col = bits[:, pos[:, bit]].astype(np.uint16)
        out |= (col << np.uint16(15 - bit))
    return out.reshape(leading + (TILE_ELEMENTS,))


def pack_tiles(windows: np.ndarray, bits_x2: int) -> np.ndarray:
    """(..., 256) windows -> (..., 8 * bits_x2) uint16 packed tiles (tail-biting)."""

    w = np.asarray(windows).astype(np.int64) & 0xFFFF
    leading = w.shape[:-1]
    flat = w.reshape(-1, TILE_ELEMENTS)
    T = flat.shape[0]
    D = step_widths(bits_x2)
    S = np.cumsum(D)
    R = int(S[-1])
    bits = np.zeros((T, R), dtype=np.uint8)
    for i in range(TILE_ELEMENTS):
        d = int(D[i])
        if d > 16:
            raise ValueError("EXL3 step width exceeds 16 bits")
        for b in range(d):
            bits[:, int(S[i]) - d + b] = (flat[:, i] >> (d - 1 - b)) & 1
    be = np.packbits(bits, axis=1).reshape(T, R // 32, 4)
    u32 = be.copy().view(">u4").reshape(T, R // 32).astype(np.uint32)
    out = np.empty((T, R // 16), dtype=np.uint16)
    out[:, 0::2] = u32 & 0xFFFF
    out[:, 1::2] = u32 >> 16
    return out.view(np.int16).reshape(leading + (R // 16,))


def is_tail_biting(windows: np.ndarray, bits_x2: int) -> bool:
    w = np.asarray(windows).astype(np.int64).reshape(-1, TILE_ELEMENTS) & 0xFFFF
    D = step_widths(bits_x2)
    prev = np.roll(w, 1, axis=1)
    return bool(np.all((w >> D) == (prev & ((1 << (16 - D)) - 1))))


def dequant_rotated(trellis: np.ndarray, bits_x2: int) -> np.ndarray:
    """(k/16, n/16, words) packed trellis -> (k, n) FP16 W_hat (no Hadamards or scales)."""

    t = np.asarray(trellis)
    tk, tn, width = t.shape
    if width != words_per_tile(bits_x2):
        raise ValueError("trellis last dimension differs from the bitrate")
    vals = decode_words(unpack_tiles(t.reshape(tk * tn, width), bits_x2))  # (T, 256) ring order
    tiles = np.empty_like(vals)
    tiles[:, _TILE_PERM] = vals
    return tiles.reshape(tk, tn, TILE_SIDE, TILE_SIDE).transpose(0, 2, 1, 3).reshape(tk * TILE_SIDE, tn * TILE_SIDE)


def sylvester(n: int) -> np.ndarray:
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def hadamard(n: int) -> np.ndarray:
    return sylvester(n) / np.sqrt(n)


def dequant(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, bits_x2: int, *, chunk_n: int = 1024) -> np.ndarray:
    """Exact binary64 logical matrix W[n, k] of one EXL3 dense payload (native trellis [tk, tn])."""

    w = dequant_rotated(trellis, bits_x2).astype(np.float64)  # (k, n)
    k, n = w.shape
    if k % 128 or n % 128:
        raise ValueError("EXL3 dimensions must be multiples of 128")
    H = hadamard(128)
    suh64 = np.asarray(suh, dtype=np.float16).astype(np.float64).reshape(k, 1)
    svh64 = np.asarray(svh, dtype=np.float16).astype(np.float64).reshape(1, n)
    out = np.empty((n, k), dtype=np.float64)
    for begin in range(0, n, chunk_n):
        end = min(n, begin + chunk_n)
        # W = diag(suh) H_k W_hat H_n diag(svh); work on the output column slice.
        slab = w[:, begin:end]
        slab = np.einsum("ij,kjn->kin", H, slab.reshape(k // 128, 128, end - begin)).reshape(k, end - begin)
        slab = slab * suh64
        nb = end - begin
        # Pad the slice to whole 128-column blocks only when chunk_n is 128-aligned; callers pass multiples.
        if nb % 128:
            raise ValueError("chunk_n must be a multiple of 128")
        slab = np.einsum("kbi,ij->kbj", slab.reshape(k, nb // 128, 128), H).reshape(k, nb)
        slab = slab * svh64[:, begin:end]
        out[begin:end] = slab.T
    return out


def validate_mul1_constant(value: int) -> None:
    if int(value) != MUL1_MULTIPLIER:
        raise ValueError(f"EXL3 codebook marker {value:#x} is not mul1 ({MUL1_MULTIPLIER:#x})")


def payload_geometry(format: str | Exl3Mul1Format, shape: Sequence[int]):
    spec = _format(format)
    if not isinstance(spec, Exl3Mul1Format):
        raise ValueError("EXL3 payload requires an exl3_mul1_* format")
    return exl3_dense_geometry(spec, shape)


__all__ = [
    "MUL1_MULTIPLIER", "FRAC_MASK", "TILE_SIDE", "TILE_ELEMENTS",
    "step_widths", "ring_words", "words_per_tile", "tile_perm", "tile_ring_index",
    "decode_words", "unpack_tiles", "pack_tiles", "is_tail_biting", "dequant_rotated",
    "dequant", "sylvester", "hadamard", "validate_mul1_constant", "payload_geometry",
]
