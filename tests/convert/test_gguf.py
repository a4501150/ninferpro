from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")

from tools.convert.qwen_common import qwen35_vision_name_map
from tools.convert.sources.gguf import GGUFSource, HFAliasSource


def _write_gguf(path, tensors: dict[str, np.ndarray]) -> None:
    writer = gguf.GGUFWriter(str(path), "test")
    for name, array in tensors.items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_gguf_source_reads_full_and_partial_ranges(tmp_path):
    matrix = np.arange(24, dtype=np.float32).reshape(6, 4)
    vector = np.arange(5, dtype=np.float32) - 2.0
    path = tmp_path / "model.gguf"
    _write_gguf(path, {"matrix": matrix, "vector": vector})

    with GGUFSource(path) as source:
        assert source.has("matrix") and not source.has("missing")
        info = source.describe("matrix")
        assert info.shape == (6, 4)
        assert info.dtype == "F32"

        full = source.read_flat("matrix")
        assert torch.equal(full, torch.from_numpy(matrix.reshape(-1)))

        # a partial range spanning part of one row and part of the next
        partial = source.read_flat("matrix", 5, 11)
        assert torch.equal(partial, torch.from_numpy(matrix.reshape(-1)[5:11]))

        # 1D tensor, single-element range (the exact shape recipe.prepare()'s
        # preflight validation uses)
        one = source.read_flat("vector", 0, 1)
        assert torch.equal(one, torch.from_numpy(vector[:1]))

        with pytest.raises(ValueError):
            source.read_flat("matrix", 0, 100)
        with pytest.raises(ValueError):
            source.describe("missing")

    names = dict((n, s) for n, s, _ in GGUFSource(path).list_tensors())
    assert names == {"matrix": (6, 4), "vector": (5,)}


def test_gguf_source_empty_range_returns_empty_tensor(tmp_path):
    path = tmp_path / "model.gguf"
    _write_gguf(path, {"vector": np.arange(4, dtype=np.float32)})
    with GGUFSource(path) as source:
        empty = source.read_flat("vector", 2, 2)
        assert empty.numel() == 0


def test_hf_alias_source_name_map_and_missing_name(tmp_path):
    path = tmp_path / "model.gguf"
    _write_gguf(path, {"blk.0.attn_q.weight": np.ones((2, 3), dtype=np.float32)})
    with GGUFSource(path) as source:
        alias = HFAliasSource(
            source, {"model.layers.0.self_attn.q_proj.weight": "blk.0.attn_q.weight"}
        )
        assert alias.has("model.layers.0.self_attn.q_proj.weight")
        assert not alias.has("model.layers.0.self_attn.k_proj.weight")
        assert alias.describe("model.layers.0.self_attn.q_proj.weight").shape == (2, 3)
        values = alias.read_flat("model.layers.0.self_attn.q_proj.weight")
        assert torch.equal(values, torch.ones(6))

        with pytest.raises(ValueError, match="no GGUF tensor mapped"):
            alias.read_flat("model.layers.0.self_attn.k_proj.weight")


def test_hf_alias_source_transform_and_shape_override(tmp_path):
    path = tmp_path / "model.gguf"
    _write_gguf(path, {"blk.0.attn_norm.weight": np.full(4, 0.5, dtype=np.float32)})
    with GGUFSource(path) as source:

        def shift_up(values, shape):
            return values + 1.0, shape

        alias = HFAliasSource(
            source,
            {"model.layers.0.input_layernorm.weight": "blk.0.attn_norm.weight"},
            transforms={"model.layers.0.input_layernorm.weight": shift_up},
            shapes={"model.layers.0.input_layernorm.weight": lambda s: (2, s[0] // 2)},
        )
        values = alias.read_flat("model.layers.0.input_layernorm.weight")
        assert torch.equal(values, torch.full((4,), 1.5))
        # a bounded sub-range of the transformed values, not just the whole tensor
        partial = alias.read_flat("model.layers.0.input_layernorm.weight", 1, 3)
        assert torch.equal(partial, torch.full((2,), 1.5))
        assert alias.describe("model.layers.0.input_layernorm.weight").shape == (2, 2)


def test_hf_alias_source_transform_cache_is_per_thread(tmp_path):
    # Parallel conversion workers each produce one transformed tensor while
    # another worker produces a different one, chunk by chunk. Neither may read
    # the other's cached values or evict them (which would re-decode the whole
    # tensor for every chunk).
    path = tmp_path / "model.gguf"
    _write_gguf(
        path,
        {
            "blk.0.attn_norm.weight": np.full(64, 0.5, dtype=np.float32),
            "blk.1.attn_norm.weight": np.full(64, -0.5, dtype=np.float32),
        },
    )
    names = {
        "model.layers.0.input_layernorm.weight": "blk.0.attn_norm.weight",
        "model.layers.1.input_layernorm.weight": "blk.1.attn_norm.weight",
    }
    expected = {
        "model.layers.0.input_layernorm.weight": 1.5,
        "model.layers.1.input_layernorm.weight": 0.5,
    }
    decodes = []

    def shift_up(values, shape):
        decodes.append(shape)
        return values + 1.0, shape

    with GGUFSource(path) as source:
        alias = HFAliasSource(source, names, transforms={name: shift_up for name in names})
        barrier = threading.Barrier(2)

        def read_chunks(name):
            chunks = []
            for begin in range(0, 64, 8):
                barrier.wait()  # both workers read a chunk of their own tensor in lockstep
                chunks.append(alias.read_flat(name, begin, begin + 8))
            return chunks

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = {name: executor.submit(read_chunks, name) for name in names}
            for name, future in results.items():
                for chunk in future.result():
                    assert torch.equal(chunk, torch.full((8,), expected[name]))
    assert len(decodes) == 2


def test_hf_alias_source_composite_stitches_two_tensors(tmp_path):
    slice0 = np.arange(6, dtype=np.float32).reshape(2, 3)
    slice1 = (np.arange(6, dtype=np.float32) + 100).reshape(2, 3)
    path = tmp_path / "model.gguf"
    _write_gguf(path, {"v.patch_embd.weight": slice0, "v.patch_embd.weight.1": slice1})

    def composite(source):
        a = source.read_flat("v.patch_embd.weight").reshape(2, 3)
        b = source.read_flat("v.patch_embd.weight.1").reshape(2, 3)
        stacked = torch.stack([a, b], dim=1)  # (2, 2, 3)
        return stacked.reshape(-1), (2, 2, 3)

    with GGUFSource(path) as source:
        alias = HFAliasSource(source, {}, composites={"patch_embed.weight": composite})
        assert alias.has("patch_embed.weight")
        info = alias.describe("patch_embed.weight")
        assert info.shape == (2, 2, 3)
        values = alias.read_flat("patch_embed.weight").reshape(2, 2, 3)
        assert torch.equal(values[:, 0], torch.from_numpy(slice0))
        assert torch.equal(values[:, 1], torch.from_numpy(slice1))


def test_qwen35_vision_name_map_has_composite_and_no_deepstack_surprises():
    name_map, transforms, shapes, composites = qwen35_vision_name_map(
        2, hidden_size=8, in_channels=3, temporal_patch_size=2, patch_size=4
    )
    assert transforms == {}
    assert shapes == {}
    assert "model.visual.patch_embed.proj.weight" in composites
    assert (
        name_map["model.visual.blocks.0.attn.qkv.weight"] == "v.blk.0.attn_qkv.weight"
    )
    assert name_map["model.visual.merger.norm.weight"] == "v.post_ln.weight"
    assert name_map["model.visual.merger.linear_fc1.weight"] == "mm.0.weight"

    with pytest.raises(ValueError, match="temporal_patch_size"):
        qwen35_vision_name_map(
            1, hidden_size=8, patch_size=4, temporal_patch_size=3
        )
