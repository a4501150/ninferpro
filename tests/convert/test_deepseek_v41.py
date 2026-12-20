from __future__ import annotations

import json
import struct

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models

from tools.convert import deepseek_v41


def _config(**overrides) -> dict:
    config = {
        "vocab_size": 5,
        "engram_layer_ids": [1],
        "engram_num_embeddings": [3],
        "engram_max_ngram_size": 3,
        "engram_n_heads": 2,
        "engram_head_dim": 256,
        "engram_vocab_size": 101,
        "engram_pad_id": 0,
        "engram_compressed_vocab_size": 4,
    }
    config.update(overrides)
    return config


def _tokenizer_json() -> bytes:
    tokenizer = Tokenizer(models.WordLevel(
        vocab={"<pad>": 0, "A": 1, "a": 2, "b": 3, "c": 4}, unk_token="<pad>"))
    tokenizer.decoder = decoders.Fuse()
    return tokenizer.to_str().encode()


def test_engram_hash_meta_serializes_the_reference_layout():
    config = _config()
    meta = deepseek_v41._engram_hash_meta(config, _tokenizer_json())
    magic, version, vocab, layers, ngram, heads, compressed, pad, cols = struct.unpack_from(
        "<8sIIIIIIII", meta, 0)
    assert (magic, version, vocab, layers, ngram, heads, compressed, pad, cols) == (
        b"INFXENGM", 1, 5, 1, 3, 2, 4, 0, 4)
    cursor = 40
    assert struct.unpack_from("<Q", meta, cursor)[0] == 3
    cursor += 8
    token_map = struct.unpack_from("<5I", meta, cursor)
    cursor += 5 * 4
    # "A" and "a" normalize to the same key; "<pad>" stays its own key.
    assert token_map[0] == 0 and token_map[1] == token_map[2]
    assert len(set(token_map)) == 4
    multipliers = struct.unpack_from("<3Q", meta, cursor)
    assert all(value & 1 for value in multipliers)
    cursor += 3 * 8
    primes = struct.unpack_from("<4Q", meta, cursor)
    assert all(deepseek_v41._is_prime(value) for value in primes)
    assert len(set(primes)) == 4
    cursor += 4 * 8
    offsets = struct.unpack_from("<4Q", meta, cursor)
    assert offsets == (0, primes[0], primes[0] + primes[1], primes[0] + primes[1] + primes[2])


def test_engram_hash_meta_rejects_a_tokenizer_with_another_compressed_vocab():
    with pytest.raises(ValueError, match="compresses to"):
        deepseek_v41._engram_hash_meta(_config(engram_compressed_vocab_size=5), _tokenizer_json())


def test_engram_volume_interleaves_fp8_rows_and_e8m0_scales(tmp_path):
    config = _config()
    rows, dim, scales = 3, 256, 8
    weight = torch.arange(rows * dim, dtype=torch.int64).remainder(251).to(torch.uint8).reshape(rows, dim)
    scale = torch.arange(rows * scales, dtype=torch.uint8).reshape(rows, scales)
    shard = tmp_path / "model-00047-of-00048.safetensors"
    save_file({
        "layers.1.engram.embed.weight": weight.view(torch.float8_e4m3fn),
        "layers.1.engram.embed.scale": scale.view(torch.float8_e8m0fnu),
    }, shard)
    assert deepseek_v41.engram_volume_sources(config, tmp_path) == [shard]
    volume = tmp_path / "table.engram"
    report = deepseek_v41.write_engram_volume(config, tmp_path, volume)
    assert report == {"layers": 1, "rows": rows, "bytes": 256 + rows * (dim + scales)}
    data = volume.read_bytes()
    magic, version, layers, head_dim, block_size = struct.unpack_from("<8sIIII", data, 0)
    assert (magic, version, layers, head_dim, block_size) == (b"INFXENGV", 1, 1, dim, 32)
    header_rows = struct.unpack_from("<8Q", data, 24)
    offsets = struct.unpack_from("<8Q", data, 88)
    assert header_rows[0] == rows and offsets[0] == 256
    for row in range(rows):
        at = offsets[0] + row * (dim + scales)
        assert data[at:at + dim] == weight[row].numpy().tobytes()
        assert data[at + dim:at + dim + scales] == scale[row].numpy().tobytes()
    with pytest.raises(FileExistsError, match="already exists"):
        deepseek_v41.write_engram_volume(config, tmp_path, volume)


def test_engram_volume_rejects_missing_official_shards(tmp_path):
    config = _config()
    save_file({"layers.1.engram.embed.weight": torch.zeros(3, 256, dtype=torch.uint8).view(torch.float8_e4m3fn)},
              tmp_path / "model.safetensors")
    with pytest.raises(FileNotFoundError, match="missing Engram tensors"):
        deepseek_v41.engram_volume_sources(config, tmp_path)
