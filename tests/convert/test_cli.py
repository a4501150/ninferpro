from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert.__main__ import _recipe_parts


def test_recipe_parts_keeps_path_colons():
    # A Windows drive colon is not the FILE[:function] separator.
    assert _recipe_parts(r"C:\Users\Example User\temp\recipe.py") == (
        r"C:\Users\Example User\temp\recipe.py",
        "configure",
    )
    assert _recipe_parts(r"C:\Users\Example User\temp\recipe.py:custom") == (
        r"C:\Users\Example User\temp\recipe.py",
        "custom",
    )
    assert _recipe_parts("recipe.py") == ("recipe.py", "configure")
    assert _recipe_parts("recipe.py:custom") == ("recipe.py", "custom")
    # A colon inside a POSIX path component stays in the path too.
    assert _recipe_parts("/tmp/col:oned/recipe.py") == (
        "/tmp/col:oned/recipe.py",
        "configure",
    )


def test_cli_custom_sources_method_template_and_shards(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "text_config": {
            "hidden_size": 128,
            "vocab_size": 8,
            "num_hidden_layers": 1,
            "max_position_embeddings": 128,
            "attention_bias": False,
            "eos_token_id": [5],
            "first_k_dense_replace": 1,
            "hc_eps": 1e-6,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hidden_act": "silu",
            "index_head_dim": 16,
            "index_kpool": 4,
            "index_kpool_always_select_tail": True,
            "index_kpool_compress": True,
            "index_n_heads": 2,
            "index_topk": 16,
            "indexer_types": ["full"],
            "intermediate_size": 24,
            "kv_lora_rank": 16,
            "layer_types": ["deepseek_sparse_attention"],
            "linear_attn_config": {
                "num_heads": 2,
                "head_dim": 16,
                "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0,
                "kda_layers": [],
                "full_attn_layers": [0],
            },
            "mhc": True,
            "mla_use_nope": True,
            "mlp_layer_types": ["dense"],
            "moe_intermediate_size": 16,
            "moe_router_dtype": "float32",
            "n_group": 1,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "norm_topk_prob": True,
            "num_attention_heads": 2,
            "num_experts_per_tok": 2,
            "num_key_value_heads": 2,
            "q_lora_rank": 24,
            "qk_head_dim": 16,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 0,
            "rms_norm_eps": 1e-5,
            "routed_scaling_factor": 2.5,
            "scoring_func": "sigmoid",
            "swiglu_limit": 10.0,
            "tie_word_embeddings": False,
            "topk_group": 1,
            "topk_method": "noaux_tc",
            "v_head_dim": 16,
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    for name, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
    }.items():
        (source / name).write_text(json.dumps(value))
    template = tmp_path / "template.jinja"
    template.write_text("custom {{ messages }}")
    recipe = tmp_path / "recipe.py"
    recipe.write_text("""import torch
from tools.convert.sources.logical import array_source

def custom(request):
    return request.job(produce=lambda output: output.write_values(0, request.source.values().to(torch.bfloat16)))

def configure(model, recipe, sources):
    for name, parameter in model.parameters.items():
        value = torch.ones(parameter.shape, dtype=torch.bfloat16)
        recipe.assign(name, source=array_source(value, "my-importer"))
    recipe.assign(("text/token_embedding", "text/layers/0/mlp/gate", "text/layers/0/mlp/up"), method=custom)
    for role, format in zip(("query_down", "latent", "index_key", "index_gate"), ("q4_g64_fp16", "q5_g64_fp16", "q6_g64_fp16", "q8_g32_fp16")):
        recipe.assign("text/layers/0/attention/" + role, format=format, method="grouped_absmax")
""")
    output = tmp_path / "custom.ninfer"
    command = [
        sys.executable,
        "-B",
        "-m",
        "tools.convert",
        "--model",
        str(source),
        "--recipe",
        str(recipe),
        "--out",
        str(output),
        "--name",
        "my-training-run",
        "--resource",
        f"chat_template.jinja={template}",
        "--source",
        f"unused={tmp_path / 'missing'}",
        "--device",
        "cpu",
        "--max-file-bytes",
        "16384",
        "--rows-per-chunk",
        "3",
    ]
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == 0, result.stderr
    with Artifact(output) as artifact:
        assert set(artifact.directory.components) == {"text"}
        assert artifact.directory.metadata == {"name": "my-training-run"}
        assert len(artifact.directory.files) > 1
        resource = artifact.directory.components["text"]["resources"][
            "chat_template.jinja"
        ]
        assert artifact.read_object(resource) == template.read_bytes()
        embedding = binding_parts(
            artifact.directory.bindings["text/token_embedding"], artifact.by_id
        )[0][0]
        assert artifact.read_object(embedding) == b"\x80\x3f" * (8 * 128)
        parents = []
        for role in ("query_down", "latent", "index_key", "index_gate"):
            name = "text/layers/0/attention/" + role
            parents.append(
                binding_parts(artifact.directory.bindings[name], artifact.by_id)[0][0]
            )
        assert len(set(parents)) == 4
        assert [artifact.object(parent).format for parent in parents] == [
            "q4_g64_fp16",
            "q5_g64_fp16",
            "q6_g64_fp16",
            "q8_g32_fp16",
        ]
        gate = binding_parts(
            artifact.directory.bindings["text/layers/0/mlp/gate"], artifact.by_id
        )[0][0]
        up = binding_parts(
            artifact.directory.bindings["text/layers/0/mlp/up"], artifact.by_id
        )[0][0]
        assert gate != up
