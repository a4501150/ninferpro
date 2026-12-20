"""Convert explicitly selected local weights into a Infernix v3 artifact."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
import sys
from collections.abc import Mapping

from .official_recipes import RECIPES
from .pipeline import convert
from .proposal import DEFAULT_RANKING, add_official_proposal
from . import deepseek_v41, glm5_next, qwen4
from .recipe import Recipe
from .sources.safetensors import SafetensorsSource


def _open_named_source(path: Path):
    if path.suffix == ".gguf":
        from .sources.gguf import GGUFSource

        return GGUFSource(path)
    return SafetensorsSource(path)


class SourceInputs(Mapping):
    """Named optional sources are opened only when a recipe or component requests one."""

    def __init__(self, base, paths, stack):
        self._sources = {"base": base}
        self._paths = dict(paths)
        self._stack = stack

    def __getitem__(self, name):
        if name not in self._sources:
            if name not in self._paths:
                raise ValueError(
                    f"selected recipe requires source {name!r}; provide --source {name}=PATH"
                )
            self._sources[name] = self._stack.enter_context(
                _open_named_source(self._paths[name])
            )
        return self._sources[name]

    def __iter__(self):
        return iter(dict.fromkeys((*self._sources, *self._paths)))

    def __len__(self):
        return len(set(self._sources) | set(self._paths))

    def provenance(self):
        return {
            name: {"path": str(source.path)} for name, source in self._sources.items()
        }


def _pairs(values, label):
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError(f"{label} requires unique NAME=PATH entries")
        result[name] = Path(path)
    return result


def _recipe_parts(value: str):
    """Split a FILE[:function] recipe reference.

    Only a colon followed by a bare identifier is the separator; any other colon -
    such as a Windows drive letter, or one inside a POSIX path component - belongs
    to the path."""
    filename, separator, function = value.rpartition(":")
    if not separator or not function.isidentifier():
        return value, "configure"
    return filename, function


def _function(value: str):
    if value in RECIPES:
        return RECIPES[value]
    filename, function = _recipe_parts(value)
    path = Path(filename).resolve()
    spec = importlib.util.spec_from_file_location("infernix_user_recipe", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load recipe file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    result = getattr(module, function)
    if not callable(result):
        raise TypeError(f"{value}: recipe entry must be callable")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="primary checkpoint/config and default resources",
    )
    parser.add_argument(
        "--recipe",
        required=True,
        help="official name or Python file[:function]; defaults to configure in a file",
    )
    parser.add_argument(
        "--override",
        help="Python configuration applied after the selected recipe and proposal",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="named source such as quantized, dflash or dflash2",
    )
    parser.add_argument(
        "--components",
        default=None,
        help="comma-separated text,vision,mtp,dflash,dflash2 (default: text,vision for a Glm5Next "
        "checkpoint with a vision tower, text otherwise); dflash2 alone writes a Qwen4 or "
        "Glm5Next DFlash2 companion artifact (--model: the target checkpoint)",
    )
    parser.add_argument(
        "--resource",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="override a final frontend resource",
    )
    parser.add_argument(
        "--proposal",
        action="store_true",
        help="include the existing indexed proposal head",
    )
    parser.add_argument("--proposal-rows", type=int, default=131072)
    parser.add_argument("--ranking", type=Path, default=DEFAULT_RANKING)
    parser.add_argument("--name", help="public instance name saved in metadata")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel CPU weight conversion workers (--device cpu only); each of up to "
        "2 x WORKERS objects in flight is held whole in RAM",
    )
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    parser.add_argument("--max-file-bytes", type=int, default=32_000_000_000)
    parser.add_argument(
        "--ngram-out",
        type=Path,
        help="Qwen4 n-gram volume (default: OUT + '.ngram'); it may live on another drive",
    )
    parser.add_argument(
        "--ngram-reuse",
        type=Path,
        help="Qwen4: bind the artifact to this existing volume of the same checkpoint instead of writing one; "
        "a BF16 volume (tools.flash_next.ngram_bf16) binds the unquantized table, checked against the checkpoint's",
    )
    parser.add_argument(
        "--ngram-format",
        choices=("auto", "fp8_e4m3fn", "bf16"),
        default="auto",
        help="Qwen4 n-gram volume format (auto: bf16 for qwen4_35b_a3b_q8, else fp8_e4m3fn)",
    )
    parser.add_argument(
        "--engram-dir",
        type=Path,
        help="DeepSeek-V4.1: directory holding the official Engram shard files "
        "(default: the --model directory; the files may be combined there in place)",
    )
    parser.add_argument(
        "--gguf",
        type=Path,
        action="append",
        default=[],
        metavar="SHARD",
        help="Qwen4 or Glm5Next: import the weights bit-exactly from these GGUF shards (all of one split "
        "model); --model then supplies the config, frontend resources and the tensors the GGUF lacks "
        "(Qwen4's MTP head, Glm5Next's vision tower)",
    )
    parser.add_argument(
        "--gguf-experts",
        type=Path,
        action="append",
        default=[],
        metavar="SHARD",
        help="Glm5Next with --gguf: the routed experts from these GGUF shards (another build of the same "
        "weights, every other tensor of which must equal --gguf's or be its Q8_0 rounding)",
    )
    parser.add_argument(
        "--mmproj",
        type=Path,
        help="Qwen4 with --gguf and the vision component: the vision tower from this BF16 mmproj GGUF",
    )
    args = parser.parse_args(argv)
    paths = _pairs(args.source, "source")
    if "base" in paths:
        raise ValueError("select the base source with --model")
    overrides = _pairs(args.resource, "resource")
    with ExitStack() as stack:
        base = stack.enter_context(SafetensorsSource(args.model))
        sources = SourceInputs(base, paths, stack)
        is_qwen4 = qwen4.is_qwen4(base.config)
        glm = glm5_next.is_glm5_next(base.config)
        deepseek = deepseek_v41.is_deepseek_v41(base.config)
        if args.components is None:
            # A Glm5Next checkpoint keeps its vision tower in the artifact by default; the other
            # families (and a towerless checkpoint) convert the text component alone.
            components = ("text", "vision") if glm and base.has("model.visual.patch_embed.proj.weight") else ("text",)
        else:
            components = tuple(args.components.split(","))
        if args.engram_dir is not None and not deepseek:
            raise ValueError("--engram-dir applies only to DeepSeek-V4.1 EXL3 conversion")
        if deepseek and components not in (("text",), ("dspark",)):
            raise ValueError("DeepSeek-V4.1 converts text or the companion dspark component")
        if len(components) != len(set(components)):
            raise ValueError("components must not repeat")
        companion = "text" not in components
        if companion and not (
            (components == ("dflash2",) and (is_qwen4 or glm))
            or (components == ("dspark",) and deepseek)
        ) or (
            companion
            and (
                args.gguf
                or args.mmproj
                or args.proposal
                or args.ngram_out
                or args.ngram_reuse
                or args.engram_dir
                or overrides
            )
        ):
            raise ValueError(
                "companion conversion supports --components dflash2 (Qwen4/Glm5Next with --source dflash2=PATH) "
                "or --components dspark (DeepSeek-V4.1 embedded MTP); no GGUF, proposal, n-gram, engram, or resource options apply"
            )
        gguf_store = None
        if args.gguf:
            if not (is_qwen4 or glm):
                raise ValueError("--gguf imports Qwen4 or Glm5Next GGUFs; --model must be its checkpoint")
            from .sources.gguf_raw import GgufStore

            gguf_store = stack.enter_context(GgufStore(args.gguf))
        experts_store = None
        if args.gguf_experts:
            if gguf_store is None or not glm:
                raise ValueError("--gguf-experts replaces the routed experts of a Glm5Next --gguf import")
            from .sources.gguf_raw import GgufStore

            experts_store = stack.enter_context(GgufStore(args.gguf_experts))
        mmproj = None
        if args.mmproj is not None:
            if gguf_store is None:
                raise ValueError("--mmproj supplies the vision tower of a --gguf import")
            from .sources.gguf import GGUFSource

            mmproj = stack.enter_context(GGUFSource(args.mmproj))
        ngram_out = None
        engram_out = None
        engram_dir = None
        engram_sources: list[Path] = []
        if companion:
            if deepseek:
                model = deepseek_v41.build_dspark_companion(base)
            else:
                family = glm5_next if glm else qwen4
                model = family.build_dflash2_companion(base, sources["dflash2"])
        elif glm:
            if mmproj is not None or args.ngram_out is not None or args.ngram_reuse is not None:
                raise ValueError("Glm5Next takes no mmproj or n-gram options")
            if gguf_store is not None:
                from . import glm5_next_gguf

                model = glm5_next_gguf.build_model(base, gguf_store, components=components,
                                                   resource_overrides=overrides, experts=experts_store)
            else:
                model = glm5_next.build_model(base, components=components, resource_overrides=overrides)
        elif deepseek:
            if (gguf_store is not None or args.mmproj is not None or args.ngram_reuse is not None
                    or args.proposal):
                raise ValueError(
                    "DeepSeek-V4.1 EXL3 conversion takes no GGUF, mmproj, --ngram-reuse, or proposal options")
            if args.ngram_format != "auto":
                raise ValueError("--ngram-format applies only to Qwen4 n-gram volumes")
            model = deepseek_v41.build_model(base, components=components, resource_overrides=overrides)
            if model.config["engram_layer_ids"]:
                engram_dir = args.engram_dir or base.root
                engram_sources = deepseek_v41.engram_volume_sources(model.config, engram_dir)
                engram_out = args.ngram_out or Path(str(args.out) + ".engram")
                if engram_out.exists():
                    raise FileExistsError(f"Engram volume already exists: {engram_out}")
            elif args.engram_dir is not None or args.ngram_out is not None:
                raise ValueError("this DeepSeek-V4.1 checkpoint has no Engram tables")
        elif is_qwen4:
            # A BF16 volume (or --ngram-format bf16, default for qwen4_35b_a3b_q8) binds the table
            # as its unquantized BF16 rows.
            if args.ngram_reuse is not None:
                ngram_format = qwen4.ngram_volume_format(base, args.ngram_reuse)
                if args.ngram_format != "auto" and args.ngram_format != ngram_format:
                    raise ValueError(
                        f"--ngram-format {args.ngram_format} disagrees with --ngram-reuse volume ({ngram_format})"
                    )
            elif args.ngram_format != "auto":
                ngram_format = args.ngram_format
            else:
                ngram_format = "bf16" if args.recipe == "qwen4_35b_a3b_q8" else "fp8_e4m3fn"
            if gguf_store is not None:
                from . import qwen4_gguf

                if ngram_format == "bf16":
                    raise ValueError("a GGUF import binds its own IQ4_NL volume; give it a BF16 volume at run "
                                     "time with --ngram-volume")
                model = qwen4_gguf.build_model(
                    base, gguf_store, components=components, resource_overrides=overrides, mmproj=mmproj
                )
                table_of = lambda: qwen4_gguf.Iq4NlTable(gguf_store, model.config["ngram_table"]["rows"])
            else:
                model = qwen4.build_model(
                    base, components=components, resource_overrides=overrides, ngram_format=ngram_format
                )
                table_of = lambda: qwen4.ngram_table(base, model.config)
            # The volume id ties the separately placed n-gram volume to this artifact.
            if args.ngram_reuse is not None:
                if args.ngram_out is not None:
                    raise ValueError("--ngram-reuse and --ngram-out are exclusive")
                volume_id = qwen4.read_ngram_volume_id(table_of(), args.ngram_reuse, bf16=ngram_format == "bf16")
                model.config["ngram_table"]["volume_id"] = volume_id.hex()
                ngram_out = None
            else:
                ngram_out = args.ngram_out or Path(str(args.out) + ".ngram")
                if ngram_out.exists():
                    raise FileExistsError(f"n-gram volume already exists: {ngram_out}")
                model.config["ngram_table"]["volume_id"] = os.urandom(16).hex()
        else:
            raise ValueError(
                f"unsupported model architecture {base.config.get('architectures')!r}; "
                "expected a Qwen4, Glm5Next, or DeepSeek-V4.1 checkpoint"
            )
        recipe = Recipe(model)
        _function(args.recipe)(model, recipe, sources)
        if args.proposal:
            add_official_proposal(recipe, ranking=args.ranking, rows=args.proposal_rows)
        if args.override:
            _function(args.override)(model, recipe, sources)

        def progress(index, total, job):
            label = job.parameters[0]
            if len(job.parameters) > 1:
                label += f" (+{len(job.parameters)-1})"
            print(
                f"[{index+1}/{total}] {label}: {job.spec.format} {job.spec.shape}",
                flush=True,
            )

        provenance = {
            "converter": "infernix-v3",
            "recipe": args.recipe,
            "sources": sources.provenance(),
        }
        if gguf_store is not None:
            provenance["gguf"] = [str(path) for path in gguf_store.paths]
        if experts_store is not None:
            provenance["gguf_experts"] = [str(path) for path in experts_store.paths]
        if mmproj is not None:
            provenance["mmproj"] = str(mmproj.path)
        if engram_out is not None:
            provenance["engram_sources"] = [str(path) for path in engram_sources]
        if args.override:
            provenance["override"] = args.override
        if args.proposal:
            provenance["ranking"] = str(args.ranking)
        report = convert(
            model,
            recipe,
            args.out,
            name=args.name,
            provenance=provenance,
            device=args.device,
            rows_per_chunk=args.rows_per_chunk,
            workers=args.workers,
            max_file_bytes=args.max_file_bytes,
            progress=progress,
        )
        print(
            f"wrote {args.out}: {report['objects']} objects, {len(report['files'])} files, {report['seconds']:.1f}s",
            flush=True,
        )
        if is_qwen4 and ngram_out is not None:
            table = model.config["ngram_table"]

            def ngram_progress(index, total):
                print(f"[ngram {index+1}/{total}]", flush=True)

            qwen4.write_ngram_volume(
                table_of(),
                ngram_out,
                bytes.fromhex(table["volume_id"]),
                progress=ngram_progress,
            )
            print(f"wrote {ngram_out}: {table['blocks']} blocks", flush=True)
        if deepseek and engram_out is not None:
            def engram_progress(index, total):
                print(f"[engram {index+1}/{total}] layer {model.config['engram_layer_ids'][index]}", flush=True)

            written = deepseek_v41.write_engram_volume(
                model.config, engram_dir, engram_out, progress=engram_progress)
            print(
                f"wrote {engram_out}: {written['rows']} rows, {written['bytes']} bytes",
                flush=True,
            )


if __name__ == "__main__":
    main()
