"""Source placement rules (docs/maintainer/engine-architecture.md section 8, AGENTS.md).

Family-specific code lives in src/models/<family>/ and tools/convert/<family>*.py; shared code
never includes, names or branches on a family. src/models/registry.* and src/models/shapes.cpp are
the only shared files that name families. Ops identifiers name no model or speculative backend,
and model code, tests and benchmarks reach an Op only through its public contract.

Comments and string literals are stripped before identifiers are matched: help text and messages
may name the models a flag applies to.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP_SUFFIXES = {".h", ".hpp", ".cpp", ".cu", ".cuh", ".inl"}
ACTIVE_FAMILIES = ("qwen4", "glm5_next", "deepseek_v41")
FAMILIES = ACTIVE_FAMILIES
MODEL_INFRA_DIRS = frozenset({"common", "offload", "qwen_common"})
SHARED_DIRS = ("src/runtime", "src/serve", "src/product", "src/core", "src/artifact", "src/text",
               "src/media", "src/ops", "include", "apps")
FAMILY_NAMES = re.compile(r"qwen|flash_?next|27b|35b|glm|deepseek|v41", re.IGNORECASE)
INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)

# The registry is the one models header the Engine reaches a family through.
SHARED_MODEL_INCLUDES = {"models/registry.h"}


def sources(*dirs: str) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        out.extend(p for p in (ROOT / d).rglob("*") if p.suffix in CPP_SUFFIXES)
    return sorted(out)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def strip_cpp(text: str) -> str:
    """Removes comments, string, character and hex literals (raw strings included)."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif c == "R" and text.startswith('R"', i) and (i == 0 or not text[i - 1].isalnum()):
            open_paren = text.find("(", i + 2)
            delimiter = text[i + 2:open_paren]
            close = text.find(")" + delimiter + '"', open_paren)
            i = n if close < 0 else close + len(delimiter) + 2
            out.append('""')
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            out.append('""')
        else:
            out.append(c)
            i += 1
    # Hex literals such as SHA-256's round constants can spell "27b".
    return re.sub(r"\b0[xX][0-9a-fA-F']+", "0", "".join(out))


def includes(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    # Includes inside comments do not count.
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return INCLUDE.findall(text)


def family_of(path: Path) -> str | None:
    parts = path.relative_to(ROOT).parts
    if len(parts) > 2 and parts[0] == "src" and parts[1] == "models" and parts[2] in FAMILIES:
        return parts[2]
    return None


def test_shared_code_includes_no_model_code():
    bad = [f"{rel(p)}: {inc}" for p in sources(*SHARED_DIRS) for inc in includes(p)
           if inc.startswith("models/") and inc not in SHARED_MODEL_INCLUDES]
    assert not bad, "shared code includes model code:\n" + "\n".join(bad)


def test_lower_layers_include_no_runtime_or_serving():
    bad = [f"{rel(p)}: {inc}" for p in sources("src/ops", "src/core", "src/artifact", "include")
           for inc in includes(p)
           if inc.startswith(("runtime/", "serve/", "product/"))]
    assert not bad, "a lower layer includes runtime, serving or product code:\n" + "\n".join(bad)


def test_families_are_independent():
    bad = []
    for p in sources("src/models"):
        own = family_of(p)
        for inc in includes(p):
            for family in FAMILIES:
                if inc.startswith(f"models/{family}/") and family != own:
                    if rel(p).startswith(("src/models/registry", "src/models/shapes.cpp")):
                        continue
                    bad.append(f"{rel(p)}: {inc}")
    assert not bad, "a family (or shared model code) includes another family:\n" + "\n".join(bad)


def test_shared_model_code_is_model_independent():
    bad = []
    for p in sources("src/models/common"):
        bad += [f"{rel(p)}: {inc}" for inc in includes(p)
                if inc.startswith("models/") and not inc.startswith("models/common/")]
        code = strip_cpp(p.read_text(encoding="utf-8", errors="replace"))
        bad += [f"{rel(p)}:{n}: {line.strip()}" for n, line in enumerate(code.splitlines(), 1)
                if FAMILY_NAMES.search(line)]
    assert not bad, "src/models/common depends on or names a family:\n" + "\n".join(bad)


def test_model_code_uses_public_op_contracts():
    private = ("ops/common/", "ops/kernel/", "ops/launcher/")
    bad = []
    for p in sources("src/models"):
        if "/shapes/" in rel(p) or rel(p) == "src/models/shapes.cpp":
            continue
        for inc in includes(p):
            if inc.startswith(private) or inc.endswith("_launch.cuh"):
                bad.append(f"{rel(p)}: {inc}")
    assert not bad, "model code includes private Op headers:\n" + "\n".join(bad)


def test_tests_and_benchmarks_use_public_op_contracts():
    bad = [f"{rel(p)}: {inc}" for p in sources("tests", "bench") for inc in includes(p)
           if inc.startswith(("ops/kernel/", "ops/launcher/"))]
    assert not bad, "a test or benchmark includes a private Op header:\n" + "\n".join(bad)


def test_shared_code_names_no_family():
    bad = []
    for p in sources(*SHARED_DIRS):
        code = strip_cpp(p.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(code.splitlines(), 1):
            if FAMILY_NAMES.search(line):
                bad.append(f"{rel(p)}:{lineno}: {line.strip()}")
    assert not bad, "shared code names a model family:\n" + "\n".join(bad)


def test_ops_name_no_speculative_backend():
    bad = []
    for p in sources("src/ops", "include/infernix/ops"):
        code = strip_cpp(p.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(code.splitlines(), 1):
            if re.search(r"dflash|dspark", line, re.IGNORECASE):
                bad.append(f"{rel(p)}:{lineno}: {line.strip()}")
    assert not bad, "Ops code names a speculative backend:\n" + "\n".join(bad)


def python_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.rsplit(".", 1)[-1] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module.rsplit(".", 1)[-1])
            names.update(alias.name for alias in node.names)
    return names


def test_converter_families_are_independent():
    convert = ROOT / "tools" / "convert"
    modules = {p.stem: p for p in convert.glob("*.py")}
    family_modules = {stem: next(f for f in FAMILIES if stem.startswith(f))
                      for stem in modules if stem.startswith(FAMILIES)}
    bad = []
    for stem, family in family_modules.items():
        for name in python_imports(modules[stem]):
            other = family_modules.get(name)
            if other is not None and other != family:
                bad.append(f"tools/convert/{stem}.py imports {name}")
    assert not bad, "a converter family imports another family:\n" + "\n".join(bad)


def test_cuda_rdc_is_banned():
    cmake_files = [ROOT / "CMakeLists.txt",
                   *(p for d in ("cmake", "src", "apps", "tests", "bench", "tools")
                     for p in (ROOT / d).rglob("*")
                     if p.name == "CMakeLists.txt" or p.suffix == ".cmake")]
    rdc_cmake = re.compile(
        r"CUDA_SEPARABLE_COMPILATION\s+(?:ON|TRUE|1)\b|(?:-rdc|--relocatable-device-code)=true\b",
        re.IGNORECASE,
    )
    bad = []
    for p in sorted(set(cmake_files)):
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            code = line.split("#", 1)[0]
            if rdc_cmake.search(code):
                bad.append(f"{rel(p)}:{lineno}: {code.strip()}")
    extern_device = re.compile(r"\bextern\s+__device__\b")
    for p in sources("src", "include"):
        code = strip_cpp(p.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(code.splitlines(), 1):
            if extern_device.search(line):
                bad.append(f"{rel(p)}:{lineno}: {line.strip()}")
    assert not bad, "CUDA separable compilation (RDC) is banned:\n" + "\n".join(bad)


def test_model_directories_are_registered():
    """Every subdirectory under src/models/ is either a registered family or shared model infra."""
    actual = {p.name for p in (ROOT / "src" / "models").iterdir() if p.is_dir()}
    expected = set(FAMILIES) | MODEL_INFRA_DIRS
    assert actual == expected, (
        f"src/models/ directories {sorted(actual)} differ from registered {sorted(expected)}"
    )


def test_model_families_follow_canonical_layout():
    """Every active model family under src/models/<family>/ follows the canonical layout."""
    required_files = (
        "sources.cmake",
        "config.h",
        "config.cpp",
        "options.h",
        "options.cpp",
        "sampling_defaults.h",
        "weights.h",
        "model.h",
        "load.h",
        "load.cpp",
        "instance.h",
        "instance.cpp",
        "execution/parameters.h",
        "execution/parameters.cpp",
        "execution/forward.h",
        "execution/forward.cpp",
        "program/program.h",
        "program/program.cpp",
        "program/program_impl.h",
        "program/binding.cpp",
        "program/prefill_walk.cpp",
        "program/constraint.cpp",
        "program/score.cpp",
        "program/prefix/state_image.h",
        "program/prefix/state_image.cpp",
        "program/prefix/prefix_program.cpp",
        "shapes/shapes.h",
        "shapes/sources.cmake",
    )
    forbidden_files = (
        "program_sources.cmake",
        "loading_sources.cmake",
        "execution_sources.cmake",
        "instance_sources.cmake",
    )
    bad = []
    for family in ACTIVE_FAMILIES:
        base = ROOT / "src" / "models" / family
        for rel_file in required_files:
            if not (base / rel_file).is_file():
                bad.append(f"src/models/{family}/{rel_file}: missing required family file")
        for rel_file in forbidden_files:
            if (base / rel_file).exists():
                bad.append(f"src/models/{family}/{rel_file}: forbidden split cmake file (use sources.cmake)")
    assert not bad, "model family layout violations:\n" + "\n".join(bad)


def test_model_families_use_shared_cores_and_contracts():
    """Every active family composes shared cores, asserts ModelInstanceContract, and registers uniformly."""
    cmake_text = (ROOT / "src" / "models" / "CMakeLists.txt").read_text(encoding="utf-8")
    registry_incs = set(includes(ROOT / "src" / "models" / "registry.cpp"))
    registry_engine_incs = set(includes(ROOT / "src" / "models" / "registry_engine.cpp"))
    shapes_incs = set(includes(ROOT / "src" / "models" / "shapes.cpp"))

    required_shared_headers = (
        "models/common/prefix/tiered_cache.h",
        "models/common/constraint_table.h",
        "models/offload/expert_placement_runtime.h",
    )
    bad = []
    for family in ACTIVE_FAMILIES:
        family_incs: set[str] = set()
        for p in sources(f"src/models/{family}"):
            family_incs.update(includes(p))
        for hdr in required_shared_headers:
            if hdr not in family_incs:
                bad.append(f"src/models/{family}: must compose shared core header {hdr}")
        inst_code = strip_cpp((ROOT / "src" / "models" / family / "instance.cpp").read_text(encoding="utf-8"))
        if ("SpeculativeBackend::DFlash2" in inst_code or "SpeculativeBackend::DSpark" in inst_code) and "models/common/draft_length.h" not in family_incs:
            bad.append(f"src/models/{family}: speculative draft family must compose models/common/draft_length.h")
        if (ROOT / "src" / "models" / family / "vision").is_dir() and "models/common/vision/weight_stream.h" not in family_incs:
            bad.append(f"src/models/{family}: vision family must compose models/common/vision/weight_stream.h")
        if "ModelInstanceContract<" not in inst_code:
            bad.append(f"src/models/{family}/instance.cpp: missing static_assert(ModelInstanceContract<...>)")
        if f"infernix_add_model_family({family})" not in cmake_text:
            bad.append(f"src/models/CMakeLists.txt: missing infernix_add_model_family({family})")
        if f"models/{family}/options.h" not in registry_incs:
            bad.append(f"src/models/registry.cpp: missing models/{family}/options.h")
        if f"models/{family}/instance.h" not in registry_engine_incs:
            bad.append(f"src/models/registry_engine.cpp: missing models/{family}/instance.h")
        if f"models/{family}/shapes/shapes.h" not in shapes_incs:
            bad.append(f"src/models/shapes.cpp: missing models/{family}/shapes/shapes.h")
    assert not bad, "model family wiring / shared-core violations:\n" + "\n".join(bad)


def test_model_families_have_verification_tiers():
    """Every active family provides T1 round bench, T2 smoke test + golden tokens, and a converter."""
    convert_dir = ROOT / "tools" / "convert"
    bad = []
    for family in ACTIVE_FAMILIES:
        for req in (
            ROOT / "tests" / "models" / family / "tests.cmake",
            ROOT / "tests" / "models" / family / "smoke_golden.txt",
            ROOT / "bench" / "models" / family / "benchmarks.cmake",
            ROOT / "bench" / "models" / family / "round_bench.cpp",
            ROOT / "bench" / "models" / family / "round_hashes.txt",
            ROOT / "bench" / "models" / family / "tiers.mk",
        ):
            if not req.is_file():
                bad.append(f"{rel(req)}: missing required verification tier artifact")
        if not list(convert_dir.glob(f"{family}*.py")):
            bad.append(f"tools/convert/{family}*.py: missing converter module")
    assert not bad, "model family verification tier violations:\n" + "\n".join(bad)


def test_linear_group_contains_no_hardcoded_family_shapes():
    """Family-owned linear_group compositions live in src/models/<family>/shapes/, not src/ops/linear/group/."""
    shape_ident = re.compile(r"\b(?:n\d+_k\d+|N\d+K\d+)\b")
    qtype_dims = re.compile(r"QType::[A-Z0-9_]+\s*,\s*\d{3,}\s*,\s*\d{3,}")
    bad = []
    for p in sources("src/ops/linear/group"):
        code = strip_cpp(p.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(code.splitlines(), 1):
            if shape_ident.search(line) or qtype_dims.search(line):
                bad.append(f"{rel(p)}:{lineno}: {line.strip()}")
    assert not bad, "hardcoded family shapes leaked into src/ops/linear/group/:\n" + "\n".join(bad)


def test_linear_shape_headers_have_no_dead_selectors_or_builtin_shapes():
    """Every select_*_n*_k* declaration in src/ops/linear/*/*_shapes.h has a definition, and no builtin shapes/ dirs remain."""
    bad = []
    for p in sorted((ROOT / "src/ops/linear").rglob("shapes")):
        if p.is_dir():
            bad.append(f"{rel(p)}: legacy hardcoded shapes/ directory under src/ops/linear/")
    all_defs = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in sources("src")
        if p.suffix in {".cu", ".cpp"}
    )
    selector_decl = re.compile(r"\b(select_(?:bf16|q4|q5|q6|q8)_n\d+_k\d+\w*)\s*\(")
    for hdr in sorted((ROOT / "src/ops/linear").rglob("*_shapes.h")):
        code = strip_cpp(hdr.read_text(encoding="utf-8", errors="replace"))
        for name in selector_decl.findall(code):
            if not re.search(rf"\b{name}\s*\([^;]*\)\s*\{{", all_defs):
                bad.append(f"{rel(hdr)}: unimplemented dead selector declaration {name}")
    assert not bad, "src/ops/linear shape hygiene violations:\n" + "\n".join(bad)