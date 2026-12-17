#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

CPP_EXTS = {".h", ".hpp", ".cuh", ".cpp", ".cc", ".cu", ".c"}
TEXT_EXTS = {".md", ".txt", ".py", ".sh", ".cmake", ".yml", ".yaml", ".json"}

INVARIANT_KEYWORDS = re.compile(
    r"\b(ptx|ptxas|spills?|swizzle|mma\.sync|m16n8k\d+|cp\.async|bar\.sync|mbarrier|smem|bank|lane|"
    r"warp|__CUDA_ARCH__|sm_\d+|perf-lint-ok|NOLINT|clang-format|SPDX|Copyright|License|ABI|"
    r"endian|aliasing|alignas|ub|race|fence|barrier|ldmatrix|stmatrix|tma|cvt\.|xor|bits?\b|"
    r"permutation|layout|register|occupancy|cta|ieee|ulp|nan|inf|utf-?8|win32|posix|pdl(?:_\w+)?|"
    r"griddepcontrol|thp|iommu|wddm|sfence|fma|subnormals?|cody-waite|movmatrix|prmt|evict_first|"
    r"acq-rel|acquire|release|(?:ld|st)\.global|ldg|stg)\b",
    re.I,
)
BANNER_RE = re.compile(r"^\s*//\s*[-=*#_~]{4,}")
PRAGMA_RE = re.compile(r"//\s*(perf-lint-ok|NOLINT)")
WIN32_RE = re.compile(r"\b_WIN32\b")
NARROW_IO_RE = re.compile(
    r"\b(?:std::)?fopen\s*\(|\b(?:std::)?ofstream\s*(?:[A-Za-z_]\w*\s*)?(?:\(|\{)|\b(?:std::filesystem|fs)::rename\s*\("
)
NARROW_PATH_CAST_RE = re.compile(
    r"\b(?:std::filesystem|fs)::path\s*\(\s*(?!\)|\"\"|std::u8string|\*)"
)
NARROW_PATH_VAR_RE = re.compile(
    r"(?:^|\s)(?:const\s+)?(?:std::filesystem|fs)::path\s+[A-Za-z_]\w*\s*\(\s*(?!\)|\"\"|std::u8string)[^),;{}\n]+\)\s*;"
)
UNCHECKED_CUDA_RE = re.compile(r"^\s*(?:cuda(?:Malloc|Free|Memcpy|MemcpyAsync|Memset|MemsetAsync|StreamSynchronize|DeviceSynchronize|EventSynchronize|HostRegister|HostUnregister))\s*\(")
BARE_CUDA_ARCH_RE = re.compile(r"^\s*#\s*(?:if|elif)\b[^\n]*\b__CUDA_ARCH__\b")
DEFINED_CUDA_ARCH_RE = re.compile(r"\bdefined\s*(?:\(\s*__CUDA_ARCH__\s*\)|__CUDA_ARCH__\b)")
MARKER_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b|#\s*\[Agent\]|//\s*\[Agent\]")
LEGACY_H3_RE = re.compile(
    r"\bnamespace\s+h3\b"
    r"|(?<![A-Za-z0-9_])::h3::"
    r"|(?<![A-Za-z0-9_:])h3::"
    r"|\binclude/h3/"
    r'|["<]h3/(?:engine|w4a4_c)\.h[">]'
    r"|\b(?:H3_CHECK|H3_ABI_VERSION|H3_API|H3_STATIC|H3_BUILDING_SHARED|H3_VERSION"
    r"|H3_STAGE_[A-Z0-9_]+|H3_PREVIEW_[A-Z0-9_]+|H3_ASSETS_DIR|H3_TESTS)\b"
    r"|\b(?:h3_engine|h3_inputs|h3_outputs|h3_picture|h3_video|h3_audio_ref"
    r"|h3_output_spec|h3_progress_event|h3_progress_fn|h3_stage|h3_preview"
    r"|h3_open|h3_open_ex|h3_set|h3_render|h3_close|h3_error|h3_free_vram"
    r"|h3_cancel|h3_abi_version|h3_quantize_checkpoint|h3_get_output_spec"
    r"|h3_get_audio_latent|h3_set_progress|h3_preview_mode)\b"
)
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')
CONSTEXPR_VAR_RE = re.compile(
    r"^\s*(?:(?:inline|static)\s+)*constexpr\s+(?:[A-Za-z_][\w:<>,\s\*&]*?)\s+([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)?(?:=|\{)"
)
NAMESPACE_OPEN_RE = re.compile(r"^\s*(?:inline\s+)?namespace(?:\s+[A-Za-z_][\w:]*)?\s*\{")
TYPE_OPEN_RE = re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:struct|class|union|enum(?:\s+class)?)\b")
LUT_DECL_RE = re.compile(
    r"(?:static\s+|inline\s+|__device__\s+|__constant__\s+)*(?:constexpr\s+|const\s+)[\w:<>,\s]+?\b([A-Za-z_]\w*)\s*\[[^\]]*\]\s*=\s*\{([^;{}]{40,})\}",
    re.S,
)
FUNC_DEF_RE = re.compile(
    r"^(?:(?:template\s*<[^>]+>\s*)?(?:(?:static|inline|__device__|__host__|__global__|__forceinline__|__noinline__|constexpr|extern)\s+)*)"
    r"(?:[\w:<>&\*\s]+?)\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept(?:\([^)]*\))?\s*)?\{$"
)
SKIP_FUNC_NAMES = {
    "if", "for", "while", "switch", "catch", "else", "namespace", "struct", "class", "enum", "union", "main",
    "__launch_bounds__",
}
PUBLIC_API_VERBS = {
    "attend", "multiply", "quantize", "dequantize", "dequantize_weight", "coded_bytes",
    "weight_bytes", "place_weight", "dense_gemm", "add_inplace", "rms_norm", "layer_norm",
    "multiply_swiglu", "multiply_swiglu_quantize", "scratch_bytes", "state_bytes",
    "workspace_bytes", "measure", "prepare", "release", "reset", "forward", "encode", "decode",
    "prefill", "launch", "validate", "bytes",
}
CPP_KEYWORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue", "return",
    "const", "constexpr", "static", "inline", "auto", "void", "bool", "int", "float", "double",
    "char", "short", "long", "unsigned", "signed", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "size_t", "std", "true", "false", "nullptr",
    "struct", "class", "enum", "template", "typename", "using", "namespace", "throw", "try", "catch",
}


def build_slices(root: Path) -> list[tuple[str, tuple[str, ...]]]:
    pfx = "native/" if (root / "native" / "src").is_dir() else ""
    return [
        ("1_kernels", (f"{pfx}src/kernels/",)),
        ("2_models_nn", (f"{pfx}src/models/", f"{pfx}src/nn/", f"{pfx}src/plan/", f"{pfx}src/lora/")),
        (
            "3_core_engine_cli",
            (
                f"{pfx}src/core/", f"{pfx}src/gpu/",
                f"{pfx}src/engine/", f"{pfx}apps/", f"{pfx}include/",
            ),
        ),
        (
            "4_tests_build_docs",
            (
                f"{pfx}tests/", f"{pfx}CMakeLists.txt", "CMakeLists.txt", "scripts/", "benchmark/",
                "tools/", "docs/", "skills/", "README.md", "DESIGN.md", "AGENTS.md",
            ),
        ),
    ]


def classify_slice(rel: str, slices: list[tuple[str, tuple[str, ...]]]) -> str | None:
    if rel.startswith("third_party/") or "/third_party/" in rel:
        return None
    for name, prefixes in slices:
        for p in prefixes:
            if p.endswith("/"):
                if rel.startswith(p):
                    return name
            elif rel == p:
                return name
    return None


def strip_strings(line: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', line)


def is_allowed_math_const(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Z][A-Z0-9_]{0,5}", name))


def is_allowed_pragma_file(rel: str) -> bool:
    name = Path(rel).name
    return name in ("heap.cpp", "bench.cpp", "bench_suite.cpp") or "/bench/" in rel


def is_public_c_header(rel: str) -> bool:
    norm = f"/{rel}"
    return ("/include/" in norm) and Path(rel).suffix in (".h", ".hpp")


def is_allowed_win32_file(rel: str) -> bool:
    name = Path(rel).name
    norm = f"/{rel}"
    return (
        is_public_c_header(rel)
        or name in ("os.h", "check.cpp", "http.cpp")
        or "/core/os/" in norm
        or "/cli/" in norm
        or "/apps/" in norm
    )


def normalize_func_body(body_lines: list[str]) -> str:
    joined = " ".join(re.sub(r"//.*", "", strip_strings(l)).strip() for l in body_lines)
    joined = re.sub(r"\s+", " ", joined).strip()
    ident_map: dict[str, str] = {}

    def repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in CPP_KEYWORDS:
            return tok
        if tok not in ident_map:
            ident_map[tok] = f"v{len(ident_map)}"
        return ident_map[tok]

    return re.sub(r"\b[A-Za-z_]\w*\b", repl, joined)


def detect_indent_style(lines: list[str]) -> int:
    two = four = 0
    for ln in lines:
        if not ln or ln[0] != " " or ln.lstrip().startswith(("*", "//")):
            continue
        sp = len(ln) - len(ln.lstrip(" "))
        if sp == 2:
            two += 1
        elif sp == 4:
            four += 1
    if two >= 15 and two > four * 2:
        return 2
    if four >= 15 and four > two * 2:
        return 4
    return 0


def scan_cpp_file(
    rel: str,
    text: str,
    lines: list[str],
    slice_name: str,
    helper_defs: dict[str, list[tuple[str, int]]],
    block_hashes: dict[tuple[str, ...], list[tuple[str, int]]],
    lut_hashes: dict[str, list[tuple[str, int, str]]],
    body_hashes: dict[str, list[tuple[str, int, str]]],
) -> list[dict]:
    hits: list[dict] = []
    is_test_or_tool = slice_name == "4_tests_build_docs"
    is_public_hdr = is_public_c_header(rel)
    stem = Path(rel).stem.lower()
    parent = Path(rel).parent.name.lower()
    norm_rel = f"/{rel}"

    if not is_public_hdr and detect_indent_style(lines) == 2:
        hits.append({"line": 1, "rule": "indent_2space", "detail": "2-space indentation"})

    for m in LUT_DECL_RE.finditer(text):
        vals = re.sub(r"//[^\n]*", "", m.group(2))
        tokens = [t.strip() for t in vals.split(",") if t.strip()]
        if len(tokens) >= 8:
            key = ",".join(tokens)
            line_no = text.count("\n", 0, m.start()) + 1
            lut_hashes[key].append((rel, line_no, m.group(1)))

    comment_run: list[int] = []

    def flush_comment_run() -> None:
        nonlocal comment_run
        if not comment_run:
            return
        start = comment_run[0]
        block_text = " ".join(lines[i - 1].strip() for i in comment_run)
        is_banner = any(BANNER_RE.match(lines[i - 1]) for i in comment_run)
        if is_banner:
            hits.append({"line": start, "rule": "comment_banner", "detail": lines[start - 1].strip()[:90]})
        elif not is_public_hdr and len(comment_run) >= 3 and not INVARIANT_KEYWORDS.search(block_text):
            hits.append({"line": start, "rule": "comment_prose_block", "detail": f"{len(comment_run)} lines: {lines[start - 1].strip()[:75]}"})
        elif not is_public_hdr and len(comment_run) in (1, 2) and not is_test_or_tool:
            raw = lines[start - 1].strip()
            if not INVARIANT_KEYWORDS.search(block_text) and len(raw) > 28:
                hits.append({"line": start, "rule": "comment_prose", "detail": raw[:90]})
        comment_run = []

    in_func_name: str | None = None
    in_func_start = 0
    in_func_depth = 0
    in_func_is_global = False
    scope_stack: list[str] = []
    in_block_comment = False
    norm_lines: list[tuple[int, str]] = []

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()

        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            flush_comment_run()
            if not is_public_hdr and not INVARIANT_KEYWORDS.search(stripped) and not is_test_or_tool:
                hits.append({"line": idx, "rule": "comment_block", "detail": stripped[:90]})
            if "*/" not in stripped[2:]:
                in_block_comment = True
            continue

        if stripped.startswith("//"):
            comment_run.append(idx)
            if MARKER_RE.search(stripped):
                hits.append({"line": idx, "rule": "marker", "detail": stripped[:90]})
            if PRAGMA_RE.search(stripped) and not is_test_or_tool and not is_allowed_pragma_file(rel):
                hits.append({"line": idx, "rule": "lint_pragma", "detail": stripped[:90]})
            continue
        else:
            flush_comment_run()

        no_str = strip_strings(line)
        code_part, _, inline_cmt = no_str.partition("//")
        if inline_cmt:
            if PRAGMA_RE.search("//" + inline_cmt) and not is_test_or_tool and not is_allowed_pragma_file(rel):
                hits.append({"line": idx, "rule": "lint_pragma", "detail": ("//" + inline_cmt).strip()[:90]})
            if MARKER_RE.search(inline_cmt):
                hits.append({"line": idx, "rule": "marker", "detail": ("//" + inline_cmt).strip()[:90]})

        inc_m = INCLUDE_RE.match(line)
        if inc_m and not is_test_or_tool:
            inc = inc_m.group(1)
            if "/src/core/" in norm_rel and (inc.startswith(("kernels/", "lora/", "nn/", "models/", "engine/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"core includes {inc}"})
            if "/src/kernels/" in norm_rel and (inc.startswith(("lora/", "nn/", "models/", "engine/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"kernels includes {inc}"})
            if "/src/lora/" in norm_rel and (inc.startswith(("nn/", "models/", "engine/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"lora includes {inc}"})
            if "/src/nn/" in norm_rel and (inc.startswith(("models/", "engine/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"nn includes {inc}"})
            if "/src/plan/" in norm_rel and (inc.startswith(("models/", "engine/"))):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"plan includes {inc}"})
            if "/src/models/common/" in norm_rel and (
                (inc.startswith("models/") and not inc.startswith("models/common/")) or inc.startswith("engine/")
            ):
                hits.append({"line": idx, "rule": "layer_violation", "detail": f"models/common includes {inc}"})

        if not is_test_or_tool and WIN32_RE.search(code_part) and not is_allowed_win32_file(rel):
            hits.append({"line": idx, "rule": "win32_leak", "detail": stripped[:90]})

        if not is_test_or_tool and NARROW_IO_RE.search(code_part) and "/core/os/" not in norm_rel:
            hits.append({"line": idx, "rule": "narrow_io", "detail": stripped[:90]})

        if not is_test_or_tool and "/core/os/" not in norm_rel and Path(rel).name != "parse.h":
            if NARROW_PATH_CAST_RE.search(code_part) or (in_func_name is not None and NARROW_PATH_VAR_RE.search(code_part)):
                hits.append({"line": idx, "rule": "narrow_path", "detail": stripped[:90]})

        if not is_test_or_tool and UNCHECKED_CUDA_RE.match(code_part):
            hits.append({"line": idx, "rule": "unchecked_cuda", "detail": stripped[:90]})

        if BARE_CUDA_ARCH_RE.match(code_part) and not DEFINED_CUDA_ARCH_RE.search(code_part):
            hits.append({"line": idx, "rule": "bare_cuda_arch", "detail": stripped[:90]})

        if m := LEGACY_H3_RE.search(line.split("//", 1)[0]):
            hits.append({"line": idx, "rule": "legacy_h3_symbol", "detail": f"use tela::/TELA_*/tela_* instead of '{m.group(0)}'"})

        in_ns_scope = all(s == "ns" for s in scope_stack)
        if not is_test_or_tool:
            cm = CONSTEXPR_VAR_RE.match(code_part)
            if cm:
                cname = cm.group(1)
                if cname.startswith("k") and len(cname) > 1 and cname[1].isupper():
                    hits.append({"line": idx, "rule": "constexpr_camel", "detail": f"{cname} -> k_snake_case"})
                elif in_ns_scope and not cname.startswith("k_") and not is_allowed_math_const(cname):
                    hits.append({"line": idx, "rule": "constexpr_naming", "detail": f"{cname} -> k_{cname.lower()}"})

        started_func = False
        if in_func_name is None and in_ns_scope:
            fm = FUNC_DEF_RE.match(code_part.strip())
            if fm:
                fname = fm.group(1)
                if fname not in SKIP_FUNC_NAMES and not fname.startswith("operator"):
                    in_func_name = fname
                    in_func_start = idx
                    in_func_depth = len(scope_stack)
                    in_func_is_global = "__global__" in code_part
                    started_func = True
                    if not is_test_or_tool and len(fname) >= 6:
                        if fname not in PUBLIC_API_VERBS:
                            helper_defs[fname].append((rel, idx))
                        low = fname.lower()
                        for tok in {stem, parent}:
                            if len(tok) >= 4 and tok not in ("main", "core", "common", "base", "make", "test", "src", "apps", "host", "cuda"):
                                if tok == stem and parent == "common" and f"::{stem}" not in text:
                                    continue
                                if low.startswith(tok + "_") or low.endswith("_" + tok):
                                    hits.append({"line": idx, "rule": "stutter_name", "detail": f"{fname}() repeats '{tok}'"})
                                    break

        first_open_kind = (
            "ns"
            if NAMESPACE_OPEN_RE.match(code_part)
            else ("func" if started_func else ("type" if TYPE_OPEN_RE.match(code_part) else "block"))
        )
        used_first_open = False
        closes = 0
        for ch in code_part:
            if ch == "{":
                scope_stack.append(first_open_kind if not used_first_open else "block")
                used_first_open = True
            elif ch == "}":
                closes += 1
                if scope_stack:
                    scope_stack.pop()
        if in_func_name is not None and len(scope_stack) <= in_func_depth and closes > 0:
            span = idx - in_func_start + 1
            limit = 220 if in_func_is_global else 90
            if not is_test_or_tool and span > limit:
                hits.append({"line": in_func_start, "rule": "long_func", "detail": f"{in_func_name}() is {span} LOC (limit {limit})"})
            if not is_test_or_tool and 5 <= span <= 45 and in_func_name not in PUBLIC_API_VERBS:
                sig = normalize_func_body(lines[in_func_start : idx - 1])
                if len(sig) >= 80:
                    body_hashes[sig].append((rel, in_func_start, in_func_name))
            in_func_name = None

        if not is_test_or_tool:
            norm = re.sub(r"\s+", " ", code_part).strip()
            if len(norm) >= 24 and not norm.startswith("#") and norm not in ("{", "}", "};"):
                norm_lines.append((idx, norm))

    flush_comment_run()

    win = 7
    seen_local: set[tuple[str, ...]] = set()
    for i in range(len(norm_lines) - win + 1):
        chunk = tuple(n for _, n in norm_lines[i : i + win])
        if chunk not in seen_local:
            seen_local.add(chunk)
            block_hashes[chunk].append((rel, norm_lines[i][0]))

    return hits


def git_changed_files(root: Path, base: str) -> set[str]:
    out = subprocess.check_output(
        ["git", "-C", str(root), "diff", "--name-only", f"{base}...HEAD"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    files = {ln.strip() for ln in out.splitlines() if ln.strip()}
    for ln in dirty.splitlines():
        if len(ln) > 3:
            files.add(ln[3:].strip().split(" -> ")[-1])
    return files


def find_dead_headers(root: Path, pfx: str, changed: set[str] | None) -> list[str]:
    base_dir = root / pfx if pfx else root
    cand_dirs = [base_dir / "src", base_dir / "apps"]
    candidates: list[str] = []
    for d in cand_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix not in {".h", ".cuh"}:
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("third_party/") or "/third_party/" in rel:
                continue
            candidates.append(rel)
    if not candidates:
        return []

    search_roots = [
        base_dir / "src",
        base_dir / "include",
        base_dir / "apps" / "tela",
        base_dir / "apps" / "bench",
        base_dir / "apps",
        base_dir / "tests",
    ]
    inc_re = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]', re.M)
    included: set[str] = set()
    scan_dirs = [base_dir / "src", base_dir / "apps", base_dir / "include", base_dir / "tests"]
    for d in scan_dirs:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if not p.is_file() or p.suffix not in CPP_EXTS:
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("third_party/") or "/third_party/" in rel:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m in inc_re.finditer(txt):
                inc = m.group(1)
                for origin in (p.parent, *search_roots):
                    cand = origin / inc
                    if cand.is_file():
                        try:
                            included.add(cand.resolve().relative_to(root).as_posix())
                        except ValueError:
                            pass
                        break
    return [rel for rel in candidates if rel not in included and (changed is None or rel in changed)]


def find_dead_sources(root: Path, pfx: str, include_tests: bool, changed: set[str] | None) -> list[str]:
    base_dir = root / pfx if pfx else root
    cmake_path = base_dir / "CMakeLists.txt"
    if not cmake_path.is_file():
        return []
    cmake_raw = cmake_path.read_text(encoding="utf-8", errors="replace")
    cmake_text = re.sub(r"#[^\n]*", "", cmake_raw)

    compiled: set[str] = set()
    for m in re.finditer(r'([A-Za-z0-9_./-]+\.(?:cpp|cc|cu|c))\b', cmake_text):
        cand = base_dir / m.group(1)
        if cand.is_file():
            try:
                compiled.add(cand.resolve().relative_to(root).as_posix())
            except ValueError:
                pass

    def add_glob(pattern: str, recursive: bool) -> None:
        pat = pattern.strip().strip('"')
        if not any(pat.endswith(ext) for ext in (".cpp", ".cc", ".cu", ".c")):
            return
        if recursive:
            parent_str, _, leaf = pat.rpartition("/")
            start = (base_dir / parent_str) if parent_str else base_dir
            if start.is_dir():
                for p in start.rglob(leaf):
                    if p.is_file():
                        try:
                            compiled.add(p.resolve().relative_to(root).as_posix())
                        except ValueError:
                            pass
        else:
            for p in base_dir.glob(pat):
                if p.is_file():
                    try:
                        compiled.add(p.resolve().relative_to(root).as_posix())
                    except ValueError:
                        pass

    for m in re.finditer(r"\bfile\s*\(\s*(GLOB_RECURSE|GLOB)\b([^)]*)\)", cmake_text, re.S):
        recursive = m.group(1) == "GLOB_RECURSE"
        for tok in m.group(2).split():
            add_glob(tok, recursive)
    for m in re.finditer(r"\btela_library\s*\(([^)]*)\)", cmake_text, re.S):
        toks = m.group(1).split()
        for tok in toks[1:]:
            add_glob(tok, recursive=True)

    cand_dirs = [base_dir / "src", base_dir / "apps"]
    if include_tests:
        cand_dirs.append(base_dir / "tests")
    dead: list[str] = []
    for d in cand_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix not in {".cpp", ".cc", ".cu", ".c"}:
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("third_party/") or "/third_party/" in rel:
                continue
            if rel not in compiled and (changed is None or rel in changed):
                dead.append(rel)
    return dead


def scan_repo(root: Path, include_tests: bool = False, strict_cosmetic: bool = False, diff_base: str | None = None) -> dict:
    slices = build_slices(root)
    pfx = "native/" if (root / "native" / "src").is_dir() else ""
    changed = git_changed_files(root, diff_base) if diff_base else None
    slice_files: dict[str, list[dict]] = collections.defaultdict(list)
    totals: dict[str, int] = collections.Counter()
    rule_counts: dict[str, int] = collections.Counter()
    helper_defs: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    block_hashes: dict[tuple[str, ...], list[tuple[str, int]]] = collections.defaultdict(list)
    lut_hashes: dict[str, list[tuple[str, int, str]]] = collections.defaultdict(list)
    body_hashes: dict[str, list[tuple[str, int, str]]] = collections.defaultdict(list)
    all_text_corpus: list[str] = []
    candidate_assets: list[str] = []
    two_space_files = 0
    four_space_files = 0

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_path = p.relative_to(root)
        if any(part.startswith(".git") or part.startswith("build") or part == ".agents" for part in rel_path.parts):
            continue
        rel = rel_path.as_posix()
        sl = classify_slice(rel, slices)
        if sl is None:
            continue
        is_cpp = p.suffix in CPP_EXTS
        is_text = p.suffix in TEXT_EXTS or p.name == "CMakeLists.txt"
        if not is_cpp and not is_text:
            continue
        if p.suffix == ".json" and "/golden/" in f"/{rel}":
            candidate_assets.append(rel)
        if sl == "4_tests_build_docs" and is_cpp and not include_tests:
            continue

        totals[f"{sl}_total_files"] += 1
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if p.suffix != ".json":
            all_text_corpus.append(text)
        lines = text.splitlines()

        hits: list[dict] = []
        if is_cpp:
            style = detect_indent_style(lines)
            if style == 2:
                two_space_files += 1
            elif style == 4:
                four_space_files += 1
            hits = scan_cpp_file(rel, text, lines, sl, helper_defs, block_hashes, lut_hashes, body_hashes)
        else:
            for idx, line in enumerate(lines, 1):
                if Path(rel).name != "style_scan.py" and MARKER_RE.search(line):
                    hits.append({"line": idx, "rule": "marker", "detail": line.strip()[:90]})
                if not rel.startswith("docs/") and Path(rel).name != "style_scan.py":
                    if m := LEGACY_H3_RE.search(line):
                        hits.append({"line": idx, "rule": "legacy_h3_symbol", "detail": f"use tela::/TELA_*/tela_* instead of '{m.group(0)}'"})

        if hits:
            slice_files[sl].append({"file": rel, "loc": len(lines), "hit_count": len(hits), "hits": hits})

    # If the repo itself uses 2-space indentation (>= 50% of C++ files), drop indent_2space noise
    repo_is_2space = two_space_files >= four_space_files
    drop_rules = set()
    if repo_is_2space:
        drop_rules.add("indent_2space")
    if not strict_cosmetic:
        drop_rules.update({"constexpr_camel", "constexpr_naming", "long_func"})

    for sl in list(slice_files.keys()):
        kept = []
        for entry in slice_files[sl]:
            if changed is not None and entry["file"] not in changed:
                continue
            filtered = [h for h in entry["hits"] if h["rule"] not in drop_rules]
            if filtered:
                entry["hits"] = filtered
                entry["hit_count"] = len(filtered)
                kept.append(entry)
                totals[f"{sl}_dirty_files"] += 1
                for h in filtered:
                    rule_counts[h["rule"]] += 1
        if kept:
            slice_files[sl] = kept
        else:
            del slice_files[sl]

    corpus = "\n".join(all_text_corpus)
    dead_goldens = [rel for rel in candidate_assets if Path(rel).name not in corpus and (changed is None or rel in changed)]
    dead_headers = find_dead_headers(root, pfx, changed)
    dead_sources = find_dead_sources(root, pfx, include_tests, changed)

    def touches_changed(files_iter) -> bool:
        return changed is None or any(f in changed for f in files_iter)

    dup_helpers = [
        {"name": name, "locations": [f"{f}:{ln}" for f, ln in locs]}
        for name, locs in sorted(helper_defs.items())
        if len({f for f, _ in locs}) >= 2 and touches_changed(f for f, _ in locs)
    ]
    dup_luts = [
        {"entries": len(k.split(",")), "locations": [f"{f}:{ln} ({nm})" for f, ln, nm in locs]}
        for k, locs in lut_hashes.items()
        if len({f for f, _, _ in locs}) >= 2 and touches_changed(f for f, _, _ in locs)
    ]
    dup_bodies = [
        {"locations": [f"{f}:{ln} ({nm})" for f, ln, nm in locs]}
        for _, locs in body_hashes.items()
        if len({f for f, _, _ in locs}) >= 2 and touches_changed(f for f, _, _ in locs)
    ]

    dup_blocks_by_pair: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for chunk, locs in block_hashes.items():
        files = sorted({f for f, _ in locs})
        if len(files) >= 2 and touches_changed(files):
            pair = (files[0], files[1])
            if len(dup_blocks_by_pair[pair]) < 3:
                sample = f"{locs[0][0]}:{locs[0][1]} == {locs[1][0]}:{locs[1][1]} ({chunk[0][:50]})"
                dup_blocks_by_pair[pair].append(sample)

    return {
        "repo": root.name,
        "diff_base": diff_base,
        "changed_files": sorted(changed) if changed is not None else None,
        "slices_order": [name for name, _ in slices],
        "totals": dict(totals),
        "rule_counts": dict(sorted(rule_counts.items(), key=lambda kv: -kv[1])),
        "slices": {k: sorted(v, key=lambda x: -x["hit_count"]) for k, v in sorted(slice_files.items())},
        "dup_helpers": dup_helpers[:40],
        "dup_luts": dup_luts[:25],
        "dup_bodies": dup_bodies[:25],
        "dead_goldens": dead_goldens,
        "dead_headers": dead_headers,
        "dead_sources": dead_sources,
        "dup_blocks": [
            {"pair": list(pair), "samples": samples}
            for pair, samples in sorted(dup_blocks_by_pair.items(), key=lambda kv: -len(kv[1]))[:25]
        ],
    }


def format_markdown(report: dict) -> str:
    lines = ["<!-- style-scan-bot -->", "### 🧹 `style_scan` Pre-Unslop Report"]
    total_hits = sum(report["rule_counts"].values())
    total_dups = (
        len(report["dup_helpers"])
        + len(report["dup_luts"])
        + len(report["dup_bodies"])
        + len(report["dup_blocks"])
        + len(report["dead_goldens"])
        + len(report["dead_headers"])
        + len(report["dead_sources"])
    )
    if total_hits == 0 and total_dups == 0:
        lines.append("✅ **Clean** — 0 style, bug-pattern, or cross-repo duplicate hits in changed files.")
        return "\n".join(lines) + "\n"

    if report["rule_counts"]:
        lines.append("| Rule | Hits |")
        lines.append("|---|---:|")
        for rule, cnt in report["rule_counts"].items():
            lines.append(f"| `{rule}` | {cnt} |")
        lines.append("")

    for sl, files in report["slices"].items():
        lines.append(f"**{sl}**")
        for f in files[:15]:
            for h in f["hits"][:8]:
                lines.append(f"- `{f['file']}:{h['line']}` `{h['rule']}` — `{h['detail']}`")
        lines.append("")

    if report["dup_luts"]:
        lines.append("**Duplicate LUTs / constexpr arrays**")
        for d in report["dup_luts"][:8]:
            lines.append(f"- `[{d['entries']} entries]` {', '.join(f'`{x}`' for x in d['locations'][:4])}")
        lines.append("")
    if report["dup_bodies"]:
        lines.append("**Structural function clones**")
        for d in report["dup_bodies"][:8]:
            lines.append(f"- {' == '.join(f'`{x}`' for x in d['locations'][:4])}")
        lines.append("")
    if report["dup_helpers"]:
        lines.append("**Cross-file duplicate internal helpers**")
        for d in report["dup_helpers"][:8]:
            lines.append(f"- `{d['name']}`: {', '.join(f'`{x}`' for x in d['locations'][:4])}")
        lines.append("")
    if report["dup_blocks"]:
        lines.append("**Cross-file 7-line copy-paste blocks**")
        for b in report["dup_blocks"][:8]:
            lines.append(f"- `{b['pair'][0]}` ↔ `{b['pair'][1]}`")
        lines.append("")
    if report["dead_goldens"]:
        lines.append("**Unreferenced golden JSON fixtures**")
        for g in report["dead_goldens"][:8]:
            lines.append(f"- `{g}`")
    if report["dead_headers"]:
        lines.append("**Unincluded internal headers**")
        for h in report["dead_headers"][:12]:
            lines.append(f"- `{h}`")
    if report["dead_sources"]:
        lines.append("**Uncompiled source files**")
        for s in report["dead_sources"][:12]:
            lines.append(f"- `{s}`")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Universal 0-token style, LUT & duplicate pre-scanner for C++/CUDA repos")
    ap.add_argument("repo", nargs="?", default=".", help="Path to repo root")
    ap.add_argument("--include-tests", action="store_true")
    ap.add_argument("--strict-cosmetic", action="store_true", help="Include cosmetic constexpr naming / long_func hits")
    ap.add_argument("--strict", action="store_true", help="Exit nonzero if any rule hit or dead golden fixture is found")
    ap.add_argument("--diff", dest="diff_base", help="Per-PR mode: report findings only for files changed vs <base> (still indexes whole repo for duplicates)")
    ap.add_argument("--markdown", action="store_true", help="Print GitHub PR comment markdown")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args()

    report = scan_repo(
        Path(args.repo).resolve(),
        include_tests=args.include_tests,
        strict_cosmetic=args.strict_cosmetic,
        diff_base=args.diff_base,
    )
    scanned = sum(v for k, v in report["totals"].items() if k.endswith("_total_files"))
    if not scanned:
        # An empty scan surface is indistinguishable from a clean repo in the totals above:
        # a mistyped path, an empty checkout, or a `--diff` tree with nothing checked out all
        # print "0 / 0 dirty files" and exit 0 under --strict. Refuse to call that clean.
        print(
            f"style-scan SELF-CHECK FAILED: scanned 0 files under '{report['repo']}' "
            f"(no file matched slices {report['slices_order']}); refusing to report this as clean.",
            file=sys.stderr,
        )
        return 1
    strict_fail = (
        sum(report["rule_counts"].values()) > 0
        or bool(report["dead_goldens"])
        or bool(report["dead_headers"])
        or bool(report["dead_sources"])
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    if args.markdown:
        print(format_markdown(report))
        return 1 if args.strict and strict_fail else 0

    print(f"=== {report['repo'].upper()} 0-TOKEN STYLE & DUPLICATE PRE-SCAN ===")
    for sl in report["slices_order"]:
        tot = report["totals"].get(f"{sl}_total_files", 0)
        dirty = report["totals"].get(f"{sl}_dirty_files", 0)
        print(f"  {sl:20s}: {dirty:3d} / {tot:3d} dirty files (skip {tot - dirty} clean files!)")
    print("\nRule hit counts:")
    for rule, cnt in report["rule_counts"].items():
        print(f"  {rule:22s}: {cnt}")

    if report["dead_goldens"]:
        print(f"\nDead golden JSON fixtures (0 references): {len(report['dead_goldens'])}")
        for g in report["dead_goldens"]:
            print(f"  {g}")
    if report["dead_headers"]:
        print(f"\nUnincluded internal headers (0 includes): {len(report['dead_headers'])}")
        for h in report["dead_headers"]:
            print(f"  {h}")
    if report["dead_sources"]:
        print(f"\nUncompiled source files (not in CMakeLists.txt): {len(report['dead_sources'])}")
        for s in report["dead_sources"]:
            print(f"  {s}")

    if report["dup_luts"]:
        print(f"\nDuplicate lookup tables / constexpr arrays: {len(report['dup_luts'])}")
        for d in report["dup_luts"][:10]:
            print(f"  [{d['entries']} entries] {', '.join(d['locations'][:4])}")

    if report["dup_bodies"]:
        print(f"\nRenamed copy-pasted functions (structural clones): {len(report['dup_bodies'])}")
        for d in report["dup_bodies"][:12]:
            print(f"  {' == '.join(d['locations'][:4])}")

    print(f"\nCross-file same-name duplicate helpers: {len(report['dup_helpers'])}")
    for d in report["dup_helpers"][:12]:
        print(f"  {d['name']}: {', '.join(d['locations'][:4])}")

    print(f"\nCross-file 7-line copy-paste pairs: {len(report['dup_blocks'])}")
    for b in report["dup_blocks"][:10]:
        print(f"  {b['pair'][0]} <-> {b['pair'][1]}")
    if args.strict and strict_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
