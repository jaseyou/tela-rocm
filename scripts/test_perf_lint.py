#!/usr/bin/env python3
"""Self-tests for scripts/perf_lint.py; no compiler, CUDA toolkit, or GPU required."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_lint  # noqa: E402


def write_case(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_is_dit_regex_matches_all_families() -> None:
    for rel in (
        "native/src/models/h3/dit.cpp",
        "native/src/models/h3/dit_graph.cpp",
        "native/src/models/ideogram4/dit.cpp",
        "native/src/models/relayvsr/dit.cpp",
        "native/src/models/seedvr2/dit.cpp",
        "native/src/models/future_family/dit_blocks.cpp",
    ):
        assert perf_lint.DIT_FILE_RE.match(rel), f"expected DIT_FILE_RE match for {rel}"
    for rel in (
        "native/src/models/h3/pipeline.cpp",
        "native/src/models/qwen3vl/qwen3vl.cpp",
        "native/src/core/perf.cpp",
    ):
        assert not perf_lint.DIT_FILE_RE.match(rel), f"unexpected DIT_FILE_RE match for {rel}"


def test_note_shadowing_scans_unmasked_strings() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_note_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "native/src/models/ideogram4/dit.cpp",
            "\n".join(
                [
                    'perf::state().note("cuda_graph", "OFF(streamed_blocks)");',
                    'perf::state().note("pdl", "disabled");',
                    'perf::state().note("qkv_chunk", "off");',
                    'perf::state().note("cuda_graph_error", "cudaErrorStreamCaptureUnsupported");',
                    '// perf::state().note("cuda_graph", "comment_ignored");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad, root=root)
        shadow = [f for f in findings if f.rule == "note-shadowing-perf-field"]
        assert [f.line for f in shadow] == [1, 2, 3], f"expected lines [1, 2, 3], got {shadow}"


def test_raw_tela_perf_log_in_dit() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_raw_") as td:
        root = Path(td)
        bad_dit = write_case(
            root,
            "native/src/models/seedvr2/dit_sampler.cpp",
            "\n".join(
                [
                    'log("[tela:perf]", "event=foo reason=bar");',
                    'notice("[tela:perf:warn] manual");',
                    '// log("[tela:perf]", "comment_ignored");',
                    'log("seedvr2", "normal_info_ok");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad_dit, root=root)
        raw = [f for f in findings if f.rule == "raw-tela-perf-log"]
        assert [f.line for f in raw] == [1, 2], f"expected lines [1, 2], got {raw}"

        ok_core = write_case(
            root,
            "native/src/core/perf.cpp",
            'notice("[tela:perf:warn] " + warns);\n',
        )
        core_raw = [f for f in perf_lint.scan_file(ok_core, root=root) if f.rule == "raw-tela-perf-log"]
        assert not core_raw, f"core/perf.cpp must be allowed to emit [tela:perf], got {core_raw}"


def test_empty_tree_fails_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_empty_") as td:
        findings, counts = perf_lint.scan_tree(Path(td))
        assert findings == []
        assert counts["dit_files"] == 0


def test_live_repo_clean_and_counts_all_families() -> None:
    findings, counts = perf_lint.scan_tree(perf_lint.ROOT)
    assert not findings, f"live repo has perf_lint findings: {findings}"
    assert counts["dit_files"] >= 4, f"expected >= 4 dit_files across model families, got {counts}"


def main() -> int:
    test_is_dit_regex_matches_all_families()
    test_note_shadowing_scans_unmasked_strings()
    test_raw_tela_perf_log_in_dit()
    test_empty_tree_fails_closed()
    test_live_repo_clean_and_counts_all_families()
    print("PASS test_perf_lint (5/5)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
