"""``--help`` must render for both UCS-Bench entry points.

argparse formats every help string with ``%``, so one bare percent sign in a
help text (a measured accuracy, say) breaks ``--help`` for the whole parser.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

import directme.eval.eval_ucsbench as E


def test_internal_evaluator_help_renders(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eval_ucsbench.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        E.main()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--count_logit_center" in out and "--clip_label_queries" in out


def test_public_entrypoint_help_renders():
    path = Path(__file__).resolve().parent.parent / "examples" / "evaluate_ucsbench_vlm.py"
    spec = importlib.util.spec_from_file_location("evaluate_ucsbench_vlm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    help_text = module.build_parser().format_help()
    assert "--count-logit-center" in help_text and "--merge-shards" in help_text
