"""The worker must not load torch: its CUDA libraries can clash with ONNX Runtime's."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def test_worker_does_not_import_torch():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import trim_batch_service; "
        "print(sorted({'torch', 'transformers'} & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS)], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
