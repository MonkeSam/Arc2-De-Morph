"""
Test setup. The Arc2Face stack (torch, diffusers, arc2face, EMOCA) is replaced by stubs
when it is not installed, so the tests run in the analysis env and without a GPU.
"""
import csv
import importlib
import sys
from unittest.mock import MagicMock

import pytest

HEAVY_MODULES = [
    "torch",
    "diffusers",
    "arc2face",
    "gdl.datasets.ImageTestDataset",
    "gdl.utils.FaceDetector",
    "gdl_apps.EMOCA.utils.load",
    "insightface.app",
    "cv2",
]
STUBBED: set[str] = set()


def _stub(name: str) -> None:
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        if sub not in sys.modules:
            sys.modules[sub] = MagicMock(name=sub)
            STUBBED.add(sub)


for _name in HEAVY_MODULES:
    try:
        importlib.import_module(_name)
    except Exception:
        _stub(_name)


@pytest.fixture
def write_csv():
    def _write(path, fields, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        return path

    return _write
