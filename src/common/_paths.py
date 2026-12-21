"""Project paths. Importing this module also makes `common`, `demorph`, `distance`
and the Arc2Face package importable, whatever folder the scripts are launched from."""
import os
import sys
from pathlib import Path

COMMON_DIR = Path(__file__).resolve().parent
SRC_DIR = COMMON_DIR.parent
ROOT = SRC_DIR.parent
OUTPUTS_DIR = SRC_DIR / "outputs"

# Folder with the Arc2Face setup: arc2face/, models/ and external/emoca/.
# Defaults to the repository root; set ARC2FACE_DIR to use an Arc2Face clone elsewhere.
ARC2FACE_DIR = Path(os.environ.get("ARC2FACE_DIR", ROOT)).expanduser().resolve()

for p in (str(ARC2FACE_DIR), str(ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def resolve_output_dir(raw_path: str) -> str:
    """Solve --output in src/outputs/<name> (absolute path are unchanged)."""
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    parts = p.parts
    if len(parts) >= 2 and parts[0] == "src" and parts[1] == "outputs":
        p = Path(*parts[2:]) if len(parts) > 2 else Path(".")
    elif len(parts) >= 1 and parts[0] == "outputs":
        p = Path(*parts[1:]) if len(parts) > 1 else Path(".")
    return str(OUTPUTS_DIR / p)
