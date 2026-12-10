from pathlib import Path

POSES = ("11", "12", "13")
THRESHOLD = 0.748748
STATS_SUBDIR = "distance_stats"
CACHE_SUBDIR = "embeddings_cache"

# Morph comparisons
LABELS = ("A_vs_C", "M_vs_C", "M_vs_A", "DC_vs_A", "DC_vs_C", "DA_vs_C", "DA_vs_A")


def column(label: str, kind: str = "distance") -> str:
    """Column label header."""
    return f"{label}_{kind}"


FIELDS = ["morph", "pose", "criminal", "accomplice"] + [
    column(label, kind) for label in LABELS for kind in ("distance", "verified")
]

# Bonafide self-demorphing comparisons
BONAFIDE_ALGO = "BONAFIDE"
BONAFIDE_LABELS = ("T_vs_R", "D_vs_T", "D_vs_R")
BONAFIDE_FIELDS = ["pair", "subject", "target_pose", "removed_pose"] + [
    column(label, kind) for label in BONAFIDE_LABELS for kind in ("distance", "verified")
]

DEFAULT_DEMORPH_PATH = str(Path(__file__).resolve().parent.parent / "outputs" / "demorph")

# Single root directory for every pipeline output, and its subfolders
DEFAULT_OUTPUT_ROOT = "Arc2DeMorph"
DEFAULT_BONAFIDE_ROOT = "sanity_check"
DEMORPH_SUBDIR = "invslerp"
GATE_LOG_NAME = "gate_results.log"
