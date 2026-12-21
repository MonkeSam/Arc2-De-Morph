import argparse
import re
from pathlib import Path

from common._paths import resolve_output_dir
from common.const import THRESHOLD


def add_common_args(
    parser,
    output_dir: str = ".",
    output_help: str = "Output directory",
    output_required: bool = True,
    with_threshold: bool = True,
):
    """Arguments shared by demorph.py, distance.py and orchestrator.py."""

    def two_digits(value: str) -> str:
        """Algorithm code format check."""
        if not re.fullmatch(r"\d{2}", value):
            raise argparse.ArgumentTypeError(
                f"'{value}' invalid value: pass the two digits only (e.g. 05 for C05)"
            )
        return value

    parser.add_argument("--morphs", type=str, required=True, help="Directory of the morphed images")
    parser.add_argument("--original", type=str, required=True, help="Directory of the original images")
    if with_threshold:
        parser.add_argument(
            "--threshold",
            type=float,
            default=THRESHOLD,
            help=f"Verification threshold on cosine distance (default: {THRESHOLD})",
        )
    parser.add_argument(
        "--output",
        type=resolve_output_dir,
        required=output_required,
        default=output_dir,
        help=output_help,
    )
    parser.add_argument(
        "--algorithm",
        type=two_digits,
        required=True,
        help="Arc2Morph algorithm code, two digits only: 05 for C05",
    )
    return parser


def algorithm_code(n: int) -> str:
    return f"C{n}"


def morph_pattern(algorithm: str) -> re.Pattern:
    """M_<criminal>_<accomplice>_C<XX>_<...>.png  (gruppi: stem, criminal, accomplice)."""
    return re.compile(
        rf"^(?P<stem>M_(?P<criminal>[^_]+)_(?P<accomplice>[^_]+)_{algorithm}_.+)\.png$"
    )


def subject_id(raw: str) -> str:
    """Get face id, splitting id from face pose."""
    return raw.split("-")[0]


def original_name(subject: str, pose: str) -> str:
    """Get face name in specific pose."""
    return f"{subject_id(subject)}-{pose}.jpg"


def inv_name(morph_stem: str, removed_stem: str) -> str:
    """Return demorph filename."""
    return f"INV_{morph_stem}_REMOVED_{removed_stem}.png"


INV_PATTERN = re.compile(
    r"^INV_(?P<stem>M_.+)_REMOVED_(?P<subject>[^_-]+)-(?P<pose>[^_]+)\.png$"
)

INV_SELF_PATTERN = re.compile(
    r"^INV_(?P<subj>[^_-]+)-(?P<t_pose>\d+)_REMOVED_(?P<r_subj>[^_-]+)-(?P<r_pose>\d+)\.png$"
)


def extracted_dir(base, algorithm: str, interp_mode: str) -> Path:
    """demorph.py output directory."""
    return Path(base) / algorithm / interp_mode
