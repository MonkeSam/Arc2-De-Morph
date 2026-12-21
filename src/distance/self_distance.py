"""
Identity verification for the bona fide sanity check (bonafide_demorphing.py output):
target vs removed, demorphed vs target and demorphed vs removed.
"""
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common._paths import ROOT, resolve_output_dir
import argparse
import logging
import os
import traceback

from common.compare_view import export_bonafide_sheets
from common.const import (
    BONAFIDE_ALGO,
    BONAFIDE_FIELDS,
    BONAFIDE_LABELS,
    CACHE_SUBDIR,
    STATS_SUBDIR,
    THRESHOLD,
)
from common.embeddings import EmbeddingStore, ResultsCsv, compare, stats_columns
from common.utils import INV_SELF_PATTERN, original_name

logger = logging.getLogger(__name__)

DEFAULT_ORIGINAL = str(ROOT / "datasets" / "FEIFaceDB")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Biometric distance & comparison sheets for bonafide self-demorphing"
    )
    parser.add_argument(
        "--original",
        type=str,
        default=DEFAULT_ORIGINAL,
        help=f"Folder with bonafide images (default: {DEFAULT_ORIGINAL})",
    )
    parser.add_argument(
        "--extracted",
        type=resolve_output_dir,
        required=True,
        help="Folder with bonafide_demorphing.py outputs (e.g. sanity_check/encoded-slerp)",
    )
    parser.add_argument(
        "--output",
        type=resolve_output_dir,
        default=None,
        help="Stats output dir (default: <extracted_parent>/distance_stats)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help=f"Verification threshold on cosine distance (default: {THRESHOLD})",
    )
    return parser.parse_args(argv)


def collect_entries(original_dir, extracted_dir):
    """One entry per demorphed bona fide image whose originals exist."""
    entries = []
    for name in sorted(os.listdir(extracted_dir)):
        m = INV_SELF_PATTERN.match(name)
        if not m:
            continue

        subj, t_pose = m["subj"], m["t_pose"]
        r_subj, r_pose = m["r_subj"], m["r_pose"]
        target_path = os.path.join(original_dir, original_name(subj, t_pose))
        removed_path = os.path.join(original_dir, original_name(r_subj, r_pose))

        if not (os.path.isfile(target_path) and os.path.isfile(removed_path)):
            print(f"[SKIPPED] {name}: missing original image(s)")
            continue

        entries.append(
            {
                "pair": f"{subj}-{t_pose}_REMOVED_{r_subj}-{r_pose}",
                "subject": subj,
                "target_pose": t_pose,
                "removed_pose": r_pose,
                "target": target_path,
                "removed": removed_path,
                "demorphed": os.path.join(extracted_dir, name),
            }
        )
    return entries


def couples_of(e: dict) -> dict:
    return {
        "T_vs_R": (e["target"], e["removed"]),  # target (-11) vs removed pose (-12/-13)
        "D_vs_T": (e["demorphed"], e["target"]),  # demorphed vs target (-11)
        "D_vs_R": (e["demorphed"], e["removed"]),  # demorphed vs removed (-12/-13)
    }


def main(argv=None) -> None:
    args = parse_args(argv)
    extracted_path = Path(args.extracted)
    interp_mode = extracted_path.name
    stats_dir = Path(args.output) if args.output else extracted_path.parent / STATS_SUBDIR

    store = EmbeddingStore(stats_dir.parent / CACHE_SUBDIR, fixed_dirs=(args.original,))
    entries = collect_entries(args.original, extracted_path)

    fname = f"stats_{interp_mode}_{BONAFIDE_ALGO}"
    stats_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=stats_dir / f"LOG_{fname}.log",
        level=logging.ERROR,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        encoding="utf-8",
    )

    results = ResultsCsv(stats_dir / f"{fname}.csv", BONAFIDE_FIELDS, ("pair",))
    results.init()
    done = results.done()
    todo = [e for e in entries if (e["pair"],) not in done]
    print(f"{len(entries) - len(todo)} bonafide pairs analyzed, {len(todo)} remaining")

    incomplete = 0
    for e in todo:
        stats, errors = compare(store, couples_of(e), args.threshold)
        if errors:
            # Not written, so it is retried on the next run instead of being marked done
            incomplete += 1
            continue
        results.append(
            {
                "pair": e["pair"],
                "subject": e["subject"],
                "target_pose": e["target_pose"],
                "removed_pose": e["removed_pose"],
                **stats_columns(BONAFIDE_LABELS, stats),
            }
        )
    if incomplete:
        print(f"{incomplete} pairs not written because a comparison failed (see LOG)")
    print(f"Embedding cache: {store.info()}")

    try:
        export_bonafide_sheets(
            entries,
            interp_mode,
            out_dir=stats_dir.parent / "comparisons" / BONAFIDE_ALGO,
        )
    except Exception:
        logger.exception("export_bonafide_sheets failed")
        traceback.print_exc()


if __name__ == "__main__":
    main()
