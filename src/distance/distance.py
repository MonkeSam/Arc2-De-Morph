"""
Identity verification on demorphed images: one CSV row per (morph, pose) with the
cosine distance and verified flag of every comparison in common.const.LABELS.
"""
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import common._paths  # noqa: F401  (sets up sys.path)
import argparse
import logging
import os
import traceback
from collections import defaultdict

from common.compare_view import export_sheets
from common.const import CACHE_SUBDIR, FIELDS, LABELS, POSES
from common.embeddings import EmbeddingStore, ResultsCsv, compare, stats_columns
from common.utils import (
    INV_PATTERN,
    add_common_args,
    algorithm_code,
    morph_pattern,
    original_name,
    subject_id,
)

logger = logging.getLogger(__name__)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demorphed distance")
    parser = add_common_args(
        parser, "distance_stats", "Output directory for the stats CSV"
    )
    parser.add_argument(
        "--extracted",
        type=str,
        required=True,
        help="Folder with the demorphed images: <demorph output>/<CXX>/<interp_mode>",
    )
    return parser.parse_args(argv)


def collect_entries(morphs_dir, original_dir, extracted_dir, algorithm):
    """One entry per (morph, pose) whose two demorphed images exist."""
    # Demorphed images grouped by (morph stem, pose)
    inv_by_stem = defaultdict(dict)
    for name in sorted(os.listdir(extracted_dir)):
        m = INV_PATTERN.match(name)
        if m:
            inv_by_stem[(m["stem"], m["pose"])][m["subject"]] = os.path.join(
                extracted_dir, name
            )

    morph_re = morph_pattern(algorithm)
    entries = []
    for name in sorted(os.listdir(morphs_dir)):
        m = morph_re.match(name)
        if not m:
            continue
        stem = m["stem"]
        crim_id = subject_id(m["criminal"])
        acc_id = subject_id(m["accomplice"])

        for pose in POSES:
            by_removed = inv_by_stem.get((stem, pose), {})
            if crim_id not in by_removed or acc_id not in by_removed:
                print(f"[SKIPPED] {name}: pose {pose} missing")
                continue

            entries.append(
                {
                    "morph_stem": stem,
                    "pose": pose,
                    "morphed": os.path.join(morphs_dir, name),
                    "criminal": os.path.join(original_dir, original_name(crim_id, pose)),
                    "accomplice": os.path.join(original_dir, original_name(acc_id, pose)),
                    "demorphed_criminal": by_removed[acc_id],  # accomplice removed
                    "demorphed_accomplice": by_removed[crim_id],  # criminal removed
                }
            )
    return entries


def couples_of(e: dict) -> dict:
    return {
        "A_vs_C": (e["accomplice"], e["criminal"]),
        "M_vs_C": (e["morphed"], e["criminal"]),
        "M_vs_A": (e["morphed"], e["accomplice"]),
        "DC_vs_A": (e["demorphed_criminal"], e["accomplice"]),
        "DC_vs_C": (e["demorphed_criminal"], e["criminal"]),
        "DA_vs_C": (e["demorphed_accomplice"], e["criminal"]),
        "DA_vs_A": (e["demorphed_accomplice"], e["accomplice"]),
    }


def main(argv=None) -> None:
    args = parse_args(argv)
    algorithm = algorithm_code(args.algorithm)
    interp_mode = Path(args.extracted).name  # "arcface-slerp" or "encoded-slerp"
    output = Path(args.output)

    # Cache next to distance_stats: one cache per run folder
    store = EmbeddingStore(output.parent / CACHE_SUBDIR, fixed_dirs=(args.morphs, args.original))
    entries = collect_entries(args.morphs, args.original, args.extracted, algorithm)

    fname = f"stats_{interp_mode}_{algorithm}"
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=output / f"LOG_{fname}.log",
        level=logging.ERROR,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        encoding="utf-8",
    )

    results = ResultsCsv(output / f"{fname}.csv", FIELDS, ("morph", "pose"))
    results.init()
    done = results.done()
    todo = [e for e in entries if (e["morph_stem"], str(e["pose"])) not in done]
    print(f"{len(entries) - len(todo)} (morph, pose) analyzed, {len(todo)} not analyzed")

    incomplete = 0
    for e in todo:
        stats, errors = compare(store, couples_of(e), args.threshold)
        if errors:
            # Not written, so it is retried on the next run instead of being marked done
            incomplete += 1
            continue
        results.append(
            {
                "morph": e["morph_stem"],
                "pose": e["pose"],
                "criminal": Path(e["criminal"]).stem,
                "accomplice": Path(e["accomplice"]).stem,
                **stats_columns(LABELS, stats),
            }
        )
    if incomplete:
        print(f"{incomplete} (morph, pose) not written because a comparison failed (see LOG)")
    print(f"Embedding cache: {store.info()}")

    # Comparison sheets: a failure here must not affect the statistics
    try:
        export_sheets(entries, interp_mode, out_dir=output.parent / "comparisons" / algorithm)
    except Exception:
        logger.exception("export_sheets failed")
        traceback.print_exc()


if __name__ == "__main__":
    main()
