import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import common._paths
import argparse
import csv
import hashlib
import logging
import os
import traceback
from functools import lru_cache

import numpy as np

from common._paths import resolve_output_dir
from common.compare_view import export_bonafide_sheets
from common.const import (
    BONAFIDE_ALGO,
    BONAFIDE_FIELDS,
    BONAFIDE_LABELS,
    CACHE_SUBDIR,
    STATS_SUBDIR,
    THRESHOLD,
    column,
)
from common.utlis import INV_SELF_PATTERN, original_name
from distance.distance import DETECTOR, MODEL, _compute

logger = logging.getLogger(__name__)

EMB_DIR: Path = Path(".")
FIXED_DIRS: tuple[str, ...] = ()


def _is_fixed(path: str) -> bool:
    return os.path.abspath(path).startswith(FIXED_DIRS)


def _cache_file(path: str) -> Path:
    key = f"{os.path.abspath(path)}|{MODEL}|{DETECTOR}"
    h = hashlib.sha1(key.encode()).hexdigest()[:12]
    return EMB_DIR / f"{Path(path).stem}_{h}.npy"


@lru_cache(maxsize=None)
def get_embeddings(path: str) -> np.ndarray:
    """Lookup order: memory -> disk (original images only) -> InsightFace."""
    if not _is_fixed(path):
        return _compute(path)

    f = _cache_file(path)
    if f.is_file():
        try:
            return np.load(f)
        except Exception:
            pass

    emb = _compute(path)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, emb)
    os.replace(tmp, f)
    return emb


def get_stats(couples: dict[str, tuple[str, str]], threshold: float) -> dict[str, dict]:
    results = {}
    for label, (p1, p2) in couples.items():
        try:
            emb1 = get_embeddings(p1)[0]
            emb2 = get_embeddings(p2)[0]
            d = float(
                1.0 - np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            )
            results[label] = {"distance": d, "verified": d <= threshold}
        except ValueError as e:
            msg = f"{e} calculating {label} with img1={p1} and img2={p2}"
            print(msg)
            logger.error(msg)
    return results


def load_done(output_file: str) -> set[str]:
    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        return set()
    done = set()
    with open(output_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("pair"):
                done.add(row["pair"])
    return done


def init_csv(output_file: str) -> None:
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=BONAFIDE_FIELDS).writeheader()


def append_row(entry: dict, output_file: str) -> None:
    row = {
        "pair": entry["pair"],
        "subject": entry["subject"],
        "target_pose": entry["target_pose"],
        "removed_pose": entry["removed_pose"],
    }
    for lab in BONAFIDE_LABELS:
        r = entry["stats"].get(lab)
        row[column(lab, "distance")] = r["distance"] if r else ""
        row[column(lab, "verified")] = r["verified"] if r else ""

    with open(output_file, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=BONAFIDE_FIELDS).writerow(row)


def main():
    global EMB_DIR, FIXED_DIRS

    parser = argparse.ArgumentParser(
        description="Biometric distance & comparison sheets for bonafide self-demorphing"
    )
    parser.add_argument(
        "--original",
        type=str,
        default="datasets/FEIFaceDB",
        help="Folder with bonafide images",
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
        "--threshold", type=float, default=THRESHOLD, help="Similarity threshold"
    )
    args = parser.parse_args()

    extracted_path = Path(args.extracted)
    interp_mode = extracted_path.name
    run_root = extracted_path.parent
    stats_dir = Path(args.output) if args.output else (run_root / STATS_SUBDIR)

    EMB_DIR = stats_dir.parent / CACHE_SUBDIR
    FIXED_DIRS = (os.path.join(os.path.abspath(args.original), ""),)

    entries = []
    for name in sorted(os.listdir(extracted_path)):
        m = INV_SELF_PATTERN.match(name)
        if not m:
            continue

        subj = m["subj"]
        t_pose = m["t_pose"]
        r_subj = m["r_subj"]
        r_pose = m["r_pose"]

        target_path = os.path.join(args.original, original_name(subj, t_pose))
        removed_path = os.path.join(args.original, original_name(r_subj, r_pose))
        demorphed_path = os.path.join(extracted_path, name)

        if not (os.path.isfile(target_path) and os.path.isfile(removed_path)):
            print(f"[SKIPPED] {name}: missing original image(s)")
            continue

        pair_id = f"{subj}-{t_pose}_REMOVED_{r_subj}-{r_pose}"
        entries.append(
            {
                "pair": pair_id,
                "subject": subj,
                "target_pose": t_pose,
                "removed_pose": r_pose,
                "target": target_path,
                "removed": removed_path,
                "demorphed": demorphed_path,
            }
        )

    fname = f"stats_{interp_mode}_{BONAFIDE_ALGO}"
    log_file = os.path.join(stats_dir, f"LOG_{fname}.log")
    out_file = os.path.join(stats_dir, f"{fname}.csv")

    os.makedirs(stats_dir, exist_ok=True)
    logging.basicConfig(
        filename=log_file,
        level=logging.ERROR,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        encoding="utf-8",
    )

    init_csv(out_file)
    done = load_done(out_file)
    todo = [e for e in entries if e["pair"] not in done]
    print(f"{len(entries) - len(todo)} bonafide pairs analyzed, {len(todo)} remaining")

    for e in todo:
        couples = {
            "T_vs_R": (
                e["target"],
                e["removed"],
            ),  # target (-11) vs removed pose (-12/-13)
            "D_vs_T": (e["demorphed"], e["target"]),  # demorphed vs target (-11)
            "D_vs_R": (e["demorphed"], e["removed"]),  # demorphed vs removed (-12/-13)
        }
        stats = get_stats(couples, args.threshold)
        append_row({**e, "stats": stats}, out_file)

    print(f"Embedding cache: {get_embeddings.cache_info()}")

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
