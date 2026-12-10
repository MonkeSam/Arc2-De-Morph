import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import common._paths
import argparse, csv, hashlib, logging, os, re, traceback
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import cv2
from insightface.app import FaceAnalysis
from common.utlis import *
from common.const import *
from common.compare_view import export_sheets

# MODEL = "ArcFace"
# DETECTOR = "mtcnn"

MODEL = "buffalo_l"
DETECTOR = "scrfd"

logger = logging.getLogger(__name__)

_face_app = None


def _get_face_app():
    global _face_app
    if _face_app is None:
        _face_app = FaceAnalysis(
            name=MODEL,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        _face_app.prepare(ctx_id=0, det_size=(320, 320))
    return _face_app


# ----------------------------------------------------------------------------
# Embeddings (memory cache for all images, disk cache for the fixed ones)
# ----------------------------------------------------------------------------
def _compute(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image at {path}")
    faces = _get_face_app().get(img)
    if not faces:
        raise ValueError(f"Face could not be detected in {path}")
    # Sort by bounding box area (descending) to avoid small false positives
    faces.sort(
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True
    )
    return np.array([f.normed_embedding for f in faces])


def _is_fixed(path):
    """
    True for images that never change between runs (morphs and originals).
    FIXED_DIRS ends with a separator, so "/data/morphs_out" doesn't match "/data/morphs".
    """
    return os.path.abspath(path).startswith(FIXED_DIRS)


def _cache_file(path):
    key = f"{os.path.abspath(path)}|{MODEL}|{DETECTOR}"
    h = hashlib.sha1(key.encode()).hexdigest()[:12]
    return EMB_DIR / f"{Path(path).stem}_{h}.npy"


@lru_cache(maxsize=None)
def get_embeddings(path):
    """
    Returns the embeddings (n_faces x 512) of an image.
    Lookup order: memory -> disk (fixed images only) -> DeepFace.represent.
    """
    if not _is_fixed(path):  # demorphed: memory cache only
        return _compute(path)

    f = _cache_file(path)
    if f.is_file():
        try:
            return np.load(f)
        except Exception:  # corrupted file: recompute
            pass

    emb = _compute(path)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, emb)
    os.replace(tmp, f)  # atomic write
    return emb


def get_stats(couples, threshold):
    """
    Analyzing every combination distance with InsightFace embeddings.
    """
    results = {}
    for c, (p1, p2) in couples.items():
        try:
            emb1 = get_embeddings(p1)[0]
            emb2 = get_embeddings(p2)[0]
            d = float(
                1.0 - np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            )
            results[c] = {"distance": d, "verified": d <= threshold}
        except ValueError as e:
            message = f"{e} calculating {c} with img1_path = {p1} and img2_path = {p2}"
            print(message)
            logger.error(message)

    return results


# ----------------------------------------------------------------------------
# CSV helpers
# ----------------------------------------------------------------------------
def load_done(output_file):
    """
    Returns the (morph, pose) pairs that are already listed in the CSV file.
    """
    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        return set()
    done = set()
    with open(output_file, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("morph") and row.get("pose") not in (None, ""):
                done.add((row["morph"], str(row["pose"])))
    return done


def init_csv(output_file):
    """
    Initializing csv file with header if absent
    """
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        with open(output_file, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()


def append_row(entry, output_file):
    """
    Append to the csv file results returned after analysis.
    """
    row = {
        "morph": entry["morph"],
        "pose": entry["pose"],
        "criminal": entry["criminal"],
        "accomplice": entry["accomplice"],
    }
    for l in LABELS:
        r = entry["stats"].get(l)
        row[column(l, "distance")] = r["distance"] if r else ""
        row[column(l, "verified")] = r["verified"] if r else ""

    with open(output_file, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demorphed distance")
    parser = add_common_args(
        parser, "./distance_stats/", "Output directory for stats.csv"
    )
    parser.add_argument(
        "--extracted", type=str, required=True, help="Directory of the extracted images"
    )
    args = parser.parse_args()

    ALGORITHM = algorithm_code(args.algorithm)
    threshold = args.threshold
    interp_mode = Path(args.extracted).name  # "arcface-slerp" or "encoded-slerp"
    # Cache next to distance_stats: one cache per generation
    EMB_DIR = Path(args.output).parent / CACHE_SUBDIR
    FIXED_DIRS = tuple(
        os.path.join(os.path.abspath(d), "") for d in (args.morphs, args.original)
    )

    # Demorphed images grouped by (morph stem, pose)
    inv_by_stem = defaultdict(list)
    for name in sorted(os.listdir(args.extracted)):
        m = INV_PATTERN.match(name)
        if m:
            stem, removed_subj, pose = m["stem"], m["subject"], m["pose"]
            inv_by_stem[(stem, pose)].append(
                {"path": os.path.join(args.extracted, name), "removed": removed_subj}
            )

    """
    For each morphed image are extracted useful data to identify subjects,
    then for each pose are stored paths and names needed for image analysis.
    """
    MORPH_RE = morph_pattern(ALGORITHM)
    paths = []
    for name in sorted(os.listdir(args.morphs)):
        m = MORPH_RE.match(name)
        if not m:
            continue
        stem = m["stem"]
        crim_id = subject_id(m["criminal"])
        acc_id = subject_id(m["accomplice"])

        for pose in POSES:
            criminal = original_name(crim_id, pose)
            accomplice = original_name(acc_id, pose)

            by_subject = {
                f["removed"]: f["path"] for f in inv_by_stem.get((stem, pose), [])
            }
            if crim_id not in by_subject or acc_id not in by_subject:
                print(f"[SKIPPED] {name}: pose {pose} missing ")
                continue

            paths.append(
                {
                    "morph_stem": stem,
                    "pose": pose,
                    "morphed": os.path.join(args.morphs, name),
                    "criminal": os.path.join(args.original, criminal),
                    "accomplice": os.path.join(args.original, accomplice),
                    "demorphed_criminal": by_subject[acc_id],  # accomplice removed
                    "demorphed_accomplice": by_subject[crim_id],  # criminal removed
                }
            )

    fname = f"stats_{os.path.basename(os.path.normpath(args.extracted))}_{ALGORITHM}"
    log_file = os.path.join(args.output, f"LOG_{fname}.log")
    out_file = os.path.join(args.output, fname + ".csv")

    os.makedirs(args.output, exist_ok=True)
    logging.basicConfig(
        filename=log_file,
        level=logging.ERROR,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        encoding="utf-8",
    )

    init_csv(out_file)
    done = load_done(out_file)
    todo = [p for p in paths if (p["morph_stem"], str(p["pose"])) not in done]
    print(f"{len(paths) - len(todo)} (morph, pose) analyzed, {len(todo)} not analyzed")

    """
    Every stored data (paths and names) are passed to the analysis function and the results
    will be stored in a .csv file appending stats returned.
    """
    for p in todo:
        compare_couples = {
            "A_vs_C": (p["accomplice"], p["criminal"]),
            "M_vs_C": (p["morphed"], p["criminal"]),
            "M_vs_A": (p["morphed"], p["accomplice"]),
            "DC_vs_A": (p["demorphed_criminal"], p["accomplice"]),
            "DC_vs_C": (p["demorphed_criminal"], p["criminal"]),
            "DA_vs_C": (p["demorphed_accomplice"], p["criminal"]),
            "DA_vs_A": (p["demorphed_accomplice"], p["accomplice"]),
        }
        stats = get_stats(compare_couples, threshold)
        append_row(
            {
                "morph": p["morph_stem"],
                "pose": p["pose"],
                "criminal": os.path.splitext(os.path.basename(p["criminal"]))[0],
                "accomplice": os.path.splitext(os.path.basename(p["accomplice"]))[0],
                "stats": stats,
            },
            out_file,
        )
    print(f"Embedding cache: {get_embeddings.cache_info()}")

    # Generating comparison views: a failure here must not affect the statistics
    try:
        export_sheets(
            paths,
            interp_mode,
            out_dir=Path(args.output).parent / "comparisons" / ALGORITHM,
        )
    except Exception:
        logger.exception("export_sheets failed")
        traceback.print_exc()
