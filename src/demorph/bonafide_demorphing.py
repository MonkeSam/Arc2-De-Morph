"""
Sanity check: cross-pose self-demorphing on bona fide images.

For every subject the -11 image is the target and the -12 / -13 images of the same
subject are removed from it, as if the target were a morph.
"""
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common._paths import ROOT, resolve_output_dir
import argparse
import os

from common.const import CACHE_SUBDIR, DEFAULT_BONAFIDE_ROOT
from common.utils import inv_name, original_name, subject_id

TARGET_POSE = "11"
REMOVED_POSES = ("12", "13")
DEFAULT_ORIGINAL = str(ROOT / "datasets" / "FEIFaceDB")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-demorphing cross-pose using bonafide images"
    )
    parser.add_argument(
        "--original",
        type=str,
        default=DEFAULT_ORIGINAL,
        help=f"Folder with bonafide images (default: {DEFAULT_ORIGINAL})",
    )
    parser.add_argument(
        "--output",
        type=resolve_output_dir,
        default=DEFAULT_BONAFIDE_ROOT,
        help="Run folder; relative names go inside src/outputs/ (default: sanity_check)",
    )
    parser.add_argument(
        "--interp_mode",
        choices=["arcface-slerp", "encoded-slerp"],
        default="encoded-slerp",
    )
    parser.add_argument("--num_steps", type=int, default=25)
    parser.add_argument("--guidance_scale", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--use_lcm", action="store_true")
    parser.add_argument("--randomize_seed", action="store_true")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Cache of identity embeddings and pose conditions (default: <output>/embeddings_cache)",
    )
    parser.add_argument(
        "--no_cache", action="store_true", help="Do not read or write the disk cache"
    )
    return parser.parse_args(argv)


def collect_jobs(original_dir):
    """(target path, removed path) for every subject with the -11 image and a -12/-13 image."""
    subjects = sorted(
        {
            subject_id(Path(name).stem)
            for name in os.listdir(original_dir)
            if os.path.isfile(os.path.join(original_dir, name))
            and not name.startswith(".")
        },
        key=lambda s: int(s) if s.isdigit() else s,
    )

    jobs = []
    for subj in subjects:
        target_path = os.path.join(original_dir, original_name(subj, TARGET_POSE))
        if not os.path.isfile(target_path):
            continue
        for rem_pose in REMOVED_POSES:
            remove_path = os.path.join(original_dir, original_name(subj, rem_pose))
            if os.path.isfile(remove_path):
                jobs.append((target_path, remove_path))
    return jobs


def main(argv=None):
    args = parse_args(argv)
    # Imported here so that --help works without loading the Arc2Face stack
    from demorph.demorph import generate_image, randomize_seed_fn, resolve_cache_dir

    out_dir = os.path.join(args.output, args.interp_mode)
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = resolve_cache_dir(args, Path(args.output) / CACHE_SUBDIR)

    for target_path, remove_path in collect_jobs(args.original):
        # e.g. "INV_1-11_REMOVED_1-12.png"
        out_name = inv_name(Path(target_path).stem, Path(remove_path).stem)
        out_path = os.path.join(out_dir, out_name)
        if os.path.exists(out_path):
            continue

        print(f"Generating {out_name}...")
        img = generate_image(
            morphed_path=target_path,
            remove_path=remove_path,
            num_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            seed=randomize_seed_fn(args.seed, args.randomize_seed),
            num_images=1,
            use_lcm=args.use_lcm,
            interp_mode=args.interp_mode,
            cache_dir=cache_dir,
        )
        img.save(out_path)


if __name__ == "__main__":
    main()
