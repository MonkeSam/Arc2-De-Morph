import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from common._paths import resolve_output_dir
import argparse
import os
from pathlib import Path


from common.utlis import inv_name, original_name, subject_id
from demorph.demorph import generate_image, randomize_seed_fn


def main():
    parser = argparse.ArgumentParser(
        description="Self-demorphing cross-pose using bonafide images"
    )
    parser.add_argument(
        "--original",
        type=str,
        default="datasets/FEIFaceDB",
        help="Folder with bonafide images",
    )
    parser.add_argument(
        "--output",
        type=resolve_output_dir,
        default="sanity_check",
        help="Nome della cartella di run dentro src/outputs/",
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
    args = parser.parse_args()

    out_dir = os.path.join(args.output, args.interp_mode)
    os.makedirs(out_dir, exist_ok=True)

    # Trova tutti gli ID soggetto univoci nella cartella (es. "1", "2", "3"...)
    subjects = sorted(
        {
            subject_id(Path(name).stem)
            for name in os.listdir(args.original)
            if os.path.isfile(os.path.join(args.original, name))
            and not name.startswith(".")
        },
        key=lambda s: int(s) if s.isdigit() else s,
    )

    for subj in subjects:
        target_name = original_name(subj, "11")  # es. "1-11.jpg"
        target_path = os.path.join(args.original, target_name)
        if not os.path.isfile(target_path):
            continue

        for rem_pose in ("12", "13"):
            remove_name = original_name(subj, rem_pose)  # es. "1-12.jpg" poi "1-13.jpg"
            remove_path = os.path.join(args.original, remove_name)
            if not os.path.isfile(remove_path):
                continue

            # Nome output: es. "INV_1-11_REMOVED_1-12.png"
            out_name = inv_name(Path(target_path).stem, Path(remove_path).stem)
            out_path = os.path.join(out_dir, out_name)
            if os.path.exists(out_path):
                continue

            print(f"Generating {out_name}...")
            seed = randomize_seed_fn(args.seed, args.randomize_seed)
            img = generate_image(
                morphed_path=target_path,
                remove_path=remove_path,
                num_steps=args.num_steps,
                guidance_scale=args.guidance_scale,
                seed=seed,
                num_images=1,
                use_lcm=args.use_lcm,
                interp_mode=args.interp_mode,
            )
            img.save(out_path)


if __name__ == "__main__":
    main()
