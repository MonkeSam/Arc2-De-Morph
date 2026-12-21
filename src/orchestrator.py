"""
Full pipeline: demorph -> distance -> gate check, each step in its own conda
environment. With --sanity_check it also runs the bona fide self-demorphing check.
"""
from common._paths import ROOT, SRC_DIR
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from common.const import (
    BONAFIDE_ALGO,
    CACHE_SUBDIR,
    DEFAULT_OUTPUT_ROOT,
    DEMORPH_SUBDIR,
    STATS_SUBDIR,
)
from common.utils import add_common_args, algorithm_code

ARC2FACE_ENV = "arc2face"
ANALYSIS_ENV = "deepface"
RUN_LOG_NAME = "run_log.jsonl"

DEMORPH_SCRIPT = SRC_DIR / "demorph" / "demorph.py"
BONAFIDE_SCRIPT = SRC_DIR / "demorph" / "bonafide_demorphing.py"
DISTANCE_SCRIPT = SRC_DIR / "distance" / "distance.py"
SELF_DISTANCE_SCRIPT = SRC_DIR / "distance" / "self_distance.py"
GATE_SCRIPT = SRC_DIR / "gate_check.py"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demorphing and analysis pipeline")
    parser = add_common_args(
        parser,
        output_dir=DEFAULT_OUTPUT_ROOT,
        output_required=False,
        output_help="Run folder for every output; relative names go inside src/outputs/ (default: Arc2DeMorph)",
    )
    parser.add_argument(
        "--num_steps", type=int, default=25, help="Number of diffusion steps"
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=3.0,
        help="Guidance scale for the diffusion model",
    )
    parser.add_argument(
        "--seed", type=int, default=23, help="Random seed for the diffusion model"
    )
    parser.add_argument(
        "--use_lcm", action="store_true", help="Use LCM for latent consistency"
    )
    parser.add_argument(
        "--randomize_seed",
        action="store_true",
        help="Randomize the seed for each image",
    )
    parser.add_argument(
        "--interp_mode",
        choices=["arcface-slerp", "encoded-slerp"],
        default="encoded-slerp",
        help="Interpolation mode used by Arc2Morph",
    )
    parser.add_argument(
        "--pose",
        type=int,
        choices=[-1, 1, 2, 3],
        default=-1,
        help="Pose of the removed reference image (-1 => all poses, 1 => -11, 2 => -12, 3 => -13)",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate plots inside stats_summary/plots/ (default: True; use --no-plot to disable)",
    )
    parser.add_argument(
        "--sanity_check",
        action="store_true",
        help="Also run the bona fide self-demorphing sanity check on the --original images",
    )
    parser.add_argument(
        "--arc2face_env", default=ARC2FACE_ENV, help=f"Demorphing conda env (default: {ARC2FACE_ENV})"
    )
    parser.add_argument(
        "--analysis_env", default=ANALYSIS_ENV, help=f"Analysis conda env (default: {ANALYSIS_ENV})"
    )
    parser.add_argument(
        "--dry_run", action="store_true", help="Print the commands without running them"
    )
    args = parser.parse_args(argv)
    # Children run from the repo root: make input folders independent of the cwd
    args.morphs = os.path.abspath(args.morphs)
    args.original = os.path.abspath(args.original)
    return args


def build_steps(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    """(conda env, command) for every step, in execution order."""
    poses = [1, 2, 3] if args.pose == -1 else [args.pose]
    alg_code = algorithm_code(args.algorithm)

    output_root = Path(args.output)
    demorph_dir = output_root / DEMORPH_SUBDIR
    stats_dir = output_root / STATS_SUBDIR
    bonafide_dir = demorph_dir / BONAFIDE_ALGO

    # Demorph caches next to the analysis cache, in per-method subfolders
    generation_flags = [
        "--cache_dir", output_root / CACHE_SUBDIR,
        "--interp_mode", args.interp_mode,
        "--num_steps", args.num_steps,
        "--guidance_scale", args.guidance_scale,
        "--seed", args.seed,
        *(["--use_lcm"] if args.use_lcm else []),
        *(["--randomize_seed"] if args.randomize_seed else []),
    ]

    steps: list[tuple[str, list]] = []
    for pose in poses:
        steps.append((args.arc2face_env, [
            "python", DEMORPH_SCRIPT,
            "--algorithm", args.algorithm,
            "--morphs", args.morphs,
            "--original", args.original,
            "--output", demorph_dir,
            "--pose", pose,
            *generation_flags,
        ]))
    if args.sanity_check:
        steps.append((args.arc2face_env, [
            "python", BONAFIDE_SCRIPT,
            "--original", args.original,
            "--output", bonafide_dir,
            *generation_flags,
        ]))

    steps.append((args.analysis_env, [
        "python", DISTANCE_SCRIPT,
        "--morphs", args.morphs,
        "--original", args.original,
        "--extracted", demorph_dir / alg_code / args.interp_mode,
        "--algorithm", args.algorithm,
        "--output", stats_dir,
        "--threshold", args.threshold,
    ]))
    if args.sanity_check:
        steps.append((args.analysis_env, [
            "python", SELF_DISTANCE_SCRIPT,
            "--original", args.original,
            "--extracted", bonafide_dir / args.interp_mode,
            "--output", stats_dir,
            "--threshold", args.threshold,
        ]))
    steps.append((args.analysis_env, [
        "python", GATE_SCRIPT,
        "--csv", stats_dir,
        "--threshold", args.threshold,
        "--plot" if args.plot else "--no-plot",
    ]))
    return [(env, [str(c) for c in cmd]) for env, cmd in steps]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def log_run(args: argparse.Namespace, argv: list[str]) -> None:
    """Append this run's parameters to <output>/run_log.jsonl, to compare runs later."""
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "commit": _git_commit(),
        "argv": argv,
        "args": vars(args),
    }
    with open(output_root / RUN_LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_step(conda: str, env: str, cmd: list[str]) -> None:
    command = [conda, "run", "-n", env, "--no-capture-output", *cmd]
    try:
        subprocess.run(command, check=True, cwd=ROOT)
    except subprocess.CalledProcessError as e:
        print(f"{Path(cmd[1]).name} failed (exit code {e.returncode}): {' '.join(cmd)}", file=sys.stderr)
        sys.exit(e.returncode)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    steps = build_steps(args)

    if args.dry_run:
        for env, cmd in steps:
            print(f"[{env}] {' '.join(cmd)}")
        return

    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        sys.exit("conda not found: activate conda or set CONDA_EXE")

    log_run(args, argv)
    for env, cmd in steps:
        print(f"Running [{env}]: {' '.join(cmd)}")
        run_step(conda, env, cmd)

    print(f"Pipeline completed. Summary available in: {Path(args.output) / 'stats_summary'}")


if __name__ == "__main__":
    main()
