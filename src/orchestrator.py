import common._paths
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from common._paths import resolve_output_dir
from common.const import DEFAULT_OUTPUT_ROOT, DEMORPH_SUBDIR, STATS_SUBDIR
from common.utils import add_common_args, algorithm_code

HERE = Path(__file__).resolve().parent
CONDA = (
    os.environ.get("CONDA_EXE") or shutil.which("conda") or sys.exit("conda not found")
)


def _resolve_output_root(raw_path: str | Path) -> Path:
    """Resolve existing or absolute paths directly, otherwise inside outputs/."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if (HERE / p).exists():
        return (HERE / p).resolve()
    return Path(resolve_output_dir(str(p)))


def _script_path(script_name: str, subdir: str) -> str:
    """Support scripts placed either in src/ or in src/<subdir>/."""
    if (HERE / script_name).is_file():
        return script_name
    nested = Path(subdir) / script_name
    if (HERE / nested).is_file():
        return str(nested)
    return script_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demorphing and analysis pipeline")
    parser = add_common_args(
        parser,
        output_dir=DEFAULT_OUTPUT_ROOT,
        output_required=False,
        output_help="Root directory for all outputs (demorphed images, distance statistics, and stats_summary)",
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
        help="Interpolation mode for the morphing",
    )
    parser.add_argument(
        "--pose",
        type=int,
        choices=[-1, 1, 2, 3],
        default=-1,
        help="Pose Id (-1 => all poses, 1 => -11, 2 => -12, 3 => -13)",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate plots inside stats_summary/plots/ (default: True; use --no-plot to disable)",
    )
    return parser.parse_args()


def run_step(env: str, cmd: list[str], log_path: Path | None = None) -> None:
    cmd = [str(c) for c in cmd]
    command = [CONDA, "run", "-n", env, "--no-capture-output", *cmd]
    try:
        if log_path is None:
            subprocess.run(command, check=True, cwd=HERE)
        else:
            with (
                open(log_path, "w", encoding="utf-8") as log,
                subprocess.Popen(
                    command,
                    cwd=HERE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                ) as proc,
            ):
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line, end="")
                    log.write(line)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
    except subprocess.CalledProcessError as e:
        print(
            f"{cmd[1]} failed (exit code {e.returncode}): {' '.join(cmd)}",
            file=sys.stderr,
        )
        sys.exit(e.returncode)


def main() -> None:
    args = parse_args()

    all_poses = (1, 2, 3)
    poses = list(all_poses) if args.pose == -1 else [args.pose]
    algorithm = args.algorithm
    alg_code = algorithm_code(algorithm)

    output_root = _resolve_output_root(args.output)
    output_demorph = output_root / DEMORPH_SUBDIR
    stats_path = output_root / STATS_SUBDIR
    extracted_dir = output_demorph / alg_code / args.interp_mode

    for d in (output_demorph, stats_path):
        d.mkdir(parents=True, exist_ok=True)

    demorph_script = _script_path("demorph.py", "demorph")
    distance_script = _script_path("distance.py", "distance")
    gate_script = _script_path("gate_check.py", "")

    def demorph_cmd(pose: int) -> list[str]:
        return [
            "python",
            demorph_script,
            "--algorithm",
            algorithm,
            "--morphs",
            str(args.morphs),
            "--original",
            str(args.original),
            "--output",
            str(output_demorph),
            "--num_steps",
            str(args.num_steps),
            "--guidance_scale",
            str(args.guidance_scale),
            "--seed",
            str(args.seed),
            "--interp_mode",
            args.interp_mode,
            "--pose",
            str(pose),
            *(["--use_lcm"] if args.use_lcm else []),
            *(["--randomize_seed"] if args.randomize_seed else []),
        ]

    steps: list[tuple[str, list[str], Path | None]] = []
    for pose in poses:
        steps.append(("arc2face", demorph_cmd(pose), None))

    steps.extend(
        [
            (
                "deepface",
                [
                    "python",
                    distance_script,
                    "--morphs",
                    str(args.morphs),
                    "--original",
                    str(args.original),
                    "--extracted",
                    str(extracted_dir),
                    "--algorithm",
                    algorithm,
                    "--output",
                    str(stats_path),
                    "--threshold",
                    str(args.threshold),
                ],
                None,
            ),
            (
                "deepface",
                [
                    "python",
                    gate_script,
                    "--csv",
                    str(stats_path),
                    "--plot" if args.plot else "--no-plot",
                ],
                None,
            ),
        ]
    )

    for env, cmd, log_path in steps:
        print(f"Running: {' '.join(map(str, cmd))}")
        run_step(env, cmd, log_path)

    print(f"Pipeline completed. Summary available in: {output_root / 'stats_summary'}")


if __name__ == "__main__":
    main()
