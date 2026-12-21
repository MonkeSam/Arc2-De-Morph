# Arc2(De)Morph

This is an [MI@Biolab](https://miatbiolab.csr.unibo.it/) research project on face demorphing. Starting from a morphed image and one of the two contributing subjects, it reconstructs the other subject's face and then measures how well identities are recovered. Morphed images come from the [FEI Morph Dataset](https://miatbiolab.csr.unibo.it/fei-morph-dataset/) and were generated with [Arc2Morph](https://github.com/MI-BioLab/arc2morph.git).

Demorphing inverts the Arc2Morph slerp at `t = 0.5` (in ArcFace space or in CLIP-encoded space). It generates the face with [Arc2Face](https://github.com/foivospar/Arc2Face.git), taking the pose from the morph with EMOCA. Identity analysis uses InsightFace `buffalo_l` cosine distance.

## Repository layout

```bash
Arc2-De-Morph/
├── pairs_rel.txt            # list of FEI image pairs used to generate the morphs (Arc2Morph --pairs format)
├── tests/                   # pytest suite, runs without GPU
└── src/
    ├── orchestrator.py      # runs the full pipeline (demorph -> distance -> gate check)
    ├── gate_check.py        # markdown report with tables and plots from the distance CSVs
    ├── demorph/
    │   ├── demorph.py              # demorphing of morphed images
    │   └── bonafide_demorphing.py  # sanity check: cross-pose self-demorphing on bona fide images
    ├── distance/
    │   ├── distance.py             # identity verification on demorphed images
    │   └── self_distance.py        # identity verification for the sanity check
    ├── common/
    │   ├── embeddings.py           # InsightFace embeddings, disk cache, resumable CSVs
    │   ├── compare_view.py         # comparison sheets (one PNG per morph and pose)
    │   ├── compare_server.py       # builds viewer.html to compare comparison sheets
    │   └── ...                     # paths, constants and naming helpers
    └── outputs/             # default location of every output (created at run time)
```

## Installation

```bash
git clone https://github.com/MonkeSam/Arc2-De-Morph.git
cd Arc2-De-Morph
```

Demorphing and analysis need two separate conda environments. By default the orchestrator calls them **`arc2face`** and **`deepface`**. Use `--arc2face_env` / `--analysis_env` if yours have other names.

### Demorphing (`arc2face` environment)

Set up [Arc2Face](https://github.com/foivospar/Arc2Face.git) with ControlNet and EMOCA, following the [Arc2Morph](https://github.com/MI-BioLab/arc2morph.git) README, in a conda environment named `arc2face`.

`demorph.py` looks for the Arc2Face setup in the folder given by the `ARC2FACE_DIR` environment variable, which defaults to the repository root:

| Path inside `ARC2FACE_DIR` | Content |
|---|---|
| `arc2face/` | Arc2Face Python package (`from arc2face import ...`) |
| `models/encoder`, `models/arc2face`, `models/controlnet` | Arc2Face weights |
| `models/antelopev2/` | InsightFace detector/recognizer used by Arc2Face |
| `external/emoca/assets/EMOCA/models/` | EMOCA weights (`EMOCA_v2_lr_mse_20`) |

So you can either point to your Arc2Face clone:

```bash
export ARC2FACE_DIR=<arc2face_dir>
```

or link its folders into the repository root (they are git-ignored):

```bash
ln -s <arc2face_dir>/arc2face arc2face
ln -s <arc2face_dir>/models models
ln -s <arc2face_dir>/external external
```

A CUDA GPU is required (`cuda:0`).

### Analysis (`deepface` environment)

The name `deepface` is historical: the analysis now uses [InsightFace](https://github.com/deepinsight/insightface).

```bash
conda create -n deepface python=3.10
conda activate deepface
pip install insightface onnxruntime-gpu
pip install pandas matplotlib tabulate
pip install pytest  # only to run the tests
```

The `buffalo_l` model is downloaded automatically by InsightFace on first use.

## Usage

> To generate morphed images, use `morph_multiple.py` as described in the [Arc2Morph](https://github.com/MI-BioLab/arc2morph.git) repository. `pairs_rel.txt` is the pair list used for this project.

Every script accepts `--help` / `-h` for a description of its arguments. The examples are run from the repository root, but any folder works.

### Paths

- Any **relative** `--output` path is placed under `src/outputs/` (e.g. `--output my_run` → `src/outputs/my_run`). A leading `outputs/` or `src/outputs/` is not duplicated. Absolute paths are used as they are.
- Image folders (`--morphs`, `--original`) are normal paths: relative ones are relative to the folder you launch the command from.

### Algorithm code

`--algorithm` takes the **two digits** of the Arc2Morph algorithm code: `05` for `C05`, `24` for `C24`. Passing `C05` is rejected.

### Orchestrator

`orchestrator.py` runs the pipeline end to end, each step in its own environment through `conda run`:

1. `demorph.py` once per selected pose (`arc2face`)
2. with `--sanity_check`: `bonafide_demorphing.py` (`arc2face`)
3. `distance.py` (`deepface`)
4. with `--sanity_check`: `self_distance.py` (`deepface`)
5. `gate_check.py` (`deepface`)

```bash
python src/orchestrator.py --morphs <morphed_imgs_dir> --original <original_imgs_dir> --algorithm <XX> [--output <run_name>] [--sanity_check]
```

Main flags:
- `--output`: run folder, default `Arc2DeMorph` → `src/outputs/Arc2DeMorph/`.
- `--interp_mode`: `encoded-slerp` (default) or `arcface-slerp`. One mode per run.
- `--pose`: pose of the **reference image that is removed** from the morph: `1` → `-11`, `2` → `-12`, `3` → `-13`, `-1` (default) → all three. The generated face always takes its pose from the morph.
- `--threshold`: verification threshold (cosine distance), default `0.748748`. It is used by both `distance.py` and the gate check plots.
- `--sanity_check`: also run the bona fide sanity check on the `--original` images (see [Sanity check](#sanity-check-bona-fide-self-demorphing)).
- `--num_steps`, `--guidance_scale`, `--seed`, `--use_lcm`, `--randomize_seed`: forwarded to the demorphing scripts.
- `--plot` / `--no-plot`: generate plots in the summary (default on).
- `--dry_run`: print the commands without running them.

#### Output

```bash
src/outputs/Arc2DeMorph/
├── run_log.jsonl                    # one line per run: date, git commit, all parameters
├── invslerp/<CXX>/<interp_mode>/    # demorphed images: INV_<morph>_REMOVED_<subject>-<pose>.png
├── invslerp/BONAFIDE/<interp_mode>/ # sanity check images (with --sanity_check)
├── distance_stats/                  # stats_<interp_mode>_<CXX|BONAFIDE>.csv + LOG_*.log
├── embeddings_cache/                # caches, one subfolder per method (see Caches)
├── comparisons/<CXX|BONAFIDE>/<interp_mode>/ # one comparison sheet per comparison
└── stats_summary/                   # gate_result.md + plots/
```

Running more algorithms or interpolation modes with the same `--output` adds them to the same run folder. The gate check then also produces a cross-generation comparison. Every step skips what is already done, so an interrupted run can simply be started again.

### Run the scripts individually

#### Demorph

> `arc2face` environment.

```bash
python src/demorph/demorph.py --morphs <morphed_imgs_dir> --original <original_imgs_dir> --algorithm <XX> --output <output_dir> --pose <1|2|3>
```

- `--pose` defaults to `1` (`-11`). Unlike the orchestrator, `-1` is not accepted.
- `--interp_mode` defaults to `encoded-slerp`.
- `--num_steps` (25), `--guidance_scale` (3.0), `--seed` (23) and `--use_lcm` work as in Arc2Morph. `--randomize_seed` draws a new seed for every image.
- Default output: `src/outputs/demorph/`. Images are written to `<output>/<CXX>/<interp_mode>/`.
- Images that already exist are skipped.
- Identity embeddings and the morph's EMOCA pose condition are cached in `--cache_dir` (default `<output>/../embeddings_cache`, see [Caches](#caches)). `--no_cache` keeps them in memory only.

#### Distance

> `deepface` environment.

Computes the cosine distance between demorphed, morphed and original images, and writes one row per (morph, pose) to a CSV.

```bash
python src/distance/distance.py --morphs <morphed_imgs_dir> --original <original_imgs_dir> --algorithm <XX> --extracted <demorph_output>/<CXX>/<interp_mode> --output <run_dir>/distance_stats
```

- `--extracted` must point to the `<CXX>/<interp_mode>` folder. The interpolation mode is read from its name.
- `--threshold` defaults to `0.748748` (cosine distance, `<=` means verified).
- Default output: `src/outputs/distance_stats/`.
- Embeddings of morphs and originals are cached in `embeddings_cache/`, next to the output folder (see [Caches](#caches)).
- Comparison sheets are written to `comparisons/<CXX>/<interp_mode>/`, next to the output folder.
- (morph, pose) rows already in the CSV are skipped. If a comparison fails (e.g. no face detected), the row is not written: the error goes to the `LOG_*.log` file and the row is tried again on the next run.

Compared pairs (columns `<pair>_distance` and `<pair>_verified`):

| Pair | Meaning |
|---|---|
| `A_vs_C` | accomplice vs criminal |
| `M_vs_C`, `M_vs_A` | morph vs criminal / accomplice |
| `DC_vs_C`, `DA_vs_A` | demorphed criminal vs criminal, demorphed accomplice vs accomplice (should match) |
| `DC_vs_A`, `DA_vs_C` | demorphed criminal vs accomplice, demorphed accomplice vs criminal (should not match) |

#### Gate check

> `deepface` environment.

Turns the distance CSVs into a markdown report with tables and plots.

```bash
python src/gate_check.py --csv <run_dir> [--output <summary_dir>] [--threshold <t>] [--no-plot]
```

- `--csv` accepts a CSV file, a `distance_stats/` folder or a run folder that contains `distance_stats/`. Both morph CSVs and sanity check CSVs are recognised.
- Default output: `<run_dir>/stats_summary/`. On every run `gate_result.md` and `plots/` are replaced; other files in that folder are left alone. The run folder itself (or one of its parents) is refused as output.
- `--threshold` is the one drawn in the plots: pass the same value given to `distance.py` (default `0.748748`).

```bash
stats_summary/
├── gate_result.md
└── plots/
    ├── stats_<interp_mode>_<CXX|BONAFIDE>.png  # one per CSV
    └── cross_generation_comparison.png         # only with 2+ morph CSVs
```

### Sanity check: bona fide self-demorphing

This check verifies that demorphing preserves identity when the input is not a morph. For each FEI subject, the target is the `-11` image, and the `-12` and `-13` images of the same subject are "removed" from it. The orchestrator runs it with `--sanity_check`; to run it by hand:

1. Demorph (`arc2face` environment):

```bash
python src/demorph/bonafide_demorphing.py --original <fei_imgs_dir> --output sanity_check --interp_mode <encoded-slerp|arcface-slerp>
```

Writes `src/outputs/sanity_check/<interp_mode>/INV_<subj>-11_REMOVED_<subj>-<12|13>.png`. Default `--original` is `<repo>/datasets/FEIFaceDB`. Caches go to `src/outputs/sanity_check/embeddings_cache/` (`--cache_dir`, `--no_cache`).

2. Distance (`deepface` environment):

```bash
python src/distance/self_distance.py --original <fei_imgs_dir> --extracted sanity_check/<interp_mode>
```

Writes `src/outputs/sanity_check/distance_stats/stats_<interp_mode>_BONAFIDE.csv` with the pairs `T_vs_R` (target vs removed), `D_vs_T` (demorphed vs target) and `D_vs_R` (demorphed vs removed), plus sheets in `comparisons/BONAFIDE/<interp_mode>/`.

3. Report (`deepface` environment):

```bash
python src/gate_check.py --csv sanity_check
```

### Caches

Every run folder has one `embeddings_cache/`, shared by demorphing and analysis. Each method writes to its own subfolder, so a method never reads another method's files:

| Subfolder | Used by | Content |
|---|---|---|
| `antelopev2-det640-pad128-v1/` | demorph, bonafide | Arc2Face identity embeddings of the morphs (padded) |
| `antelopev2-det640-v1/` | demorph, bonafide | Arc2Face identity embeddings of the removed images |
| `emoca-EMOCA_v2_lr_mse_20-v1/` | demorph, bonafide | EMOCA pose condition of each morph (PNG) |
| `buffalo_l-scrfd-det320-v1/` | distance, self_distance | analysis embeddings of morphs and originals |

The analysis and the demorphing use different models (`buffalo_l` and `antelopev2`), so their embeddings are never mixed. A cached file is tied to the image path, size and modification time: if an image changes, it is computed again. Demorphed images are not cached on disk.

When the analysis method changes, the cache follows it:
- changing `MODEL`, `DETECTOR` or `DET_SIZE` in `src/common/embeddings.py` gives a new subfolder automatically;
- any other change in how embeddings are computed (face selection, preprocessing, ...) needs `METHOD_VERSION` to be increased by one;
- the same holds for demorphing with `CACHE_VERSION` in `src/demorph/demorph.py` (e.g. new Arc2Face or EMOCA weights).

Old subfolders are never read again and can be deleted. So can the `*.npy` files that older versions wrote directly in `embeddings_cache/`.

### Comparison tool

`compare_server.py` builds a `viewer.html` that shows the comparison sheets of different runs, algorithms or interpolation modes side by side. It works for both morph and sanity check sheets.

![Comparison Views](assets/compare_server_demo.png) Tool example view.

#### Usage

Each argument is a set of sheets, shown in the order given. It can be a run folder, `<run>/comparisons`, `<run>/comparisons/<CXX>` or `<run>/comparisons/<CXX>/<interp_mode>`.

```bash
# same run, different algorithms
python src/common/compare_server.py src/outputs/runA/comparisons/C05 src/outputs/runA/comparisons/C24

# different runs, same algorithm
python src/common/compare_server.py src/outputs/runA/comparisons/C05 src/outputs/runB/comparisons/C05
```

- Sheets are paired by name, ignoring the numeric prefix and the algorithm code. If the rest of the name differs between sets, `--loose` pairs them by criminal, accomplice and pose only.
- `--algorithm XX` (or `bonafide`) and `--interp MODE` filter the sets.
- `--out` sets the HTML file (default `viewer.html` in the current folder). It must be in a folder that contains every image, otherwise `http.server` cannot serve them.

In the viewer, navigate with `←` / `→` and search with `/`. Distances and verified flags are read from each run's `distance_stats/`. Values that differ between sets get a yellow border, and the *Solo discordanti* checkbox shows only those morphs.

#### Remote machine

On the remote machine, from the repository root:

```bash
python src/common/compare_server.py src/outputs/runA/comparisons/C05 src/outputs/runB/comparisons/C05
python -m http.server 8000 --bind 127.0.0.1
```

On your PC:

```bash
ssh -L 8000:localhost:8000 user@machine
```

Then open `http://localhost:8000/viewer.html`.

## Tests

In the `deepface` environment, from the repository root:

```bash
python -m pytest
```

The suite needs no GPU: torch, diffusers, Arc2Face and EMOCA are replaced by stubs when they are not installed. The `inverse_slerp` test runs only where torch is available (`arc2face` environment).
