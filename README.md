# Arc2(De)Morph

This is an [MI@Biolab](https://miatbiolab.csr.unibo.it/) research project aimed at extracting faces and analyzing the results. Faces are extracted from images of the [FEI Morph Dataset](https://miatbiolab.csr.unibo.it/fei-morph-dataset/), generated using the [Arc2Morph](https://github.com/MI-BioLab/arc2morph.git) project.

## Installation

Demorphing and analysis require different environments, following steps should be done inside the cloned folder  
```bash
git clone https://github.com/MonkeSam/Arc2-De-Morph.git
```

### Demorphing

You must clone the [Arc2Morph](https://github.com/MI-BioLab/arc2morph.git) repository with the following command:

```bash
git clone https://github.com/MI-BioLab/arc2morph.git
```

and follow the instructions provided in the README.md file to set up [Arc2Face](https://github.com/foivospar/Arc2Face.git).

### Analysis

Face analysis requires [DeepFace](https://github.com/serengil/deepface) and a new environment to avoid dependency conflicts with ArcFace.

```bash
conda create -n deepface
conda activate deepface
pip install insightface onnxruntime-gpu 
pip install pandas # we use pandas to analyze DeepFace results
pip install matplotlib
pip install tabulate
```

## Usage

The project consists of 3 scripts:

- `demorph.py` extracts faces from a given set of image files.
- `distance.py` gets statistics from the `demorph.py` output.
- `gate_check.py` get a final report of statistics obtained with `distance.py`.

> To generate morphed images, instructions for using `morphed_multiple.py` are specified in the [Arc2Morph](https://github.com/MI-BioLab/arc2morph.git) repository.

For a better understanding of the script arguments it's possible to use `--help` or `-h` flag to see parameters descriptions.

### Orchestrator

The demorphing and analysis pipeline is executed by `orchestrator.py`, which runs every stage of the project.

```bash
python orchestrator.py --morphs <morphed_imgs_dir> --original <original_imgs_dir> --algorithm <algorithm_code> --output <full_demorphed_outputs>
```
Note:
- The `--algorithm` flag requires the code of the algorithm used to morph faces, e.g., *C05, C24, ...* ([Arc2Morph](https://github.com/MI-BioLab/arc2morph.git)).
- By default, the `--pose` flag is set to `-1`, so each face is extracted using every available pose (11, 12, 13).
- The orchestrator runs each script in its own environment.


#### Output
By default, output is organized as the following example
```bash
outputs/
└── Extracion_example
    ├── comparisons
    ├── distance_stats
    ├── embeddings_cache
    ├── invslerp
    └── stats_summary
```        
- `comparisons` contains comparison images for each extraction
- `distance_stats` directory is the csv verification files location
- `embedding_cache` is the direcory where all face embeddings are stored
- `invslerp` contains generated images
- `stats_summary` contains analysis results



### Run the scripts individually

Scripts can also be executed individually instead of using `orchestrator.py`.

#### Demorph

> Execution must take place in the Arc2Face environment.

Run it in the Arc2Face environment as follows:

```bash
python demorph.py --morphs <morphed_imgs_path> --original <original_imgs_path> --algorithm <algorithm_code> --output <output_dir_path> --pose <face_pose_used_to_extract>
```

Flags
- The same flags as in the Arc2Morph project are provided.
- For demorphing, it is possible to specify the face pose to extract; by default, this is set to `1`.
- Interpolation is set to `encoded-slerp` by default.

#### Distance

> Execution must take place in the DeepFace environment.
> Run the analysis and save the statistics to `.csv` files in the specified output path.

```bash
python distance.py --morphs <morphed_imgs_path> --original <original_imgs_path> --algorithm <algorithm_code> --extracted <extracted_imgs_path> --output <output_path>
```
It is possible to specify the verification threshold using `--threshold`; the default value is `0.748748`.

##### Output
By default, statistics `.csv` are generated in `./distance_stats/` directory.

Due to repeated feature extraction on same images, inside the generation directory (by default `Arc2DeMorph`) named `embedding_cache` are saved images embedding to make faster identity verification.


#### Gate check

> Execution must take place in the DeepFace environment.

Generate `.md` file which stores analysis results with tables and plots

```bash
python gate_check.py --csv <distance_stats_path> --output <output_directory>
```

##### Output
Generated files are stored in `stast_summary` directory.
```bash
stats_summary
├── gate_result.md
└── plots
    ├── cross_generation_comparison.png
    ├── stats_arcface-slerp_C05.png
    ├── stats_arcface-slerp_C22.png
    ├── stats_arcface-slerp_C24.png
    ├── stats_encoded-slerp_C05.png
    ├── stats_encoded-slerp_C22.png
    └── stats_encoded-slerp_C24.png
```

### Comparison tool
Provides side-by-side views of the sheets written by `distance.py` in `<root>/comparisons/C<XX>/<interp_mode>/`, stacking the same morph across generations or algorithms.

![Comparison Views](assets/compare_server_demo.png) Tool example view.

#### Usage
Each argument is a set of sheets to compare, shown in the order given:

```bash
# same generation, different algorithms
python common/compare_server.py generationA/comparisons/C01 generationA/comparisons/C02

# different generations, same algorithm
python common/compare_server.py generationA/comparisons/C01 generationB/comparisons/C01
```

Sheets are paired by name, ignoring the numeric prefix and the algorithm code. If the rest of the name differs between sets, use `--loose` to pair by criminal, accomplice and pose only. `--algorithm XX` and `--interp MODE` filter the sets.

Navigate with `←` / `→`, search with `/`. Distances and verified flags are read from `distance_stats/`, and values that differ between sets get a yellow border (the *Solo discordanti* checkbox shows only those morphs).

#### Remote machine
On the remote machine, in the folder that contains the roots:

```bash
python viewer.py generationA/comparisons/C01 generationB/comparisons/C01
python -m http.server 8000 --bind 127.0.0.1
```

On your PC:

```bash
ssh -L 8000:localhost:8000 user@machine
```

Then open `http://localhost:8000/viewer.html`.
