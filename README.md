# BEng Thesis: Hand-Object Trajectory Parsing and Optimization

This repository contains first-party code and lightweight artifacts for a BEng thesis project on generated-video based dexterous hand-object trajectory parsing and PIOM trajectory optimization.

The repository is intentionally lightweight. It includes reproducible entrypoints, model/training code, generated-video batch summaries, and thesis figures. Large datasets, model weights, generated videos, third-party runtime payloads, and full experiment caches are external artifacts and are not committed to Git.

## What This Repository Covers

- DexYCB GT-based PIOM data construction, training, and evaluation for the main quantitative result line.
- Generated-video parsing to PIOM inference to no-GT proxy evaluation for the supplementary result line.
- Thesis figure scripts and compact final figure assets used to document the pipeline and results.

The generated-video line is supplementary validation. It is not treated as a supervised fine-tuning dataset and does not replace the DexYCB GT-based result contract.

## Repository Map

- `piom/`: PIOM model, geometry reconstruction, losses, training, evaluation, and inference tools.
- `perception/`: DexYCB and generated-video adapters, HaMeR/FoundationPose runners, exporters, and validators.
- `scripts/ops/generated_video/`: generated-video smoke, batch, and summary entrypoints.
- `scripts/figures/`: figure and qualitative visualization scripts.
- `thesis_figures/final/`: compact thesis figure packet.
- `paper_repro_artifacts/generated_video_full_batch/`: small generated-video full-batch CSV/JSON/Markdown summaries.

See `PAPER_REPRO_INDEX.md`, `REPO_ENTRYPOINTS_INDEX.md`, and `scripts/ENTRYPOINTS.md` for the reproducibility map.

## External Artifacts

Full reproduction requires placing external artifacts under the documented local layout or passing explicit path arguments:

- DexYCB raw data and derived PIOM data under `_DATA/paper_repro/dexycb/`.
- PIOM checkpoints such as `finetune_last.pt`.
- Generated-video clips under `gen_dataset/gen_datas/`.
- Generated-video runtime outputs under `runs/generated_video_batch/`.
- MANO assets, HaMeR checkpoints, FoundationPose weights, Docker/runtime assets, and third-party project checkouts.

These files are intentionally excluded from Git to keep the public repository small and inspectable.

## Main Entrypoints

DexYCB PIOM data and training:

```text
piom/data/build_dexycb_gt_sequences.py
piom/data/build_dexycb_parsed_sequences.py
piom/data/build_dexycb_perturbed_sequences.py
piom/data/build_dexycb_training_manifests.py
piom/training/train_piom_two_stage.py
piom/eval/evaluate_piom.py
```

Generated-video supplementary line:

```text
perception/datasets/generated_video/generated_video_pipeline.py
scripts/ops/generated_video/run_generated_video_smoke_test.py
scripts/ops/generated_video/run_generated_video_batch.py
scripts/ops/generated_video/summarize_generated_video_batch.py
piom/tools/run_single_sequence_inference.py
piom/tools/run_batch_sequence_inference.py
```

Lightweight generated-video result summaries:

```text
paper_repro_artifacts/generated_video_full_batch/
```

## Result Boundary

- `r16` and `r16b`: stable old mixed-semantics result line.
- `r18`: clean-train negative validation in the old line.
- `r19`: MANO-aligned result line.

Do not compare the r19 absolute baseline directly against the old mixed-semantics baseline. Use line-internal comparisons only.

## Quick Start

Install the lightweight Python requirements:

```bash
pip install -r requirements.txt
```

Install [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) separately
for your PyTorch build. Run the following from the repository root in the same
Python environment. Setting `PYTHONPATH` lets scripts and their subprocesses
import the local `piom` package.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python piom/data/build_dexycb_gt_sequences.py --help
python piom/data/build_dexycb_training_manifests.py --help
python piom/training/train_piom_two_stage.py --help
python piom/eval/evaluate_piom.py --help
python piom/tools/run_single_sequence_inference.py infer --help
python piom/tools/run_batch_sequence_inference.py --help
```

These commands check the command-line interfaces without loading datasets or
checkpoints. The legacy helpers in `scripts/visualize/` depend on modules
from the earlier HOIRN project (`configs`, `hoir_net`, and `data_preprocess`)
that are outside this release. The PIOM entrypoints above do not import them.

Then inspect the reproduction map:

```text
PAPER_REPRO_INDEX.md
REPO_ENTRYPOINTS_INDEX.md
scripts/ENTRYPOINTS.md
```

Full execution requires external artifacts and GPU/runtime dependencies from the original perception projects.
