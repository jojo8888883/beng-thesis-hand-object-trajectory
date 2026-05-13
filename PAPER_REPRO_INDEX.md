# Paper Reproduction Index

This file maps the thesis experiments to the public lightweight repository.

## Result Boundary

- DexYCB GT-based experiments are the main quantitative line.
- Generated-video experiments are supplementary no-GT validation and visualization.
- No generated-video supervised fine-tuning is claimed.
- `r19` is a MANO-aligned result line and should only be compared against its own line baseline.

## Result Documents

- `PIOM_RESULTS_INDEX.md`: frozen result-line roles, run names, and table sources.
- `PIOM_STAGE_CLOSEOUT_20260416.md`: stage closeout and result boundary.
- `PIOM_FIG4_R18_R19_AUDIT_20260416.md`: r18/r19 audit and comparison rules.

## DexYCB GT-Based PIOM Line

Core modules:

```text
piom/data/build_dexycb_gt_sequences.py
piom/data/build_dexycb_parsed_sequences.py
piom/data/build_dexycb_perturbed_sequences.py
piom/data/build_dexycb_training_manifests.py
piom/training/train_piom_two_stage.py
piom/eval/evaluate_piom.py
```

External artifacts required:

```text
_DATA/paper_repro/dexycb/
_DATA/paper_repro/dexycb/derived/piom_training_runs/
MANO and DexYCB/YCB assets
```

## Generated-Video Supplementary Line

Core modules:

```text
perception/datasets/generated_video/generated_video_pipeline.py
scripts/ops/generated_video/run_generated_video_smoke_test.py
scripts/ops/generated_video/run_generated_video_batch.py
scripts/ops/generated_video/summarize_generated_video_batch.py
piom/tools/run_single_sequence_inference.py
piom/tools/run_batch_sequence_inference.py
```

Included lightweight summaries:

```text
paper_repro_artifacts/generated_video_full_batch/
```

External generated-video artifacts:

```text
gen_dataset/gen_datas/
runs/generated_video_batch/
```

## Thesis Figures

Final figure packet:

```text
thesis_figures/final/
```

Figure-generation scripts:

```text
scripts/figures/
```

## Third-Party Dependencies

HaMeR, FoundationPose, DepthAnything, SAM6D, MANO, DexYCB, and YCB assets are external dependencies. Their code, weights, Docker assets, and raw data should be obtained from the original projects or the project artifact package.
