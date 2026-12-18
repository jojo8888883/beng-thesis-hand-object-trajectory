# DexYCB results and metric definitions

[Project](README.md) · [中文](README.zh-CN.md) · [Model](piom/README.md) · [Reproduction](PAPER_REPRO_INDEX.md)

These are the thesis results recorded on 2026-04-17. `r16` through `r19` are
experiment IDs, not model classes, parameter counts or epoch numbers. The suffix
`b` identifies a repeat of the same setup. All four metric columns below are in
**millimeters**, lower is better. Compare within a table, not across tables.

## Result Lines

### Stored joint labels (mixed conventions)

The stored hand joints do not consistently agree with joints reconstructed
from the stored hand parameters. Both the train and test sets contain
disagreements. "Mixed" refers to this mismatch, not to mixing generated
and real video in the training set.

| Run | Role | Baseline semantics | MPJPE | ADD-S | FD hand | FD object |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| baseline | old-line baseline | mixed-semantics | 170.01 | 63.81 | 4055.80 | 177.04 |
| r16 | old-line stable best | mixed-semantics | 168.38 | 62.64 | 4033.97 | 175.27 |
| r16b | old-line stable best replicate | mixed-semantics | 168.53 | 62.82 | 4034.08 | 175.58 |
| r18 | old-line negative validation | mixed-semantics | 174.07 | 62.73 | 4074.49 | 175.47 |

**Does removing inconsistent training labels help?** In the
[r18 audit](PIOM_FIG4_R18_R19_AUDIT_20260416.md), joint error fell from 80.35 to
78.55 mm on the more consistent test subset but rose from 261.80 to 271.86 mm
on the other subset. The full-test mean rose by 4.06 mm. The two unfiltered
runs, r16 and r16b, had similar outcomes. Two runs do not establish significance.

### MANO-reconstructed references

The [aligned builder](piom/data/refresh_dexycb_training_state_manoaligned.py)
requests `mano_reconstructed` for both reference and parsed sequences. This
changes the evaluation target. The experiment keeps the r16 training setup.

| Run | Role | Baseline semantics | MPJPE | ADD-S | FD hand | FD object |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| baseline | `r19` line baseline | MANO-aligned | 151.62 | 63.81 | 4036.08 | 177.04 |
| r19 | MANO-aligned validation run | MANO-aligned | 151.29 | 62.68 | 4045.05 | 175.37 |

Within r19, MPJPE fell by 0.33 mm and ADD-S by 1.13 mm, but hand FD
**increased** by 8.97 mm. The [keyframes](thesis_figures/final/topick/fig4_3__keyframe_comparison__formal.png)
show local changes and are not evidence of large visual convergence.

## How to read the numbers

| Column | What the [evaluator](piom/eval/evaluate_piom.py) measures |
| :--- | :--- |
| MPJPE | Euclidean distance between corresponding hand joints in camera space, averaged over joints and valid frames. 170.01 mm is approximately 17 cm, **not** a percentage or an angle. |
| ADD-S | For every transformed object point, distance to the nearest reference point in the same frame, then averaged. Rotation and translation both affect the points; it is not center displacement. |
| FD hand | Discrete Fréchet distance between ordered paths of **all joint coordinates concatenated** per frame. The scale differs from a mean error per joint. |
| FD object | Discrete Fréchet distance between the paths of the object translations. This column does not measure rotation. |

`evaluate_sample` uses separate target hand/object validity masks. It converts
distances from meters to millimeters and emits zero for a modality with no
valid target frames. `aggregate_metrics` averages sequence scores equally.
The auxiliary JK diagnostic is an unnormalized third finite difference of
coordinates in mm, **not degrees** or a physical jerk in mm/s³. This definition
takes precedence over the historical JK label in the run-comparison figure.

**Evaluation caveat.** In `build_prediction_batch`, the no-checkpoint baseline
reconstructs hand joints with `input_mano_shape`; the checkpoint path uses
`target_mano_shape`. The reported deltas compare those complete paths and
do not isolate the contribution of residual prediction. In contrast, the
[generated-video input builder](piom/tools/run_single_sequence_inference.py)
uses the parsed hand shape and has no labeled target.

## Evidence

The two tables above are the published snapshot, not a rerun. The
[April experiment notes](PIOM_STAGE_CLOSEOUT_20260416.md) and
[consistency audit](PIOM_FIG4_R18_R19_AUDIT_20260416.md) give historical context.
Their references to non-bundled logs and intermediate files are not download links.
The following run directories and their checkpoints are external.

## Source Run Directories

- `r16`
  - `_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_modalityfix_s0_pt5s_ft320_lr1e5_temporalplusscale_20260411_r16`
- `r16b`
  - `_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_modalityfix_s0_pt5s_ft320_lr1e5_temporalplusscale_20260412_r16b`
- `r18`
  - `_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_modalityfix_s0cleantrain_pt5s_ft320_lr1e5_temporalplusscale_20260415_r18`
- `r19`
  - `_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_manoaligned_s0_pt5s_ft320_lr1e5_temporalplusscale_20260416_r19`
