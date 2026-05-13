# PIOM Results Index

Last updated: 2026-04-17

This file locks the role, boundary, and headline numbers of the current `PIOM` result lines.

## Result Lines

### Old mixed-semantics line

| Run | Role | Baseline semantics | MPJPE | ADD-S | FD hand | FD object |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| baseline | old-line baseline | mixed-semantics | 170.01 | 63.81 | 4055.80 | 177.04 |
| r16 | old-line stable best | mixed-semantics | 168.38 | 62.64 | 4033.97 | 175.27 |
| r16b | old-line stable best replicate | mixed-semantics | 168.53 | 62.82 | 4034.08 | 175.58 |
| r18 | old-line negative validation | mixed-semantics | 174.07 | 62.73 | 4074.49 | 175.47 |

Interpretation:
- `r16 / r16b` are the stable best runs on the old line.
- `r18` is not a better main result; it is the validation showing that `clean-train` filtering alone does not recover the hand-side result.

### MANO-aligned line

| Run | Role | Baseline semantics | MPJPE | ADD-S | FD hand | FD object |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| baseline | `r19` line baseline | MANO-aligned | 151.62 | 63.81 | 4036.08 | 177.04 |
| r19 | MANO-aligned validation run | MANO-aligned | 151.29 | 62.68 | 4045.05 | 175.37 |

Interpretation:
- `r19` reuses the `r16` training contract.
- The change is the hand target semantic convention, not the training contract.

## Comparison Boundary

- `r16 / r16b / r18` and `r19` are not on the same hand target semantic line.
- Do not compare `r19` baseline against the old mixed-semantics baseline as an absolute-value result.
- Safe comparisons:
  - `baseline -> r16`
  - `baseline -> r16b`
  - `baseline -> r18`
  - `r19-line baseline -> r19`
- Unsafe comparison:
  - `r19` absolute baseline vs `r16 / r16b / r18` absolute baseline

## Current Thesis Use

- Old mixed-semantics line:
  - use in the main result and old-line validation sections
- `r19` MANO-aligned line:
  - use in the dedicated `r19` subsection
  - use the `r19` qualitative figure only as a weak joints-level refinement figure

## Source Run Directories

- `r16`
  - `_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_modalityfix_s0_pt5s_ft320_lr1e5_temporalplusscale_20260411_r16`
- `r16b`
  - `_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_modalityfix_s0_pt5s_ft320_lr1e5_temporalplusscale_20260412_r16b`
- `r18`
  - `_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_modalityfix_s0cleantrain_pt5s_ft320_lr1e5_temporalplusscale_20260415_r18`
- `r19`
  - `_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_manoaligned_s0_pt5s_ft320_lr1e5_temporalplusscale_20260416_r19`
