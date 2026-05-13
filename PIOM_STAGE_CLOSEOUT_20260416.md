# PIOM Stage Closeout 2026-04-16

## Purpose

This note freezes the PIOM line at a thesis-usable boundary.

It defines:

- the primary figure to use,
- the supporting comparison figure,
- deprecated figures that should no longer be cited,
- and the current run-level comparison table to reference in writing.

## Primary Thesis Assets

### Main qualitative figure

- image:
  - `thesis_figures/final/fig4_3_keyframe_comparison_final.png`
- note:
  - `thesis_figures/final/fig4_3_keyframe_comparison_final.md`
- source artifact:
  - `thesis_figures/deprecated/fig4_3_keyframe_comparison_joints_r19_contact.png`

Interpretation boundary:

- this figure is acceptable as weak qualitative support
- it shows:
  - joint-level local refinement in hand-object interaction frames
- it does not justify:
  - a strong claim of large visible convergence to reference trajectories

### Run-level support figure

- image:
  - `thesis_figures/final/fig4_piom_run_comparison.png`
- note:
  - `thesis_figures/final/fig4_piom_run_comparison.md`

Interpretation boundary:

- this is a within-line delta figure
- `r19` must only be compared to its own baseline
- it is suitable as:
  - an appendix figure
  - or a compact audit closeout figure

## Deprecated Figures

These should not be used as the primary Figure 4-3:

- `thesis_figures/deprecated/fig4_3_keyframe_comparison.png`
- `thesis_figures/deprecated/fig4_3_keyframe_comparison_v2a.png`
- `thesis_figures/deprecated/fig4_3_keyframe_comparison_v2b.png`
- `thesis_figures/deprecated/fig4_3_keyframe_comparison_v2c.png`
- `thesis_figures/deprecated/fig4_3_keyframe_comparison_joints.png`
- `thesis_figures/deprecated/fig4_3_keyframe_comparison_joints_r19.png`

Reason:

- the old point-cloud family mixes surface-level evidence with joints-based headline metrics
- the early joints figures either lacked clear contact frames or did not provide useful visual contrast

## Run Comparison Table

### Mixed-semantics line

| run | baseline MPJPE | finetune MPJPE | delta MPJPE | baseline ADD-S | finetune ADD-S | delta ADD-S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `r16` | `170.014` | `168.382` | `-1.633` | `63.811` | `62.642` | `-1.168` |
| `r16b` | `170.014` | `168.528` | `-1.486` | `63.811` | `62.818` | `-0.993` |
| `r18` | `170.014` | `174.072` | `+4.057` | `63.811` | `62.727` | `-1.084` |

Supporting hand/object temporal metrics:

- `r16`
  - `FD hand: 4055.796 -> 4033.966`
  - `FD object: 177.041 -> 175.272`
- `r16b`
  - `FD hand: 4055.796 -> 4034.085`
  - `FD object: 177.041 -> 175.582`
- `r18`
  - `FD hand: 4055.796 -> 4074.489`
  - `FD object: 177.041 -> 175.469`

### MANO-aligned line

| run | baseline MPJPE | finetune MPJPE | delta MPJPE | baseline ADD-S | finetune ADD-S | delta ADD-S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `r19` | `151.623` | `151.291` | `-0.332` | `63.811` | `62.680` | `-1.131` |

Supporting hand/object temporal metrics:

- `r19`
  - `FD hand: 4036.078 -> 4045.048`
  - `FD object: 177.041 -> 175.365`

## Writing-Safe Interpretation

What can be claimed:

- PIOM provides limited but measurable refinement
- object-side improvement is more stable than strong hand-contact correction
- `r16 / r16b` are the stable best results on the mixed-semantics line
- `r19` shows that semantic unification alone does not create a dramatic PIOM gain

What should not be claimed:

- strong visible convergence to the reference trajectory
- large qualitative correction of hand-surface/contact behavior
- direct absolute baseline comparison between `r19` and `r16 / r16b / r18`

## Recommended Thesis Use

- Main table:
  - cite the run comparison table above
- Main figure:
  - use `fig4_3_keyframe_comparison_final.png`
- Optional appendix or audit figure:
  - use `fig4_piom_run_comparison.png`

## Canonical Companion Docs

- `CURRENT_SNAPSHOT.md`
- `PIOM_PAPER_GAP_AUDIT.md`
- `PIOM_CONSISTENCY_ROOT_CAUSE_AUDIT_20260415.md`
- `PIOM_FIG4_R18_R19_AUDIT_20260416.md`
