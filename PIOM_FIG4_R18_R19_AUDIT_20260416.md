# PIOM Figure-4 / R18 / R19 Audit

## Purpose

This note records the shortest usable chain from:

- the Figure 4-3 anomaly,
- through the hand-semantic consistency audit,
- to the two validation runs:
  - `r18 clean-train`
  - `r19 manoaligned`

It exists so the same conclusions can be pulled back quickly during thesis writing and later PIOM audit work.

## 1. Why this audit started

The trigger was the first draft of Figure 4-3.

Observed by manual inspection:

- `Parsed` often looked closer to `Reference`
- `Optimized` sometimes looked more offset

This was not a user-side misread. The first point-cloud figure really was not a valid main evidence figure.

## 2. What was wrong with the original Figure 4-3

Confirmed mismatch:

- headline hand metric `MPJPE` is joints-based
- the original figure visualized hand/object surface point clouds

So the figure and the headline metric were not describing the same geometry.

Practical consequence:

- the old point-cloud Figure 4-3 should not be used as the main PIOM evidence figure

Deprecated figure family:

- `thesis_figures/deprecated/fig4_3_keyframe_comparison*.png`

Current stage-closeout figure choice:

- main qualitative figure:
  - `thesis_figures/final/fig4_3_keyframe_comparison_final.png`
  - backed by:
    - `thesis_figures/final/fig4_3_keyframe_comparison_final.md`
- run-level support figure:
  - `thesis_figures/final/fig4_piom_run_comparison.png`
  - backed by:
    - `thesis_figures/final/fig4_piom_run_comparison.md`

Current interpretation of the replacement:

- acceptable as weak qualitative evidence
- not strong enough to claim large visible convergence to reference

## 3. What the consistency audit established

The audit showed that train and test are both mixed in hand semantics.

Fast joint-consistency split:

- `s0_train`
  - `all = 6388`
  - `clean = 3193`
  - `bad = 3195`
- `s0_test`
  - `all = 1279`
  - `clean = 647`
  - `bad = 632`

Root-cause interpretation:

- source problem:
  - upstream raw labels
- preserved by:
  - GT / parsed package and sequence assembly
- downstream consequence:
  - PIOM learns on mixed supervision rather than a single unified hand semantic convention

Authoritative detailed audit:

- `PIOM_CONSISTENCY_ROOT_CAUSE_AUDIT_20260415.md`

## 4. Why `r18 clean-train` was run

Question:

- if the bad subset is removed from training, will PIOM recover on the clean convention?

Run:

- `r18 = clean-train r16`

Result:

- all-test
  - `MPJPE 170.01 -> 174.07`
- clean-test
  - `MPJPE 80.35 -> 78.55`
- bad-test
  - `MPJPE 261.80 -> 271.86`

Interpretation:

- filtering alone is not enough
- it partially re-aligns the model toward the clean subset
- but destroys performance on the bad subset
- because test remains mixed, overall performance becomes worse

## 5. Why `r19 manoaligned` was run

Question:

- if hand supervision targets are rebuilt into one MANO-consistent semantic convention, does PIOM improve more cleanly?

Method:

- rebuild GT / parsed / perturbed hand targets under a unified MANO semantic convention
- keep the `r16` training contract unchanged

Run:

- `engineering_exploratory_piom_v1_manoaligned_s0_pt5s_ft320_lr1e5_temporalplusscale_20260416_r19`

Result:

- baseline
  - `MPJPE = 151.623`
  - `ADD-S = 63.811`
  - `FD hand = 4036.078`
  - `FD object = 177.041`
- `r19`
  - `MPJPE = 151.291`
  - `ADD-S = 62.680`
  - `FD hand = 4045.048`
  - `FD object = 175.365`

Within-line deltas:

- `MPJPE -0.332 mm`
- `ADD-S -1.131 mm`
- `FD hand +8.971 mm`
- `FD object -1.675 mm`

Interpretation:

- unified hand semantics do not produce a dramatic PIOM win
- they do produce:
  - a small full-test MPJPE improvement
  - a clearer object-side improvement
- but they still do not produce:
  - strong hand temporal improvement
  - or a qualitatively dramatic visual effect

## 6. Comparison boundary that must be remembered

`r19` is not on the same target semantics as `r16 / r16b / r18`.

- `r16 / r16b / r18`
  - old mixed target semantics
- `r19`
  - `manifests_manoaligned_v1_20260415`

Therefore:

- do **not** directly compare absolute baseline `MPJPE` values across `r19` and `r16/r18`
- the safe comparison is:
  - baseline vs finetune **within the same semantic line**

## 7. Current thesis-safe conclusion

What the current PIOM evidence supports:

- the optimization module can provide limited but measurable refinement
- the gain is real but small
- object-side improvement is currently easier to show than strong hand-surface/contact correction

What it does not support:

- strong visual convergence of optimized trajectories to reference trajectories
- a claim that the current PIOM implementation produces large visible hand-contact correction

## 8. Recommended use in the thesis

- Use tables as the main evidence.
- Use `fig4_3_keyframe_comparison_final.png` only as weak qualitative support.
- Keep the wording tight:
  - “the optimization module provides limited but measurable improvement”
  - not:
    - “the optimized trajectory visibly matches the reference trajectory”
