# Hand–Object Trajectories from Video

**B.Eng. thesis · Robotics** &nbsp; / &nbsp; [中文](README.zh-CN.md) · [Reproduce](PAPER_REPRO_INDEX.md) · [Model](piom/README.md) · [Results](PIOM_RESULTS_INDEX.md) · [Code map](REPO_ENTRYPOINTS_INDEX.md)

A hand closes around a box in a video. Do the reconstructed fingers actually approach the box in 3D? This project puts both estimates in one camera frame, learns corrections across time and checks what changed. The output is a **3D hand and object trajectory**, not a robot command.

[![Frame 27 of a generated pudding-box clip, next to the parsed and PIOM-refined 3D views](docs/preview.png)](thesis_figures/final/topick/fig4_6__genvideo_rgb_parsed_optimized_2case__candidate.png)

*Pudding box, frame 27.* Orange shows hand joints, blue the object surface. The 3D panels share a view; they are not overlays on the video. Click for both examples and all eight frames.

## Explore the results without a GPU

From the repository root, with Python 3.10+ and no third-party packages:

```bash
python3 scripts/report.py
```

Open **`runs/report.html`** locally. Step through the two clips, switch between the two DexYCB evaluations and search all **252** requests, including the seven failures. The [viewer](scripts/report.py) works offline. It checks the published tables and images; it does not run a model. Use `python3 scripts/report.py --check` to verify the files without writing HTML.

**Want to run the network itself?** With [PyTorch and PyTorch3D installed](PAPER_REPRO_INDEX.md#trace-the-model), `python -m scripts.inspect_forward` traces two synthetic clips through PIOM on CPU. No weights or raw footage are needed for this shape check.

## What the thesis tested

**Does refinement reduce error on labeled video?** On the [DexYCB test split](PIOM_RESULTS_INDEX.md), the answer depends on the metric. Each row below compares a run with its **own** parsed baseline. All distances are in millimeters; lower is better.

| Hand reference | Run | Mean joint error (MPJPE) | Object surface error (ADD-S) |
| :--- | :--- | ---: | ---: |
| Stored labels, mixed conventions | r16 | 170.01 → 168.38 | 63.81 → 62.64 |
| Same setup, repeat | r16b | 170.01 → 168.53 | 63.81 → 62.82 |
| Same test set, filtered training set | r18 | 170.01 → **174.07** | 63.81 → 62.73 |
| Reconstructed MANO references | r19 | 151.62 → 151.29 | 63.81 → 62.68 |

The changes are modest. Filtering the training set made full-test joint error **worse**. Rebuilding the reference changed the baseline itself, so the difference between 170.01 and 151.62 is **not** a model gain. The [evaluation notes](PIOM_RESULTS_INDEX.md) explain trajectory errors and the hand-shape convention.

**What happens on generated video without labels?** The r16b checkpoint produced outputs for **245 of 252** clips across six objects in **197.0 minutes**. The sampled hand–object gap fell in **207** clips and grew in **37**. One clip had no jointly valid frames. The median paired reduction in the published 245 rows was **7.7052 mm**. Hand jerk did not consistently decrease. A smaller gap does not establish correct contact, and completion is not grasp success.

[Per-clip measurements](paper_repro_artifacts/generated_video_full_batch/per_sequence_metrics.csv) · [By object](paper_repro_artifacts/generated_video_full_batch/per_object_summary.csv) · [Failures](paper_repro_artifacts/generated_video_full_batch/failed_clips.csv) · [Full summary](paper_repro_artifacts/generated_video_full_batch/overall_summary.json)

## How the pieces fit

| Step | Implementation | Output |
| :--- | :--- | :--- |
| Parse | [HaMeR and FoundationPose adapters](perception/README.md) | Hand and object poses, geometry and validity masks, matched by frame ID |
| Learn | [Two-stage supervision](piom/data/dexycb_training_dataset.py) on labeled DexYCB clips | Recover perturbed ground truth, then correct video estimates against the same reference |
| Refine | [PIOM](piom/models/piom_model.py): shared point encoder, hand–object attention and temporal modeling | Per-frame corrections to wrist, finger and rigid object poses |
| Evaluate | [Labeled sequences](piom/eval/evaluate_piom.py) or [generated clips](piom/tools/run_single_sequence_inference.py) | Ground-truth errors or, separately, geometric and motion diagnostics |

The [reproduction guide](PAPER_REPRO_INDEX.md) separates inspecting the included results, running a checkpoint and rebuilding the data. Datasets, model weights, MANO assets and third-party runtimes are **not** bundled. The generated clips were used for inference, not supervised fine-tuning. No hardware trials were performed.

## Method credit

This thesis implements the trajectory-processing part of [Gen2Real: Towards Demo-Free Dexterous Manipulation by Harnessing Generated Video](https://arxiv.org/abs/2509.14178) (Kai Ye et al., 2025). PIOM is their model design. The work here is the data integration, implementation, training and evaluation pipeline, including the [hand-label audit](PIOM_FIG4_R18_R19_AUDIT_20260416.md) and the generated-video batch study. It does not reproduce the downstream control system.

[System diagram](thesis_figures/final/topick/图3-1pipeline_01.png) · [Model diagram](thesis_figures/final/topick/图4-1piom.png) · [Training diagram](thesis_figures/final/topick/图4-2两阶段训练.png) · [DexYCB keyframes](thesis_figures/final/topick/fig4_3__keyframe_comparison__formal.png)
