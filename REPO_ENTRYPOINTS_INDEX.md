# Repository Entrypoints Index

Last updated: 2026-05-13

This file lists the public first-party entrypoints for reproducing or inspecting the thesis work.

## DexYCB Data and Perception

- `perception/datasets/dexycb/fetch_dexycb_assets.py`: fetch official DexYCB assets into the expected external layout.
- `perception/datasets/dexycb/inspect_dexycb_assets.py`: inspect DexYCB asset completeness.
- `perception/datasets/dexycb/export_dexycb_sequence_to_package.py`: export a DexYCB sequence into a PIOM-ready package.
- `perception/runners/hamer_bbox_side_runner.py`: run HaMeR from prepared RGB, bbox, and side metadata.
- `perception/runners/foundationpose_scene_batch_runner.py`: run prepared FoundationPose scenes in batch.
- `perception/runners/run_foundationpose_docker.py`: wrapper for FoundationPose Docker execution.

## Generated-Video Supplementary Pipeline

- `perception/datasets/generated_video/generated_video_pipeline.py`: generated-video scene/package adapters.
- `scripts/ops/generated_video/run_generated_video_smoke_test.py`: one-clip generated-video smoke test.
- `scripts/ops/generated_video/run_generated_video_batch.py`: generated-video batch execution.
- `scripts/ops/generated_video/summarize_generated_video_batch.py`: full-batch no-GT proxy summarization.

## PIOM Data, Training, and Evaluation

- `piom/data/build_dexycb_gt_sequences.py`: build GT sequence files.
- `piom/data/build_dexycb_parsed_sequences.py`: build parsed-side sequence files.
- `piom/data/build_dexycb_perturbed_sequences.py`: build perturbation-recovery pretraining sequences.
- `piom/data/build_dexycb_training_manifests.py`: build PIOM training manifests.
- `piom/training/train_piom_two_stage.py`: two-stage PIOM training driver.
- `piom/eval/evaluate_piom.py`: PIOM baseline/checkpoint evaluation.
- `piom/tools/run_single_sequence_inference.py`: single parsed-sequence PIOM inference.
- `piom/tools/run_batch_sequence_inference.py`: batch parsed-sequence PIOM inference.

## Figure and Result Scripts

- `scripts/figures/make_fig3_1_pipeline_overview.py`: thesis pipeline overview figure.
- `scripts/figures/make_fig4_1_piom_structure.py`: PIOM model structure figure.
- `scripts/figures/make_fig4_2_piom_training_stages.py`: two-stage training figure.
- `scripts/figures/make_fig4_3_keyframe_comparison.py`: DexYCB keyframe comparison figure.
- `scripts/figures/make_genvideo_2case_composite.py`: generated-video two-case figure.
- `scripts/figures/make_genvideo_proxy_overview.py`: generated-video proxy overview candidate.
- `scripts/figures/render_generated_video_rgb_parsed_optimized.py`: generated RGB / parsed / optimized case rendering.

## Lightweight Artifacts

- `thesis_figures/final/`: compact thesis figure packet.
- `paper_repro_artifacts/generated_video_full_batch/`: generated-video full-batch summary files.
