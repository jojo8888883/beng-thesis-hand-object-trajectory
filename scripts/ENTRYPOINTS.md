# Scripts Entrypoints

Last updated: 2026-05-13

This file groups the public scripts that are useful for reproducing, visualizing, or inspecting the thesis work.

## Generated-Video Supplementary Line

- `scripts/ops/generated_video/run_generated_video_smoke_test.py`: one-clip cold-start smoke test.
- `scripts/ops/generated_video/run_generated_video_batch.py`: batch generated-video parsing and PIOM inference.
- `scripts/ops/generated_video/summarize_generated_video_batch.py`: no-GT proxy and full-batch summary export.
- `scripts/figures/render_generated_video_rgb_parsed_optimized.py`: render a generated-video case as RGB / parsed / optimized.
- `scripts/figures/make_genvideo_2case_composite.py`: make the compact two-case generated-video figure.
- `scripts/figures/make_genvideo_proxy_overview.py`: make the generated-video proxy overview candidate.

## Thesis Figure Scripts

- `scripts/figures/make_fig3_1_pipeline_overview.py`: system pipeline overview.
- `scripts/figures/make_fig3_2_genvideo_pipeline.py`: generated-video construction pipeline candidate.
- `scripts/figures/make_fig4_1_piom_structure.py`: PIOM model structure.
- `scripts/figures/make_fig4_2_piom_training_stages.py`: two-stage training flow.
- `scripts/figures/make_fig4_3_keyframe_comparison.py`: DexYCB keyframe comparison.
- `scripts/figures/make_piom_run_comparison_figure.py`: PIOM run comparison figure.

## Visualization Scripts

- `scripts/visualize/hoipt_visualization.py`
- `scripts/visualize/perturb_visualization.py`
- `scripts/visualize/prediction_visualizer.py`
- `scripts/visualize/single_sample_visualizer.py`
- `scripts/visualize/test_hoipt_pipeline.py`
- `scripts/visualize/visualize_point_clouds_open3d.py`
