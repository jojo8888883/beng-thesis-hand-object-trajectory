# Scripts

[Code map](../REPO_ENTRYPOINTS_INDEX.md) · [Reproduction commands](../PAPER_REPRO_INDEX.md)

## Inspect a checkout

- [`report.py`](report.py) builds the bilingual, offline HTML viewer. The `--check` option only verifies the supplied artifacts.
- [`inspect_forward.py`](inspect_forward.py) traces two synthetic clips through the real model on CPU. Run it from the root with `python -m scripts.inspect_forward` after installing PyTorch3D and the numerical stack.

## Process generated clips

| Tool | Inputs and purpose |
| :--- | :--- |
| [Single-clip smoke test](ops/generated_video/run_generated_video_smoke_test.py) | A prepared clip and external perception stack. Inspect the machine-specific options before use. |
| [Batch runner](ops/generated_video/run_generated_video_batch.py) | `init` fixes the requested clips; `run_stage` executes one named stage; `summary` displays processing status. |
| [Batch summarizer](ops/generated_video/summarize_generated_video_batch.py) | Reads the run's manifest, status, per-clip proxy files and optional runtime logs. Writes compact tables. |

[Batch usage](../PAPER_REPRO_INDEX.md#process-generated-video) · [Exported measurements](../paper_repro_artifacts/generated_video_full_batch/)

## Figure tools

These scripts are renderers, **not** the source of every hand-drawn diagram.
Some use fixed output locations, local fonts, original run directories or
earlier figure layouts. Check paths before running. The [selected figures](../thesis_figures/final/topick/)
are available without rendering.

| Subject | Scripts |
| :--- | :--- |
| Method diagrams | [System](figures/make_fig3_1_pipeline_overview.py), [clip preparation](figures/make_fig3_2_genvideo_pipeline.py), [PIOM](figures/make_fig4_1_piom_structure.py), [training](figures/make_fig4_2_piom_training_stages.py) |
| Labeled experiments | [Keyframes](figures/make_fig4_3_keyframe_comparison.py), [run comparison](figures/make_piom_run_comparison_figure.py) |
| Generated clips | [Geometry only](figures/render_generated_video_before_after.py), [RGB and poses](figures/render_generated_video_rgb_parsed_optimized.py), [two-case layout](figures/make_genvideo_2case_composite.py), [diagnostic overview](figures/make_genvideo_proxy_overview.py) |
