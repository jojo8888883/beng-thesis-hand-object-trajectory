# Code map

[Project](README.md) · [中文](README.zh-CN.md) · [Commands and prerequisites](PAPER_REPRO_INDEX.md) · [Published measurements](PIOM_RESULTS_INDEX.md)

## Follow a clip

| Question | Read this code |
| :--- | :--- |
| Where do the displayed records come from? | [Offline report](scripts/report.py) and [viewer](docs/explorer/viewer.js) |
| What does a camera view contain? | [Package schema](perception/README.md), [package validator](perception/validation/validate_piom_package.py) and [sequence checks](perception/validation/validate_sequence_io.py) |
| How is the reference trajectory obtained? | [DexYCB export](perception/datasets/dexycb/export_dexycb_sequence_to_package.py) and [camera-view walkthrough](perception/datasets/dexycb/README.md) |
| What initializes the estimators? | DexYCB [hand boxes](perception/datasets/dexycb/prepare_hamer_hand_scene.py) and [object mask](perception/datasets/dexycb/prepare_foundationpose_scene.py), or the [generated-video adapter](perception/datasets/generated_video/generated_video_pipeline.py) |
| How are external models called? | [HaMeR](perception/runners/hamer_bbox_side_runner.py), [FoundationPose](perception/runners/run_foundationpose_docker.py) and [its batch wrapper](perception/runners/foundationpose_scene_batch_runner.py) |
| How does the parsed view become a training input? | [Depth refinement](perception/datasets/dexycb/refine_hamer_hand_sequence_with_depth.py), [assembly](perception/datasets/dexycb/export_dexycb_parsed_sequence_to_package.py), [parsed sequence](piom/data/build_dexycb_parsed_sequences.py) |

## Follow a training example

| Question | Read this code |
| :--- | :--- |
| Is the hand reference read or rebuilt? | [Reference exporter](piom/data/build_dexycb_gt_sequences.py), [hand reconstruction](piom/data/hand_semantics_utils.py), [aligned builder](piom/data/refresh_dexycb_training_state_manoaligned.py) |
| Which samples can pair? | [Reference split](piom/data/build_dexycb_split_index.py), [parsed split](piom/data/build_dexycb_parsed_split_index.py), [perturbations](piom/data/build_dexycb_perturbed_sequences.py) and [manifest builder](piom/data/build_dexycb_training_manifests.py) |
| What are the exact inputs and outputs? | [Dataset and padding](piom/data/dexycb_training_dataset.py), [tensor guide](piom/README.md), [CPU trace](scripts/inspect_forward.py) |
| Where does the network predict corrections? | [`PIOMModel.forward`](piom/models/piom_model.py), [geometry reconstruction](piom/geometry/reconstruction.py), [losses](piom/losses/piom_losses.py) |
| What controls training? | [Optimizer, augmentation and distributed loader](piom/training/train_piom.py), [two-stage driver](piom/training/train_piom_two_stage.py) |
| Which metrics use labels? | [DexYCB evaluation](piom/eval/evaluate_piom.py) uses reference data. [Single-clip inference](piom/tools/run_single_sequence_inference.py) and [batch inference](piom/tools/run_batch_sequence_inference.py) use parsed sequences. |

## Follow a result

- [Generated-video scripts and figure tools](scripts/ENTRYPOINTS.md) link the nine processing stages and the summarizer to the inputs they expect.
- [Full batch](paper_repro_artifacts/generated_video_full_batch/) contains the small, published exports, not the videos or predictions.
- [Selected thesis images](thesis_figures/final/topick/) include the method diagrams and example keyframes.
- [Label audit](PIOM_FIG4_R18_R19_AUDIT_20260416.md) explains the two reference conventions; [March pilot notes](docs/history/piom-pilots.md) predate the final runs.
