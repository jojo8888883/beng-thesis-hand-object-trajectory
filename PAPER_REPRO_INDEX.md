# Reproduction guide

[Project](README.md) · [中文](README.zh-CN.md) · [Code map](REPO_ENTRYPOINTS_INDEX.md) · [Results and units](PIOM_RESULTS_INDEX.md)

Use the repository root as the working directory. The commands below use a
POSIX shell. **Start at the level that matches the files you have.**

| Goal | Required locally | What you can verify |
| :--- | :--- | :--- |
| [Inspect results](#inspect-results) | Python 3.10+ | Published counts, distances, figures and individual records |
| [Trace the model](#trace-the-model) | Numerical stack and PyTorch3D | Real network code, synthetic inputs, no learned weights |
| [Refine one sequence](#refine-one-sequence) | Parsed sequence, mesh, MANO runtime, checkpoint | Predicted trajectory and before/after diagnostics |
| [Rebuild DexYCB](#rebuild-dexycb) | Labeled and parsed views, split files or raw layout, MANO | Paired training data and labeled evaluation |
| [Process generated video](#process-generated-video) | External clips, meshes, perception runtimes and checkpoint | Per-stage status, predictions and no-label measurements |

## Inspect results

```bash
python3 scripts/report.py --check
python3 scripts/report.py
python3 -m unittest discover -s tests -v
```

Open `runs/report.html` in a browser. The page embeds the [two-case figure](thesis_figures/final/topick/fig4_6__genvideo_rgb_parsed_optimized_2case__candidate.png),
two labeled result tables and the generated-video rows. It can be shared
offline as one file. Building it does not alter the exports.

The [report builder](scripts/report.py) recomputes paired differences, overall
and per-object aggregates from [the released CSVs](paper_repro_artifacts/generated_video_full_batch/)
using the original summarizer. It checks stage counts, failure IDs, runtime
timestamps and PNG checksums. Expect 245 completed + 7 failed and 207 smaller
gaps. This verifies consistency, **not** the accuracy of the poses. DexYCB
rows are read from the [result tables](PIOM_RESULTS_INDEX.md), not recomputed.

## Trace the model

In a separate Python environment, install the [requirements](requirements.txt)
and a [PyTorch3D build](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md)
compatible with your PyTorch version and hardware. PyTorch3D is installed separately.

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m scripts.inspect_forward
```

The [trace](scripts/inspect_forward.py) runs `PIOMModel.eval()` on CPU with two
synthetic sequences of different lengths and mesh sizes. The fused tensor has
shape `[2,6,65,128]` and the temporal output is `[2,6,256]`. It checks that
the untrained residual heads preserve the unpadded input poses. No fitted
weights, MANO assets or datasets are used. See [the tensor walkthrough](piom/README.md).

## External files

Place these only for steps that use them. The public repository does not
include the training archives, weights, generated clips or third-party code.
Use trusted checkpoints and serialized arrays. Paths recorded in manifests
and mesh references must resolve on the machine running the commands.

| Input | Default path or argument |
| :--- | :--- |
| DexYCB frames, labels, calibration and YCB models | `_DATA/paper_repro/dexycb/raw/` |
| DexYCB toolkit with `manopth` and licensed MANO files | `_DATA/paper_repro/dexycb/toolkit/dex-ycb-toolkit/` and `assets/mano_v1_2/models/` |
| HaMeR runtime compatible with the [runner](perception/runners/hamer_bbox_side_runner.py) | `third-party/handobj_pose/hands/external/hamer_depth/` with `_DATA/hamer_ckpts/checkpoints/hamer.ckpt` and `_DATA/hamer_ckpts/model_config.yaml` inside |
| FoundationPose checkout, weights and compatible GPU container | `third-party/handobj_pose/objects/external/foundationpose/`; see [Docker runner](perception/runners/run_foundationpose_docker.py) |
| PIOM finetuned weights | Set `CKPT` to the local `finetune_last.pt` for the matching run |
| Generated inputs | `gen_dataset/gen_datas/<clip>/` and the mesh referenced by `cad.info` |

The perception stack is separate from the CPU trace. The HaMeR environment
must support the project's runner. Review the FoundationPose image and mounts
before launching Docker. A checkout of either upstream project alone is not a
guarantee of the original runtime. No video-generation service is required to
inspect previously generated clips.

## Refine one sequence

Set `PARSED` to a trusted parsed `.npz` with a resolvable `object_mesh_path` and
`CKPT` to a matching checkpoint. This stage reconstructs geometry with MANO.

```bash
python -m piom.tools.run_single_sequence_inference infer \
  --parsed_sequence "${PARSED:?set PARSED}" --checkpoint "${CKPT:?set CKPT}" \
  --output_npz runs/example/prediction.npz --device auto
python -m piom.tools.run_single_sequence_inference proxy \
  --prediction_npz runs/example/prediction.npz --output_json runs/example/proxy.json
```

The [single](piom/tools/run_single_sequence_inference.py) and [batch](piom/tools/run_batch_sequence_inference.py)
paths keep the first 120 frames when a sequence is longer. The batch entry
takes `--parsed_list` (one path per line), `--checkpoint`, `--output_root`
and optionally `--proxy_output_root`.

## Rebuild DexYCB

Start with [matched reference and parsed camera views](perception/README.md).
The **stored** convention reads existing hand geometry. In a fresh data
directory with both package roots populated, the build order is:

```bash
python -m piom.data.build_dexycb_gt_sequences
python -m piom.data.build_dexycb_split_index
python -m piom.data.build_dexycb_parsed_sequences
python -m piom.data.build_dexycb_parsed_split_index
python -m piom.data.build_dexycb_perturbed_sequences --preset pinned_v1
python -m piom.data.build_dexycb_training_manifests
```

For **MANO-reconstructed** targets, the alternative is
`python -m piom.data.refresh_dexycb_training_state_manoaligned`, which rebuilds
both sides into separate directories. Do not mix the two sets of paths.

The examples below use the stored-label manifest. For the aligned version,
replace the last component with `manifests_manoaligned_v1_20260415` and
use its matching checkpoint. Stage 1 uses perturbed references. Stage 2
pairs parsed **DexYCB** views with their own labels. Neither uses the
unlabeled generated clips as targets.

```bash
MANIFEST=_DATA/paper_repro/dexycb/derived/piom_training_data/manifests
python -m piom.eval.evaluate_piom --stage finetune --split_name s0_test \
  --manifest_root "$MANIFEST"
python -m piom.eval.evaluate_piom --stage finetune --split_name s0_test \
  --manifest_root "$MANIFEST" --checkpoint "${CKPT:?set CKPT}"
```

The first call evaluates the input baseline, the second evaluates the
checkpoint. Both print JSON. Use the **same** split and reference convention.
Read the [hand-shape caveat and metric definitions](PIOM_RESULTS_INDEX.md).

<details>
<summary>Training entry point and example settings (requires paired data)</summary>

The following is a one-step-per-stage **example**, not the historical
training schedule or a way to recover the published scores:

```bash
python -m piom.training.train_piom_two_stage \
  --manifest_root "${MANIFEST:?set MANIFEST}" --output_root runs/training \
  --pretrain_split_name s0_train --finetune_split_name s0_train \
  --pretrain_steps 1 --finetune_steps 1 --batch_size 1 --dataloader_num_workers 0 \
  --disable_rotation_so3 --translation_noise_std 0 \
  --enable_synchronized_scaling --synchronized_scaling_min_scale 0.95 \
  --synchronized_scaling_max_scale 1.05
```

The [driver](piom/training/train_piom_two_stage.py) requires a nonzero step
or epoch count for each requested stage. Fine-tuning alone requires
`--finetune_init_checkpoint`. Defaults include Adam, a global batch of 16,
learning rates 0.0001 and 0.00005, four data-loader workers per process
and temporal resampling between 0.7 and 1.3. With distributed training,
the global batch must divide evenly across workers participating in training
(processes, not loader workers). The example overrides several defaults.

The driver writes `config.json`, `summary.json` and stage checkpoints under
the run directory. With `--eval_split_name s0_test` it can also write
`eval_baseline.json` and `eval_finetune.json`. Exact historical checkpoints,
per-run settings and the filtered r18 split are not bundled. Do not infer
those settings from directory names.

</details>

## Process generated video

The [batch script](scripts/ops/generated_video/run_generated_video_batch.py)
expects an existing clip directory, not an MP4. See [scene preparation and
depth assumptions](perception/README.md). With the external stack available,
use a new batch root and set `CKPT` to the **r16b** checkpoint for this route:

```bash
RUN=runs/generated_video_batch/example
BATCH=scripts/ops/generated_video/run_generated_video_batch.py
python "$BATCH" init --batch_root "$RUN" --dataset_root gen_dataset/gen_datas \
  008_pudding_box_above_015
for stage in prepare_hand_scene prepare_fp_scene hamer_infer export_hand_sequence \
             foundationpose_infer export_object_sequence build_piom_package \
             build_parsed_sequence piom_infer
do
  python "$BATCH" run_stage --batch_root "$RUN" --stage "$stage" \
    --piom_checkpoint "${CKPT:?set CKPT}" --fail_fast || break
done
python "$BATCH" summary --batch_root "$RUN"
```

Inspect `status.json` before interpreting results. A completed batch has
`parsed/`, `piom_predictions/` and `piom_proxy/`. To aggregate **your own**
batch with its manifest and status, run:

```bash
python scripts/ops/generated_video/summarize_generated_video_batch.py --batch_root "$RUN"
```

This writes `summary/` under that run. The original 197-minute duration came
from a separate `_runtime/full_run.log`; the loop above does not produce that
log. A missing duration is not zero. Do not point this command at the shipped
CSV directory; use `scripts/report.py` there instead.
