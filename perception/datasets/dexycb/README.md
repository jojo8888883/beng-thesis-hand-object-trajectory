# DexYCB dataset adapters

[输入约定](../../README.md) · [外部依赖](../../../PAPER_REPRO_INDEX.md#external-files) · [生成训练清单](../../../PAPER_REPRO_INDEX.md#rebuild-dexycb)

## 单次导出一条相机视角

下面以历史记录中的一个视角说明顺序，要求已准备原始数据、标定、模型和感知环境。
在仓库根目录执行，选用新的输出目录或检查已有输出，避免覆盖旧结果。先导出参考数据、准备两个场景：

```bash
DX=perception/datasets/dexycb
SEQ=20200709-subject-01/20200709_141754
CAM=836212060125
ID=20200709-subject-01__20200709_141754__836212060125
DERIVED="$PWD/_DATA/paper_repro/dexycb/derived"
HS="$DERIVED/hamer_scenes/$ID"
FP="$DERIVED/foundationpose_scenes/$ID"
python "$DX/export_dexycb_sequence_to_package.py" --sequence_name "$SEQ" --camera_serial "$CAM"
python "$DX/prepare_hamer_hand_scene.py" --sequence_name "$SEQ" --camera_serial "$CAM"
python "$DX/prepare_foundationpose_scene.py" --sequence_name "$SEQ" --camera_serial "$CAM"
```

手部推理需要能导入 HaMeR 的环境，物体推理需要 FoundationPose 的 GPU 容器。
先用 `--dry_run` 查看容器参数和挂载，确认环境和镜像后才执行带 `--run` 的命令。

```bash
HAMER="$PWD/third-party/handobj_pose/hands/external/hamer_depth"
PYTHONPATH="$HAMER:$PWD" python perception/runners/hamer_bbox_side_runner.py \
  --img_folder "$HS/rgb" --bbox_json "$HS/bbox.json" --side_json "$HS/side.json" \
  --out_folder "$HS/hamer_raw_output" --checkpoint "$HAMER/_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
python perception/runners/run_foundationpose_docker.py --scene_dir "$FP" --dry_run
```

确认后运行物体估计，再导出、对齐和校验：

```bash
python perception/runners/run_foundationpose_docker.py --scene_dir "$FP" --run
python "$DX/export_foundationpose_object_sequence.py" --scene_dir "$FP"
python "$DX/export_hamer_hand_sequence.py" --scene_dir "$HS"
python "$DX/refine_hamer_hand_sequence_with_depth.py" --sequence_id "$ID"
python "$DX/export_dexycb_parsed_sequence_to_package.py" --sequence_id "$ID"
python perception/validation/validate_piom_package.py \
  --package_dir "$DERIVED/perception_packages_parsed/$ID" --strict-shape
```

单个视角用于检查文件和字段，不构成可训练且可评估的完整划分。
批量脚本 `batch_export_dexycb_parsed_packages.py` 会把 `--hamer_python` 解析为文件路径，
并在 HaMeR 目录下执行部分导出步骤。直接沿用相对路径可能找不到解释器、标定或原始数据。
上面的分步调用让导出和精配准都在仓库根目录执行。

## 工具索引

当前正式脚本：
- `fetch_dexycb_assets.py`：从 DexYCB 官方 Google Drive 下载并解压最小必需资产到本地规范目录
- `inspect_dexycb_assets.py`：检查 DexYCB raw / annotations / toolkit / models 是否达到可导出状态
- `export_dexycb_sequence_to_package.py`：把单条 DexYCB 序列的单相机视角导出为 `PIOM-ready perception package`
- `batch_export_dexycb_packages.py`：按 subject 批量导出 DexYCB package，并可逐包调用正式 validator
- `batch_export_dexycb_parsed_packages.py`：按 subject 批量串联 FoundationPose object-side、HaMeR hand-side 与 parsed-side package 导出；现支持 `--camera_serials` 分片和 `--fp_gpus` 指定 FoundationPose Docker GPU
- `batch_refine_dexycb_parsed_packages.py`：对现有 DexYCB parsed-side 序列批量补 hand depth-aware refine，并刷新 parsed package
- `prepare_foundationpose_scene.py`：把单条 DexYCB 序列视角整理成 FoundationPose 官方 `run_demo.py` 可直接消费的 scene 目录
- `export_foundationpose_object_sequence.py`：把 FoundationPose `ob_in_cam/*.txt` 结果规整成结构化 object trajectory 文件
- `prepare_hamer_hand_scene.py`：把单条 DexYCB 序列视角整理成 HaMeR `rgb + bbox.json + side.json` 最小输入 scene
- `export_hamer_hand_sequence.py`：把 HaMeR raw `*_raw.npz` 结果规整成结构化 hand trajectory 文件
- `refine_hamer_hand_sequence_with_depth.py`：用 DexYCB 原始 depth + hand seg 对结构化 HaMeR hand trajectory 做 depth-aware rigid refine
- `export_dexycb_parsed_sequence_to_package.py`：把 parsed-side hand/object trajectory 合并成正式 `PIOM-ready perception package`
- `prepare_pipeline_data.py` / `prepare_hand_side_info.py` / `prepare_depth_links.py`：历史整理脚本，现已并入第一方 DexYCB 区

约束：
- DexYCB 原始数据与标注不纳入 Git
- 正式 package 输出根目录统一使用：`./_DATA/paper_repro/derived/perception_packages/dexycb/`
- DexYCB 官方逐帧 label 继续保留在 `raw/` 官方目录语义下，不额外拆到 `annotations/`

当前最小正式流程：
1. 用 `fetch_dexycb_assets.py` 拉取 `calibration` / `models` / 至少一个 `subject` 包到 `_DATA/paper_repro/dexycb/`
2. 用 `inspect_dexycb_assets.py` 验证本地闭环是否达到 exporter 可执行状态
3. 用 `export_dexycb_sequence_to_package.py` 导出首个正式 package
4. 用 `batch_export_dexycb_packages.py` 批量导出更多 GT-side package，为 `PIOM data construction` 准备输入
5. 在 parsed-side 上，先用 `prepare_foundationpose_scene.py` 生成官方 FoundationPose scene；当前项目已明确接受“只使用 first visible-frame GT mask 做 object 初始化；若序列开头对象不可见，则 FoundationPose scene 从第一张对象可见帧开始，后续 exporter 再映射回完整 frame_ids”
6. 再用 `perception/runners/run_foundationpose_docker.py` 跑官方 `run_demo.py`
7. 最后用 `export_foundationpose_object_sequence.py` 把 raw `ob_in_cam` 结果收成结构化 object trajectory
8. 对 hand parsed-side，用 `prepare_hamer_hand_scene.py` 从 DexYCB label 直接派生 `bbox.json + side.json + rgb/`
9. 再用 `perception/runners/hamer_bbox_side_runner.py` 跑 HaMeR raw hand estimates
10. 用 `export_hamer_hand_sequence.py` 把 raw `*_raw.npz` 结果收成结构化 hand trajectory
11. 再用 `refine_hamer_hand_sequence_with_depth.py` 基于 DexYCB 原始 depth + `seg==255` hand mask 做 depth-aware rigid refine，得到 canonical refined hand trajectory
12. 用 `export_dexycb_parsed_sequence_to_package.py` 把 refined hand trajectory 与 object trajectory 合并成正式 package
13. 若要批量推进同一 subject，可用 `batch_export_dexycb_parsed_packages.py`

## 早期局部验证记录

以下数字只描述当时的局部试跑，不能作为第四章主实验的样本量或精度。
- 当前 DexYCB parsed-side 已经具备 `HaMeR + FoundationPose -> parsed package` 的正式链路
- 但它还不是完整论文同款的 `DAV + HaMeR(+depth refine) + FoundationPose`
- DexYCB hand parsed-side 的 `depth-aware rigid refine` 现已落地：
  - 单条真实序列 `20200709-subject-01__20200709_141754__836212060125` 上，`63` 个 valid hand 帧里有 `13` 帧应用了 rigid refine
  - 平均最近邻误差从 `10.36mm` 降到 `6.89mm`
  - `subject-01 / first-camera / 前 100 条序列` 已整批刷新为 refined parsed-side，结果 `100 exported / 0 failed`

当时记录的序列检查：
- `20200709-subject-01__20200709_141754__836212060125`
  - FoundationPose object trajectory：`72/72` valid frames
  - HaMeR hand trajectory：`63/72` valid frames
  - parsed-side package：`validate_piom_package.py --strict-shape -> PASS`
- `subject-01 / first-camera / 前 100 条序列`
  - `batch_export_dexycb_parsed_packages.py --skip_existing --validate --strict_shape`
  - 结果：`exported=2, skipped=98, failed=0`
  - 当前已同步刷新为：`100` 个 parsed sequences、`finetune=100`
