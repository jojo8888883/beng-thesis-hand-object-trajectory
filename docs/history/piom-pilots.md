# PIOM · March 2026 pilot notes

> Historical snapshot. The counts, defaults and status lines below refer to
> early pilots, not the final evaluation. See the [current implementation](../../piom/README.md)
> and [reported results](../../PIOM_RESULTS_INDEX.md).

本目录保存 Gen2Real 论文主线中，`PIOM` 及其前置数据构造阶段的第一方代码。

当前正式范围：
- `data/`：为 `PIOM` 构造正式训练/监督输入
- `geometry/`：按论文主线，从 trajectory 正式重建 hand/object 几何
- `losses/`：按论文主线实现 `rec / smooth / pene` 三类优化目标
- `models/`：当前论文主线下的第一版 `PIOM` 本体骨架
- `training/`：基于 manifest-backed dataset 的第一版 `PIOM` 训练入口
- `tools/`：对 `PIOM` 几何、loss、模型前向与训练 step 做最小 smoke test

当前已落地入口：
- `data/build_dexycb_gt_sequences.py`
  - 作用：把已验证的 DexYCB `PIOM-ready perception package` 规整成 GT trajectory 集合
  - 定位：`PIOM data construction` 的第一版正式入口
- `data/build_dexycb_parsed_sequences.py`
  - 作用：把已验证的 DexYCB parsed-side `PIOM-ready perception package` 规整成 parsed trajectory 集合
  - 定位：`PIOM data construction` 里的 parsed-side 正式入口
  - 当前状态：最近一次显式同步快照已达到 `796` 个 parsed sequences
- `data/build_dexycb_split_index.py`
  - 作用：按 DexYCB toolkit 官方 `s0/s1/s2/s3 + train/val/test` 口径，为现有 packages / GT sequences 生成 split 索引
  - 定位：`PIOM data construction` 里的正式 split 入口
  - 当前状态：已在 `subject-01 / all cameras` 的 800 个 packages 上完成官方 split 重刷
- `data/build_dexycb_parsed_split_index.py`
  - 作用：按同一套官方 split 口径，为 parsed-side packages / parsed sequences 生成 split 索引
  - 定位：`PIOM data construction` 里的 parsed-side split 入口
  - 当前状态：最近一次显式同步快照已对 `796` 个 parsed-side packages/sequences 完成 parsed split index
- `data/build_dexycb_perturbed_sequences.py`
  - 作用：基于 GT sequences + 官方 split 索引，按论文 4 类规则生成 `PIOM` pretrain 所需的 perturbed trajectory 输入
  - 定位：`PIOM data construction` 里的 GT perturbation 正式入口
  - 当前状态：已在 `subject-01 / all cameras` 的 800 个 GT sequences 上生成 3200 份 perturbed inputs
- `data/build_dexycb_training_manifests.py`
  - 作用：把 GT / perturbed / parsed 三类正式产物收敛为 `PIOM` pretrain 与 fine-tune 两阶段可直接消费的 manifest
  - 定位：`PIOM data construction` 里的训练前正式索引入口
  - 当前状态：已完成全机位 manifest 重刷；最近一次显式同步快照为 `pretrain=3200`、`finetune=800`
  - 当前内容：GT / parsed sequences 已开始显式携带 hand/object point clouds 与 depth-valid mask
- `data/refresh_dexycb_training_state.py`
  - 作用：按唯一合法顺序串行刷新 `parsed sequences -> parsed split index -> training manifests`
  - 定位：parsed-side 扩量时的正式状态收敛入口
  - 当前状态：已用于避免并行刷新导致的 fine-tune 索引滞后，并已在 `796` 条 parsed-side 快照上完成同步
- `data/dexycb_training_dataset.py`
  - 作用：把 `pretrain / finetune manifests` 直接转成 `PIOM` 可消费的数据集样本与 padded batch
  - 定位：进入 `PIOM` 本体前的正式数据消费入口
  - 当前状态：已能给出统一 sample 结构，并按 `num_frames` 生成带 `time_mask` 的 collated batch；当前 sample/batch 已显式包含 hand/object point clouds
  - 当前补充：现在也已显式携带 `object_mesh_path`、`target_hand_joints_3d`，并在 object 点云点数不一致时安全返回 ragged list，而不是错误假设可直接 stack
- `geometry/reconstruction.py`
  - 作用：按 exporter 同口径，从 `cam_T_wrist + mano_pose + mano_shape` 与 `cam_T_object + object_mesh_path` 正式重建 hand/object point clouds 与 object normals
  - 定位：进入 `PIOM` loss 之前的正式几何层
  - 当前状态：已在 DexYCB finetune sample 上验证 `target -> reconstruction` 的 `rec` 量级回到 `5.7e-09`
- `losses/piom_losses.py`
  - 作用：按论文 III-C1/III-C2 结构实现 `rec / smooth / pene` 三类 loss 的正式入口
  - 定位：进入 `PIOM` 本体训练前的正式优化目标层
  - 当前状态：已能基于当前 dataset sample 直接计算 loss，并区分 `target` 与 `input` 两种 trajectory 来源
- `models/piom_model.py`
  - 作用：按论文结构把 geometry-aware tokens、pose token、PGCA 与 temporal transformer 串成第一版 `PIOM` 本体骨架
  - 定位：`PIOM` 本体的第一版正式实现入口
  - 当前状态：已能在 regular batch 与 mixed-object ragged batch 上完成前向，并输出 `cam_T_wrist / mano_pose / cam_T_object`
- `tools/smoke_test_piom_losses.py`
  - 作用：对单条 DexYCB sample 做最小几何/loss smoke test
  - 定位：`PIOM` 几何与 loss 层的正式自检入口
  - 当前状态：已验证 `target` 预测时 `rec≈0`，`input` 预测时 `rec` 明显更大
- `tools/smoke_test_piom_model.py`
  - 作用：对正式 dataset batch 跑最小 `PIOM model + loss` smoke test
  - 定位：`PIOM` 本体层的正式自检入口
  - 当前状态：已验证 regular/ragged 两类 batch 都能完成 `forward + rec/smooth/pene` loss 计算
- `training/train_piom.py`
  - 作用：把 manifest-backed `DexYCB` dataset 正式接成 `PIOM` 的第一版训练 loop
  - 定位：`PIOM` 本体进入正式训练前的唯一训练入口
  - 当前状态：已支持论文中已明确写死的训练协议部分：`Adam`、`batch_size=16` 默认值、SO(3) 随机旋转、`0.2m` 全局平移噪声、`[0.7, 1.3]` 时序重采样、mask 最近邻重采样，以及 `num_epochs` 训练语义
  - 当前补充：论文提到的 `synchronized random scaling of hand and object` 仍故意未启用，因为 PDF 未给 scaling range；当前实现不会自行猜测该范围
- `tools/smoke_test_piom_train_step.py`
  - 作用：对 `pretrain regular / finetune regular / finetune ragged` 三类 batch 跑最小 train-step smoke test
  - 定位：`PIOM` 训练入口层的正式自检入口
  - 当前状态：三类 case 都已完成 `forward + loss + backward + optimizer step`，且现在 smoke 会实际经过论文式 augmentation 路径，而不是只测未增强 batch
- `training/train_piom_two_stage.py`
  - 作用：把论文里的 `pretrain -> fine-tune` 两阶段顺序正式接成第一版 driver
  - 定位：`PIOM` 两阶段训练计划的第一版正式入口
  - 当前状态：已继承单阶段入口里的论文显式训练协议；默认优化器/正则已切到 `Adam + weight_decay=0`，默认 `batch_size=16`，并支持 `pretrain_epochs / finetune_epochs`
  - 当前补充：driver 仍保留 `pretrain_steps=0` 的 `finetune-only` 路径，不会因为新增 `epoch` 语义而意外失效
  - 当前补充：driver 现在也可选同步落盘 `eval_baseline.json / eval_finetune.json`，把训练 run 和离线评估结果收进同一 run 目录
  - 当前补充：两阶段 driver 已改成 `pretrain_* / finetune_*` 各自独立超参，不再把 refined parsed-side 的 fine-tune 继续绑在 pretrain 同一组学习率上
  - 当前补充：在 refined parsed-side 上，最小 3 组 fine-tune pilot 已跑完；当前 best schedule-only 为 `finetune_steps=1, finetune_lr=1e-5, finetune_wd=1e-4`
  - 当前补充：训练入口现已额外支持最小必要的 stage-specific `lambda_object_pc / lambda_joint_angle` 权重显式配置，用于检查当前 object-side 是否因 `rec_joint_angle` 长期压制 `rec_object_pc` 而难以改善
  - 当前补充：首个 targeted reweight pilot `pilot_subject01_s0_train_cuda0_residual_refined_ft1_lr1e5_obj100_joint1e-1_eval_20260323` 已跑完：
    - `s0_val`: `78.03mm / 38.23mm`
    - `s3_val`: `69.52mm / 11.79mm`
  - 当前补充：围绕该点的最小邻域搜索也已完成：
    - `obj80 / joint0.1`: `79.45mm / 38.46mm`, `71.53mm / 11.77mm`
    - `obj120 / joint0.1`: `79.59mm / 38.20mm`, `71.59mm / 11.94mm`
    - `obj100 / joint0.2`: `77.82mm / 39.07mm`, `69.65mm / 13.02mm`
  - 当前补充：这说明 `finetune_lambda_object_pc=100.0, finetune_lambda_joint_angle=0.1` 仍是当前最稳锚点
  - 当前补充：同一锚点上的 `finetune_steps=2` 也已验证：
    - `s0_val`: `79.69mm / 38.58mm`
    - `s3_val`: `71.45mm / 12.09mm`
  - 当前补充：这进一步说明当前微调搜索在 `subject-01 / first-camera` 这组快照上已经基本到头；GT-side 全机位扩张已完成，当前主杠杆是继续扩大 parsed-side 覆盖
- `tools/smoke_test_piom_two_stage.py`
  - 作用：对两阶段 driver 跑最小 `pretrain -> finetune` smoke test
  - 定位：`PIOM` 两阶段训练层的正式自检入口
  - 当前状态：已验证两阶段切换能完成、持续产生非零参数更新，并检查正式训练产物与 `eval_baseline / eval_finetune` 会完整落盘
- `eval/evaluate_piom.py`
  - 作用：对 `PIOM` 做第一版正式离线评估，可同时评估 `input baseline` 与训练 checkpoint
  - 定位：`PIOM` 训练闭环里的正式评估入口
  - 当前指标：`mpjpe / adds / discrete Frechet / jerk`
  - 当前状态：已完成完整 `s0_val / s3_val` 聚合评估；当前最可靠 baseline 口径为 `s0_val: MPJPE=80.11mm, ADD-S=38.23mm` 与 `s3_val: MPJPE=72.08mm, ADD-S=11.78mm`
- `tools/smoke_test_piom_eval.py`
  - 作用：对 evaluator 跑最小 `baseline -> tiny checkpoint` smoke test
  - 定位：`PIOM` 评估层的正式自检入口
  - 当前状态：已验证 evaluator 能同时评估 `input baseline` 与临时 checkpoint，并已暴露出“当前 tiny checkpoint 明显差于 baseline”的真实现象
- `tools/summarize_training_runs.py`
  - 作用：统一汇总 `summary.json` 与 `eval_*_full.json`，显式比较 `baseline -> finetune` 的指标变化
  - 定位：`PIOM` 训练计划收敛阶段的正式 run 比较入口
  - 当前状态：已用于确认当前 `two-stage residual` 在完整 `s0_val / s3_val` 上的手侧提升，并且整体优于同配置 `finetune-only`

当前最新里程碑：
- 共享 GPU 机器上的正式 PIOM 训练现在统一采用 `wait-and-run` 后台脚本方式启动；恢复或续跑时默认延续这一操作原则，不再手动等空窗后临时起训
- 当进入论文显式训练协议（`Adam + batch_size=16 + augmentations`）时，`batch_size` 现在按 **global batch** 解释；严格路径默认通过 `torchrun`/DDP 保持 `global batch16`，而不是把单卡批量缩小后再宣称“等效”。
- 后续正式 run 的补充 `s3` 全量评估默认也走 GPU，以速度优先；只有在用户明确要求优先释放训练卡时，才切回 CPU 评估
- DexYCB parsed-side hand exporter 已完成两层关键语义修正：
  - `pred_cam_t_full.z` 按真实相机焦距重新缩放到 DexYCB 相机尺度
  - `cam_T_wrist[:3,3]` 统一按 GT exporter 语义存成 `metric_cam_t / 1000`
- `PIOM model` 现在也已显式切到 residual refinement 语义：
  - 输出头零初始化，保证未训练模型严格退化成 parsed-side baseline
  - hand wrist translation 在 model-space 内部按 `x1000` 归一化后再做 refinement，避免直接在 `/1000` 存储语义上回归导致量级失衡
- 这次修正后，parsed-side hand baseline 已回到合理量级，不再是量纲错误主导
- 当前最新正式评估结论是：
  - 旧的绝对位姿 pilot `pilot_subject01_s0_train_cpu_20260321/finetune_last.pt` 明显差于 baseline，说明“从零回归绝对 trajectory”这条实现方向不对
  - 当前最可靠的基线比较不再看 `limit=5`，而是完整验证集：
    - `s0_val baseline`: `MPJPE=80.11mm`, `ADD-S=38.23mm`
    - `s3_val baseline`: `MPJPE=72.08mm`, `ADD-S=11.78mm`
  - 当前最佳短程 pilot 是 `pilot_subject01_s0_train_cuda0_residual_eval_20260321`；它在完整验证集上的聚合结果为：
    - `s0_val two-stage residual`: `MPJPE=77.70mm`, `ADD-S=38.55mm`
    - `s3_val two-stage residual`: `MPJPE=69.81mm`, `ADD-S=12.37mm`
  - 同配置 `finetune-only` 对照 `pilot_subject01_s0_train_cuda0_finetune_only_eval_20260321` 明显更弱：
    - `s0_val finetune-only`: `MPJPE=79.94mm`, `ADD-S=38.65mm`
    - `s3_val finetune-only`: `MPJPE=72.59mm`, `ADD-S=12.21mm`
  - 因而当前可以正式确认：
    - 两阶段 `pretrain -> finetune` 在现有 DexYCB 快照上确实比 `finetune-only` 更能改善 hand-side metrics
    - 当前剩余主瓶颈已收敛为“如何在保留 two-stage residual 路线的前提下，把 object-side 指标也从 baseline-parity 拉到稳定增益”
  - 从论文全局反看，当前 fine-tune 数据虽然已经具备 parsed-side，但它还不是完整论文同款的 `DAV + HaMeR(+depth refine) + FoundationPose`
  - DexYCB hand parsed-side 的 `depth-aware rigid refine` 现已落地：
    - 单条真实序列 `20200709-subject-01__20200709_141754__836212060125` 上，`63` 个 valid hand 帧里有 `13` 帧应用了 rigid refine
    - 平均最近邻误差从 `10.36mm` 降到 `6.89mm`
    - `subject-01 / first-camera / 前 100 条序列` 已整批刷新为 refined parsed-side，并已同步回 `parsed_sequences / manifests`
    - 第二台相机 `839512060362 / 前 100 条序列` 的 parsed-side 切片也已完成，并已同步回 `parsed_sequences / manifests`
    - 随后 parsed-side 已进一步扩到 `subject-01 / all cameras` 的近全覆盖，并已统一重刷到：`parsed=800`、`finetune=800`
  - 当前 refined parsed-side baseline 的最新结果是：
    - `s0_val baseline`: `MPJPE=79.82mm`, `ADD-S=38.23mm`
    - `s3_val baseline`: `MPJPE=71.88mm`, `ADD-S=11.78mm`
    - 说明 refined parsed-side 当前已带来小幅 hand-side 改善，但 object-side 仍基本持平
  - 基于 refined parsed-side 的同配置短程 `two-stage residual` pilot 也已跑完：
    - `s0_val`: `MPJPE=80.58mm`, `ADD-S=38.52mm`
    - `s3_val`: `MPJPE=72.97mm`, `ADD-S=11.92mm`
    - 说明 refined parsed-side 本身更好，但旧的短程 two-stage schedule 没有自动继承这份增益
  - 当前最短且正确的上游推进顺序因此已经更新为：
    1. 冻结当前 best anchor：`finetune_steps=1, finetune_lr=1e-5, finetune_lambda_object_pc=100.0, finetune_lambda_joint_angle=0.1`
    2. 当前 parsed-side 覆盖已到 `800/800`，后续主杠杆应以 `finetune=800` 的完整 `subject-01` 分布继续推进 PIOM two-stage residual 训练，而不是继续等待感知扩量
    3. 再决定是否需要把 DAV 显式接进 DexYCB parsed-side

当前明确边界：
- 这里不再接受 `HOIRN` 协议或 `input_data.npy`
- `PIOM` 只面向正式 package 与后续正式 data-construction 产物开发

## 2026-03-24 Parsed796 Full-Epoch Pilot

- `parsed796` 大分布第一次暴露出的真正训练缺陷已经定位并修复：ragged parsed-side batch 下，不同物体点数 + 不同序列长度会让 `input_object_pcd` 进入 list 分支，旧实现没有把时间维 ragged 对齐到统一语义。
- 当前修复已提交：`f4c791c fix(piom): support ragged parsed-side batches`
  - `models/piom_model.py`：ragged sequence tokens 按 `max_T` 做时间维补零
  - `losses/piom_losses.py`：ragged object loss 按 target 真正帧长截断 padded 预测
  - `tools/smoke_test_piom_model.py`：已强化为 mixed-object + mixed-length smoke，并已通过
- 修复后第一轮真正覆盖 `s0_train` 一整遍的 refined parsed-side run 已跑完：
  - `pilot_subject01_s0_train_cuda0_residual_refined_ft319_lr1e5_obj100_joint1e-1_parsed796_eval_20260324_raggedfix`
  - 保持当前 best anchor 不变，只把 `finetune_steps` 从 `1` 提到 `319`
- 当前聚合结果：
  - `s0_val baseline -> finetune`: `MPJPE 161.58 -> 155.41`, `ADD-S 15.52 -> 15.15`, `FD_object 41.24 -> 40.38`
  - `s3_val baseline -> finetune`: `MPJPE 161.82 -> 158.30`, `ADD-S 26.21 -> 25.79`, `FD_object 72.42 -> 71.50`
- 这说明在 `parsed796` 大分布上，过去 `finetune_steps=1` 的结论主要受 severe undertraining 影响；当前 refined parsed-side 下，只要 fine-tune 真正看够一个完整 epoch，`two-stage residual` 已能在 `s0/s3` 两个完整验证集上形成 hand/object 的整体正向增益。

## 2026-03-25 Parsed800 Full-Coverage Pilot

- `subject-01 / all cameras` 的 parsed-side 已正式补齐到 `800/800`，当前 training state 已对齐到：`pretrain=3200`、`finetune=800`。
- 在完整 `parsed800` 分布上的首轮 full-coverage run 已完成：
  - `pilot_subject01_s0_train_cuda3_residual_refined_ft320_lr1e5_obj100_joint1e-1_parsed800_eval_20260325`
  - 配置保持当前 best anchor 不变，只把 `finetune_steps` 调整到 `320`（对应 `s0_train=640, batch_size=2` 的一整遍）
- 当前聚合结果：
  - `s0_val baseline -> finetune`: `MPJPE 160.74 -> 155.22`, `ADD-S 17.39 -> 16.96`, `FD_object 47.21 -> 46.34`
  - `s3_val baseline -> finetune`: `MPJPE 161.82 -> 159.34`, `ADD-S 26.21 -> 25.68`, `FD_object 72.42 -> 71.67`
- 当前结论：`two-stage residual` 在完整 `subject-01` 分布上依然成立；当前主瓶颈已从 parsed-side coverage 转到 PIOM 训练计划本身，而不是 perception 扩量。
