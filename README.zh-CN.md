# 从视频恢复手和物体的三维轨迹

**本科毕业设计 · 机器人工程** &nbsp; / &nbsp; [English](README.md) · [复现步骤](PAPER_REPRO_INDEX.md) · [模型与张量](piom/README.md) · [主实验结果](PIOM_RESULTS_INDEX.md) · [代码导航](REPO_ENTRYPOINTS_INDEX.md)

一只手在视频里握住了布丁盒。把手和盒子分别恢复到三维空间后，手指还在盒子旁边吗？这个项目先把手和物体对齐到同一个相机坐标系，再结合前后帧修正姿态。最终输出是**随时间变化的手和物体三维轨迹**，不是机器人控制指令。

[![布丁盒第 27 帧：生成视频、解析轨迹和 PIOM 优化轨迹](docs/preview.png)](thesis_figures/final/topick/fig4_6__genvideo_rgb_parsed_optimized_2case__candidate.png)

*布丁盒，第 27 帧。* 橙色是手关节，蓝色是物体表面。右侧两幅图使用相同视角，不是向视频画面投影的叠图。点击图片可查看两条视频的八个关键帧。

## 不装训练环境也能看结果

在仓库根目录运行以下命令，只需 Python 3.10 或更新版本，不需要显卡、模型权重或第三方库。

```bash
python3 scripts/report.py
```

用浏览器打开 **`runs/report.html`**。可以切换帧、对照两组有标注实验、按物体和编号查询 252 条处理记录。页面支持中英文，离线可用。只想核对文件时，运行 `python3 scripts/report.py --check`。它从逐条数据核对汇总，读取已报告的 DexYCB 数值，不重新评估模型。

**想直接看模型怎么跑？** [安装 PyTorch 和 PyTorch3D 后](PAPER_REPRO_INDEX.md#trace-the-model)，运行 `python -m scripts.inspect_forward`。它在 CPU 上用两条虚拟序列跑一次真实模型，逐层打印张量形状，不需要权重，也不代表模型精度。

## 真实视频和生成视频分别回答什么问题？

**用有标注的真实视频，判断误差有没有下降。** 训练和主定量评估使用 DexYCB。第一阶段从加过扰动的标注轨迹恢复原轨迹；第二阶段用对应视频的解析结果作为输入，仍以原标注为目标。下表每行都是“本组解析基线 → 优化后”，单位均为毫米，越小越好。

| 手部参考及实验设置 | 实验编号 | 手关节平均位置误差 MPJPE | 物体表面最近点误差 ADD-S |
| :--- | :--- | ---: | ---: |
| 直接读取已有标注，手部定义不完全一致 | r16 | 170.01 → 168.38 | 63.81 → 62.64 |
| 相同设置复跑 | r16b | 170.01 → 168.53 | 63.81 → 62.82 |
| 只筛训练集，测试集不变 | r18 | 170.01 → **174.07** | 63.81 → 62.73 |
| 用 MANO 手模型重建参考 | r19 | 151.62 → 151.29 | 63.81 → 62.68 |

改进幅度有限。r18 的手部误差反而增大；r19 改变了参考值的定义，不能把 170.01 到 151.62 的差算成模型收益。[评估说明](PIOM_RESULTS_INDEX.md)列出了轨迹距离、手形参数的来源和比较限制。

**用无标注的生成视频，判断整条流程能否运行、输出发生了什么变化。** 这批视频不参与监督微调。用 r16b 的权重处理 6 类物体、252 条视频，耗时 **197.0 分钟**，其中 **245 条完成推理，7 条失败**。完成推理不等于抓取成功。

- 207 条的手物采样点最小间距缩小，37 条增大。另有 1 条没有共同有效帧，原表中的 0 是占位值。
- 按原表 245 条记录计算，间距缩小量的中位数为 **7.7052 毫米**。这个指标不能证明接触正确，也不能排除穿透。
- 只有 105 条的手部抖动指标下降，整体未呈现稳定改善。项目没有做真机验证。

[逐条记录](paper_repro_artifacts/generated_video_full_batch/per_sequence_metrics.csv) · [分类汇总](paper_repro_artifacts/generated_video_full_batch/per_object_summary.csv) · [失败清单](paper_repro_artifacts/generated_video_full_batch/failed_clips.csv) · [全量汇总](paper_repro_artifacts/generated_video_full_batch/overall_summary.json)

## 从哪里读代码

| 环节 | 实现 | 关键内容 |
| :--- | :--- | :--- |
| 解析 | [手和物体的输入适配](perception/README.md) | 对齐 HaMeR 与 FoundationPose 的帧号、坐标和有效性标记 |
| 训练 | [两阶段数据组织](piom/data/dexycb_training_dataset.py) | 加扰轨迹和解析轨迹分别与同一序列的标注配对 |
| 优化 | [PIOM 前向计算](piom/models/piom_model.py) | 共享点云编码器，融合手物几何和姿态信息，逐帧输出修正量 |
| 评估 | [有标注误差](piom/eval/evaluate_piom.py)与[无标注诊断](piom/tools/run_single_sequence_inference.py) | 区分几何误差、轨迹距离和不依赖标注的诊断量 |

PIOM 的方法设计来自 Kai Ye 等人的 [Gen2Real](https://arxiv.org/abs/2509.14178)。本毕设的工作是搭建和实现其中从视频到轨迹的处理流程，完成数据组织、模型训练与评估、[标注一致性排查](PIOM_FIG4_R18_R19_AUDIT_20260416.md)和生成视频批量验证，不包含机器人执行闭环。数据、权重、MANO 模型和第三方运行环境不随仓库发布。

[系统流程](thesis_figures/final/topick/图3-1pipeline_01.png) · [模型结构](thesis_figures/final/topick/图4-1piom.png) · [两阶段训练](thesis_figures/final/topick/图4-2两阶段训练.png) · [DexYCB 关键帧](thesis_figures/final/topick/fig4_3__keyframe_comparison__formal.png)
