# PIOM Run Comparison Figure

输出文件：`fig4_piom_run_comparison.png`

## 用法

- 这是一个 **within-line baseline delta** 图，不是绝对值横比图。
- 颜色含义：绿色表示指标下降（更好），红色表示指标上升（更差）。
- `r19*` 使用 MANO-aligned targets，baseline 语义与 `r16/r16b/r18` 不同。
- 因此：`r19` 只能和它自己的 baseline 做 line 内比较，不能和旧线 baseline 直接横比。

## 主要结论

- `r16/r16b`：小幅正向 refinement，但提升有限。
- `r18`：clean-train 过滤并未改善整体结果，反而让 MPJPE 变差。
- `r19`：统一 hand semantic convention 后，全量 MPJPE 只有小幅改善，object 侧更清楚，hand temporal 指标没有改善。

## 明细

### r16 (mixed semantics)
- MPJPE: baseline `170.014` -> finetune `168.382` (delta `-1.633` mm)
- ADD-S: baseline `63.811` -> finetune `62.642` (delta `-1.168` mm)
- FD hand: baseline `4055.796` -> finetune `4033.966` (delta `-21.830` mm)
- FD object: baseline `177.041` -> finetune `175.272` (delta `-1.768` mm)
- JK hand: baseline `361.633` -> finetune `364.825` (delta `+3.192` deg)
- JK object: baseline `7.123` -> finetune `7.465` (delta `+0.342` deg)

### r16b (mixed semantics)
- MPJPE: baseline `170.014` -> finetune `168.528` (delta `-1.486` mm)
- ADD-S: baseline `63.811` -> finetune `62.818` (delta `-0.993` mm)
- FD hand: baseline `4055.796` -> finetune `4034.085` (delta `-21.712` mm)
- FD object: baseline `177.041` -> finetune `175.582` (delta `-1.458` mm)
- JK hand: baseline `361.633` -> finetune `364.831` (delta `+3.198` deg)
- JK object: baseline `7.123` -> finetune `7.407` (delta `+0.284` deg)

### r18 (clean-train, mixed test semantics)
- MPJPE: baseline `170.014` -> finetune `174.072` (delta `+4.057` mm)
- ADD-S: baseline `63.811` -> finetune `62.727` (delta `-1.084` mm)
- FD hand: baseline `4055.796` -> finetune `4074.489` (delta `+18.693` mm)
- FD object: baseline `177.041` -> finetune `175.469` (delta `-1.572` mm)
- JK hand: baseline `361.633` -> finetune `362.597` (delta `+0.965` deg)
- JK object: baseline `7.123` -> finetune `7.329` (delta `+0.206` deg)

### r19* (MANO-aligned semantics)
- MPJPE: baseline `151.623` -> finetune `151.291` (delta `-0.332` mm)
- ADD-S: baseline `63.811` -> finetune `62.680` (delta `-1.131` mm)
- FD hand: baseline `4036.078` -> finetune `4045.048` (delta `+8.971` mm)
- FD object: baseline `177.041` -> finetune `175.365` (delta `-1.675` mm)
- JK hand: baseline `361.633` -> finetune `367.253` (delta `+5.620` deg)
- JK object: baseline `7.123` -> finetune `7.462` (delta `+0.339` deg)

## 论文使用建议

- 这张图适合作为运行对照或审计收口图。
- 如果放正文，建议配合表格使用，而不是单独承担全部结论。
- 图注里要明确写：`r19` 为 manoaligned line，不能与旧 mixed-semantics baseline 直接横比。
