# perception

本目录是当前论文主线中，第一方 perception 层的唯一正式代码落点。

子目录职责：
- `wrappers/`：第三方模型运行入口封装
- `exporters/`：把上游输出导成正式协议或中间契约
- `validation/`：对 sequence IO 与 PIOM-ready package 做显式校验
- `runners/`：当前主线仍需的第一方执行脚本
- `datasets/dexycb/`：DexYCB 数据组织、索引、桥接辅助脚本

约束：
- 不在这里放历史 HOIRN bridge
- 不在这里放 vendor 代码
- 所有 perception 输出最终都应收敛到 `PIOM-ready perception package`
