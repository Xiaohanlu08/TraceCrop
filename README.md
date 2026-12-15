# TraceCrop

Traceable Visual Evidence Cropping：可追溯视觉证据裁剪与 Training-Free 视觉推理研究。

以 ViCrop 为基线，先验证真实性、复现性和数据隔离，再研究多层注意力融合。名称为本项目工作名称，不代表已完成创新或名称唯一性检索。

第一阶段仅使用 Qwen2.5-VL-3B-Instruct / Relative Attention，不训练模型。原始代码置于被忽略的 `external/mllms_know`，固定版本见 `upstream.lock.json`，不重新分发作者修改版 Transformers。

阅读 [复现记录](REPRODUCTION.md)、[审计报告](AUDIT_REPORT.md)、[远程资源流程](docs/REMOTE_COMPUTE.md)、[迭代记录](CHANGELOG.md)。

每次工程修复与研究改动分别提交；运行以独立 run_id 保存配置、代码与模型 revision、样本清单哈希、完整输出和失败项。没有真实运行不得登记成绩。测试标签不得参与定位、调参或停止决策。
