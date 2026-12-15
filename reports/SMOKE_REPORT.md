# TraceCrop 实际运行报告 — 2026-12-15

这些是工程 smoke 结果，不是论文标准 Benchmark 成绩。未进行训练或研究创新。

| 输入 | 数量 | Direct 正确 | Original ViCrop 正确 | Random Crop 正确 | 失败 |
|---|---:|---:|---:|---:|---:|
| 新生成数字合成图 | 3 | 2 | 2 | 2 | 0 |
| 固定前 20 条 adapted TextVQA val | 20 | 14 | 17 | 15 | 0 |
| 合成图替换为同尺寸黑图 | 3 | 0 | 0 | 0 | 0 |

评分是 strip + casefold 后单目标精确匹配，不能将 17/20 称为标准 TextVQA VQA Accuracy。真实样本来自既有 VisReason 整理版，删除固定的定位指令后，只给模型图像和问题；未使用旧推理链、真实框或历史预测。样本按原文件前 20 条固定，无按成绩筛选。数据来源哈希见 textvqa20_provenance.json。

20 条真实图像的平均开销：

| 方法 | 最终视觉 Token | 累计 prefill 视觉 Token | 模型 forward 调用（含解码） | 秒/条 |
|---|---:|---:|---:|---:|
| Direct | 236.30 | 236.30 | 5.10 | 0.644 |
| ViCrop | 310.35 | 782.95 | 7.30 | 1.404 |
| Random Crop | 310.35 | 310.35 | 4.90 | 0.662 |

ViCrop 包含问题注意力和通用描述注意力两次定位 forward；Random Crop 没有这笔开销。这里只匹配随机框尺寸和最终图像 Token，并未实现全流程累计预算严格匹配。延迟来自共享 H200、包含首次推理热身，不能当作独占 GPU 性能基准。最大进程 torch 分配峰值为 8,068,235,776 bytes（约 7.51 GiB），不是整卡显存。

所有样本保留原始输出，包括错误答案；黑图输出均为 12345。合成图无裁剪收益，真实小样本有改善，但样本量和数据整理过程均不足以支持有效性或原创性结论。

证据：各 run 目录下的 predictions.jsonl / scores.json 保存于本报告同级目录；artifact_index.json 列出本地/服务器保存的全部原始 trace 文件及 SHA256。二进制 Attention Map、Crop 和含本机路径的完整 manifest 保存在被 Git 忽略的 outputs/，未重新分发原数据集图片或模型权重。官方模型身份见 verified_model.json。

已验证：26 个主配置样本均成功，attention 二维且有限，Crop 非空，ViCrop/Random Crop 最终视觉 Token 逐样本一致，无重复/遗漏 ID。原始上游代码工作树无修改。三个独立评分完整性测试通过。

随后已完成官方标注固定 100 条、独立标准评分和 Landlock 隔离重跑，见 [OFFICIAL_TEXTVQA100.md](OFFICIAL_TEXTVQA100.md)。反事实 Crop、选项置换和完整验证集等仍待验证；当前结果不代表可信性审计全部通过，尚未开展多层融合创新。
