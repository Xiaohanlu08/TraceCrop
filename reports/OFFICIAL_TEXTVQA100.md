# TextVQA 官方标注固定 100 条初评

2026-12-15。使用官方 TextVQA 0.5.1 val 原问题与 10 人答案，不使用整理版问题/推理链。原验证集有 5,000 条，其中现有缓存可提供 851 条的图像；核对图像 ID/原标注尺寸后，按 seed=20261215 均匀抽取固定 100 条，并在预测前保存清单。缓存图像未与原始完整图片压缩包逐字节比对，图像可用性限制了抽样总体，不能等同完整验证集成绩。

| 方法 | VQA 分数（0–100） | 失败 |
|---|---:|---:|
| Direct | 75.0 | 0 |
| Original ViCrop | 79.5 | 0 |
| 同尺寸 Random Crop | 75.2 | 0 |

采用独立 MMF TextVQAAccuracyEvaluator：EvalAI 规范化与 10 答案 leave-one-out soft VQA score。参考代码仅保存在 external/，内容 SHA256 固定为 e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a，保存原许可证。与 ViCrop get_score.py 的 300 个逐样本/方法分数对照，本批次无差异。完整预测及评分见同级 run 目录。

配对 bootstrap，seed=20261215，5,000 次重采样：ViCrop–Direct 为 +4.5 个百分点，95% 区间 [-1.1, 10.5]；ViCrop–Random 为 +4.3，区间 [-1.0, 10.0]。均跨 0，不能判定已获得稳定增益。Direct 零分→ViCrop 正分 7 条，反向 1 条；软分变化不完全由这两个计数描述。

模型、Processor 和预算见 REPRODUCTION.md。各方法最终 Crop 数量为 0/1/1；两种裁剪逐样本匹配框宽高及最终视觉 Token，但累计定位开销不同。

首轮运行通过字段白名单和独立评分隔离数据流，但未启用 OS 访问限制。随后建立 Landlock 白名单：实测标签与原始标注 open() 返回 PermissionError，合成图完整推理通过。正在对同一固定 100 条执行 Landlock 重跑，结果将独立保存并逐条比对，不用旧答案代替新运行。
