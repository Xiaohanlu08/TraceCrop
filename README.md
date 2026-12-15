# TraceCrop

Traceable Visual Evidence Cropping：可追溯视觉证据裁剪与 Training-Free 视觉推理研究。

以 ViCrop 为基线，先验证真实性、复现性和数据隔离，再研究多层注意力融合。名称为本项目工作名称，不代表已完成创新或名称唯一性检索。

第一阶段仅使用 Qwen2.5-VL-3B-Instruct / Relative Attention，不训练模型。原始代码置于被忽略的 `external/mllms_know`，固定版本见 `upstream.lock.json`，不重新分发作者修改版 Transformers。

阅读 [复现记录](REPRODUCTION.md)、[审计报告](AUDIT_REPORT.md)、[远程资源流程](docs/REMOTE_COMPUTE.md)、[迭代记录](CHANGELOG.md)。

后续真实迭代见 [独立验证结果](reports/ITERATION_RESULTS.md)。冻结的缓存预算方案在第二组独立 501 条上达到 **76.95 vs 原始 72.02，+4.93 pp，95% CI [+1.97,+7.82]**。这是首次正向独立子集结果；耗时增加，裁剪定位贡献尚未证明，另有 1001 条冻结验证正在运行。详见 [完整结果与限制](reports/CACHE_V4_VALIDATION501.md)。

已完成 Qwen2.5-VL-3B 单图、20 条真实图像最小对照与黑图测试，以及 [官方标注固定 100 条评测和隔离重跑](reports/OFFICIAL_TEXTVQA100.md)。100 条 VQA 分数为 Direct 75.0 / ViCrop 79.5 / Random Crop 75.2；小样本增益的置信区间跨 0，不代表已获得稳定提升。

运行使用 `requirements-smoke.txt` 的独立环境，并按 upstream.lock.json 拉取官方源码到 external/mllms_know。先用 `scripts/verify_cached_model.py <model-path>` 验证模型，使用 `scripts/make_synthetic.py` 生成测试图，再运行：

```bash
CUDA_VISIBLE_DEVICES=<available-gpu> python scripts/smoke.py \
  --questions data/synthetic/questions.jsonl --model <model-path> \
  --upstream external/mllms_know --output outputs/<new-run-id>
python scripts/evaluate_smoke.py --predictions outputs/<new-run-id>/predictions.jsonl \
  --labels data/synthetic/ground_truth.jsonl --output outputs/<new-run-id>/scores.json
python -m unittest discover -s tests -v
```

输出目录必须不存在，以免覆盖旧实验。正式推理使用 Linux Landlock 包装器，标签由独立评分进程读取：

```bash
CUDA_VISIBLE_DEVICES=<available-gpu> HF_HUB_OFFLINE=1 python scripts/run_isolated.py \
  --questions <questions.jsonl> --model <model-path> --upstream external/mllms_know \
  --output outputs/<fresh-run-id> --deny-probe <ground_truth.jsonl> \
  --deny-probe <original-annotated-data.json>
```

包装器要求 Landlock ABI≥3；不支持时拒绝执行。实际服务器 ABI=6，三类标签读取探测被内核拒绝，完整 100 条推理通过。依赖和模型只读；仅允许本次输出、临时目录、设备与本进程 CUDA 线程目录写入。这是文件访问隔离，未声称全系统安全沙箱。

独立标准评分需要 `external/m4c_evaluators.py`（[MMF 参考实现](https://raw.githubusercontent.com/facebookresearch/mmf/main/mmf/utils/m4c_evaluators.py)，保留其许可证）；脚本严格校验参考代码 SHA256：

```bash
python scripts/evaluate_textvqa.py --predictions outputs/<run-id>/predictions.jsonl \
  --labels <ground_truth.jsonl> --reference external/m4c_evaluators.py \
  --upstream external/mllms_know --output outputs/<run-id>/official_scores.json
```

每次工程修复与研究改动分别提交；运行以独立 run_id 保存配置、代码与模型 revision、样本清单哈希、完整输出和失败项。没有真实运行不得登记成绩。测试标签不得参与定位、调参或停止决策。
