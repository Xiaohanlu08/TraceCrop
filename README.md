# TraceCrop

Traceable Visual Evidence Cropping：可追溯视觉证据裁剪与 Training-Free 视觉推理研究。

以 ViCrop 为基线，先验证真实性、复现性和数据隔离，再研究多层注意力融合。名称为本项目工作名称，不代表已完成创新或名称唯一性检索。

第一阶段仅使用 Qwen2.5-VL-3B-Instruct / Relative Attention，不训练模型。原始代码置于被忽略的 `external/mllms_know`，固定版本见 `upstream.lock.json`，不重新分发作者修改版 Transformers。

阅读 [复现记录](REPRODUCTION.md)、[审计报告](AUDIT_REPORT.md)、[远程资源流程](docs/REMOTE_COMPUTE.md)、[迭代记录](CHANGELOG.md)。

已实际完成 Qwen2.5-VL-3B 单图、20 条真实图像 Direct/ViCrop/Random Crop 对照和合成黑图测试，见 [运行报告](reports/SMOKE_REPORT.md)。这些是工程 smoke，尚非标准 TextVQA 成绩。

运行使用 `requirements-smoke.txt` 的独立环境，并按 upstream.lock.json 拉取官方源码到 external/mllms_know。先用 `scripts/verify_cached_model.py <model-path>` 验证模型，使用 `scripts/make_synthetic.py` 生成测试图，再运行：

```bash
CUDA_VISIBLE_DEVICES=<available-gpu> python scripts/smoke.py \
  --questions data/synthetic/questions.jsonl --model <model-path> \
  --upstream external/mllms_know --output outputs/<new-run-id>
python scripts/evaluate_smoke.py --predictions outputs/<new-run-id>/predictions.jsonl \
  --labels data/synthetic/ground_truth.jsonl --output outputs/<new-run-id>/scores.json
python -m unittest discover -s tests -v
```

输出目录必须不存在，以免覆盖旧实验。标签文件只由独立评分命令读取；OS 级权限隔离仍待实现。

每次工程修复与研究改动分别提交；运行以独立 run_id 保存配置、代码与模型 revision、样本清单哈希、完整输出和失败项。没有真实运行不得登记成绩。测试标签不得参与定位、调参或停止决策。
