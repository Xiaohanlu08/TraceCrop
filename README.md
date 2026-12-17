# TraceCrop

Traceable Visual Evidence Cropping：可追溯视觉证据裁剪与 Training-Free 视觉推理研究。

以 ViCrop 为基线，先验证真实性、复现性和数据隔离，再研究固定整图分辨率下的视觉证据定位、组织与验证。名称为本项目工作名称，不代表已完成创新或名称唯一性检索。

第一阶段仅使用 Qwen2.5-VL-3B-Instruct / Relative Attention，不训练模型。原始代码置于被忽略的 `external/mllms_know`，固定版本见 `upstream.lock.json`，不重新分发作者修改版 Transformers。

阅读 [复现记录](REPRODUCTION.md)、[审计报告](AUDIT_REPORT.md)、[远程资源流程](docs/REMOTE_COMPUTE.md)、[迭代记录](CHANGELOG.md)。

最新 [真实接入与两轮开发消融](reports/UNIVERSAL_IMPLEMENTATION_RESULTS.md)：已接入Qwen真实attention@V前，完成81+501题的八组组件与五组多层/视觉质量对照。第一版完整ABC74.57与原始持平；第二版完整74.81对原始74.57，探索区间包含零，未超过简单质量增强或只扩层。两版完整审计通过；尚未建立稳定收益，不宣传有效创新或SOTA。

当前主线 [通用三阶段视觉引导](reports/UNIVERSAL_THREE_STAGE_DESIGN.md)：按用户新要求，统一采用软背景/干扰抑制→问题文字增强→固定视觉图传播，不按题型切换推理规则。CPU原型已进一步接入真实decoder并完成开发消融，详见上文最新报告。第三模块无可学习参数，保留training-free约束。下文按任务分别处理的建议为此前讨论历史，不是当前主线。

最新 [三agent交叉评审与强方法比较](reports/MULTI_AGENT_RESEARCH_REVIEW.md)：独立审阅理论、原文强方法及本项目失败后，再交叉反驳。优先级改为证据候选覆盖与布局保真，先复现HiDe/组织强对照并做定位×组织消融；假设引导探索居次，复杂critic暂缓。1001题事后诊断776题答案一致、171题候选全零，不能靠固定库重排修复；没有新的GPU成绩或创新成立声明。

新增 [理论驱动的研究分析](reports/THEORY_DRIVEN_RESEARCH.md)：从贝叶斯决策、信息交互、匹配干预与鲁棒风险四个角度推导方法改动；核查FOVEA、Eyegent等直接先例，明确适用假设。可执行反例验证贪心选区、熵下降与局部反事实的局限；尚未实现新的VLM方法或取得新的准确率结果。

最新 [固定分辨率视觉证据 V7/V8](reports/NATIVE_EVIDENCE_RESULTS.md)：已实现21种方法，开发81+501题后冻结候选，在新图片1001题上确认。原始ViCrop 73.23，简单置信度选择74.65，跨视图共同评分74.12，加入自适应反事实修正73.90；两种复杂候选均未超过简单选择，五个主要比较区间均包含零。保持原始整图像素和最终读图预算，但额外验证明显增加推理计算量；不将模块组合宣称为已成立创新或SOTA。后文V4属于历史工程探索，不作为当前方法创新主线。

新增 [V6区域级多约束实验](reports/REGION_V6_RESULTS.md)：实际实现“问题相关性＋跨层区域共识＋位置扰动稳定性”，与V4保持相同分辨率、裁剪尺寸和视觉预算，并完成81及501开发题的六组消融。501开发：V4 **78.86**，完整多约束 **78.38**，差值−0.48pp、探索区间[−2.32,+1.45]；新方案改变459/501个裁剪框，但尚未证明优于V4。31项测试通过，完整正负结果留档，不将增加约束数量视为创新证据。

新增 [四数据集冻结测试](reports/MULTIBENCH_V1_RESULTS.md)：DocVQA 200条、ChartQA 200条、完整V*Bench 191题、完整HR-Bench 4K 800条（200题四轮选项置换）。V4相对原始ViCrop分别提高 **16.70 / 6.00 / 7.85 / 10.25 pp**；除V*Bench外，八比较校正区间均高于零。但四组均未证明超过同预算整图对照，V5边缘支持也无稳定收益，不升级为默认方案。DocVQA/ChartQA为抽样，MC使用确定性字母解析；不宣称排行榜SOTA。五种方法统一64输出token，不能与此前20-token TextVQA结果合并。

最新 [1001 条独立冻结验证](reports/FINAL_VALIDATION1001.md)：原始 ViCrop **77.05**，缓存预算方案 **80.33（+3.28 pp；校正后区间 [+0.82,+5.74]）**，简单全图预算 **80.68**。此前独立 501 条同一方案为 +4.93 pp。提升得到两轮支持，但缓存方案更慢，且未超过简单全图对照，裁剪定位收益尚未证明；完整负结果保留在 [迭代结果](reports/ITERATION_RESULTS.md)。

此前 [自适应选层与视觉支持消融](reports/RELIABILITY_V5_RESULTS.md)：501 条开发上，自适应融合未超过原始22层；单层软视觉支持的初步开发收益未在后续四域测试得到确认，仅保留为 [实验配置](configs/support22_experimental.json)。该分支不将多层融合或软视觉先验宣称为原创。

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
