# TraceCrop 源码审计（初审）

审计固定版本见 upstream.lock.json。结论来自静态阅读，不是运行结果。

## 已确认

- `qwen2_5_methods.py`：ATT_LAYER=22，最后输入位置对视觉 token 的注意力，head 平均；`att / general_att` 无 epsilon 或非有限值检测。图像网格除以硬编码 2 后 reshape；视觉边界 token ID 从 tokenizer 获取。
- `run.py::vicrop_qa`：Qwen 分支忽略 method_name，无论方法名均调用 relative attention；仅产生一个 Crop；原图与 Crop 共同回答。图像 token 统计硬编码 151655。
- `run.py::main`：加载含标签的完整记录，随后将预测写回同一对象。已阅读的 Qwen 推理函数只接收图像、问题和模型参数，未见直接读取 labels；整个进程能访问标签，因此没有形成操作系统层面的隔离，不能宣称通过泄露审计。
- `run_all.sh`：8 个进程使用相同默认 save_path，输出名不含 chunk；`run.py` 读取旧结果、拼接、覆盖写入。存在丢失更新、重复和半写入风险，无安全断点机制。
- `utils.py`：注意力图→多尺度窗口和相邻峰值差→原图坐标→裁剪；窗口块数经 int 后可能为零，缺少正宽高和有限值断言，极端长宽比需要实际测试。
- `get_score.py`：TextVQA 使用规范化后 `100*min(0.3*matches,1)`。需与独立标准 VQA leave-one-out 实现逐样本对照；不要静默修改原始报告规则。
- `info.py`：Qwen 模型为目标 3B，数据路径为相对 data 目录。模型加载未锁定 Hugging Face revision。

## 调用关系

main → 模型/Processor 与完整数据加载 → 分片 → vicrop_qa → 问题/通用描述各一次注意力 forward → 相除并 reshape → bbox_from_att_image_adaptive → crop → 原图 Direct 生成 / 双图生成 → 预测与标签混存 → get_score 离线评分。

## 尚未验证

修改版 Transformers 的逐模块差异；大规模 NaN/Inf 发生率；多图 token 空间映射完整性；反事实/选项置换消融仍未验证。现有证据不构成造假指控。

## 运行验证（2026-12-15）

- 作者 Qwen notebook 指定 transformers==4.50.0、eager；附带 fork 的版本是 4.47.0.dev0，不包含 Qwen2.5-VL。实际 Qwen 运行遵照 notebook，保留该依赖不一致事实。
- 官方模型缓存权重/关键配置与 tokenizer 哈希验证通过，36 层，ATT_LAYER=22 可用。
- 原始 BBox 函数的 5 组尺寸探测中，20×4000、4000×20、100000×100 实际产生 invalid scalar divide 警告；输出框本次仍合法，不能误称框已越界。原始函数未被修改。
- 26 条主配置样本（三组合成/20 条真实/三组黑图）均生成有限的二维 attention 和合法非空 Crop。全部输出无重复或遗漏；随机裁剪宽高与对应原始框匹配，最终视觉 token 一致。
- 新推理入口严格接收 sample_id、image_path、question 三字段。已有真实数据中的 answer、bboxs、round1/round2 等字段未被传入。评分独立进程在预测文件固定后执行，并记录预测 SHA256。
- 早期 smoke 只证明检查过的数据流未读取标签；随后 100 条官方标注重跑启用 Landlock 文件白名单，进程内打开分离标签、官方完整标注、旧带答案数据均实际返回 PermissionError。完整重跑成功且与首轮输出/注意力逐条一致。它验证这些文件的读取隔离，不宣称所有泄露途径或完整可信性审计均已排除。
- 黑图全部输出虚构的 12345，三组对照均 0/3 正确。说明输出依赖图像内容并存在无视觉证据时的猜测；单项消融不能证明无泄露或因果有效性。
- 三个评分完整性测试通过：完整数据正确计数、重复 ID 拒绝、缺失 ID 拒绝。后续官方标注 100 条使用独立 MMF TextVQAAccuracyEvaluator，300 个样本/方法分数与作者 get_score.py 逐一一致。早期诊断精确匹配成绩与标准 soft VQA 分数分别保存，未混用。

先保留原始 Baseline。工程修复在独立模块提交：严格方法分派、只含问题的输入和标签权限隔离、每分片独立原子落盘及确定性完整合并。真实复现通过后才能开展多层融合。
