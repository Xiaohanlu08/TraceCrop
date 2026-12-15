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

修改版 Transformers 的差异、许可证和实际 attention 后端；3B 层数；NaN/Inf 发生频率；BBox 极端输入；多图 token 对应；独立评分；合成/空白/随机/反事实/选项置换消融均未运行。现有证据不构成造假指控。

先保留原始 Baseline。工程修复在独立模块提交：严格方法分派、只含问题的输入和标签权限隔离、每分片独立原子落盘及确定性完整合并。真实复现通过后才能开展多层融合。
