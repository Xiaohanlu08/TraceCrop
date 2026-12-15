# ViCrop 复现、可信性审计及 Training-Free 视觉思维链改进项目

## 1. 项目背景

本项目研究多模态大语言模型中的视觉思维链（Visual Chain-of-Thought）与细粒度视觉感知。

此前已经复现过 VisReason，但在其实际流程中发现了可信性问题。因此，本项目必须优先保证实验真实性、可复现性、数据隔离和结果可验证性，不能仅依据原作者报告的指标判断方法有效。

当前选定 ViCrop 作为主要 Baseline。研究目标不是重新训练大模型，而是在跑通原始方法后，通过小规模、模块化的代码修改，研究 Training-Free 的视觉推理增强方法。

## 2. 论文与项目资源

论文：MLLMs Know Where to Look: Training-free Perception of Small Visual Details with Multimodal LLMs

会议：ICLR 2025

论文原文：
https://arxiv.org/pdf/2502.17422

官方 GitHub：
https://github.com/saccharomycetes/mllms_know

GitHub Issues：
https://github.com/saccharomycetes/mllms_know/issues

首选基础模型：
https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct

官方项目支持 LLaVA、InstructBLIP 和 Qwen2.5-VL。

本项目第一阶段仅使用 Qwen2.5-VL-3B-Instruct 和 Relative Attention 方法，不同时开发多个模型架构。

## 3. ViCrop 的核心原理

论文的核心发现是：MLLM 即使不能正确回答细粒度视觉问题，其内部注意力仍可能定位到问题相关的视觉区域。

ViCrop 利用模型自身的视觉注意力或者梯度信息，从原始图像中选择关键区域进行裁剪，再将全局图像和局部图像共同输入模型。

整体过程如下：

1. 输入原始图像 I 和问题 q。
2. 构造通用图像描述问题 q_general。
3. 分别计算两种问题对应的视觉注意力。
4. 对两种注意力进行相除，得到 Relative Attention Map。
5. 通过多尺度滑动窗口搜索关键区域 Bounding Box。
6. 从原始高分辨率图像中裁剪局部区域。
7. 将原始图像、局部图像和问题共同输入模型。
8. 生成最终答案。

原始方法使用 Relative Attention、Gradient-Weighted Attention 和 Input Gradient 三种技术路线。

当前重点复现 Relative Attention，不需要反向传播，不需要 SFT、LoRA 或 RL。

## 4. 官方代码结构及重点文件

- `run.py`：整体推理入口，核心函数为 `vicrop_qa()`。
- `qwen2_5_methods.py`：Qwen 模型的 Relative Attention 实现，核心函数为 `rel_attention_qwen2_5()`。
- `utils.py`：图像预处理、视觉网格、Bounding Box 选择、裁剪等辅助函数。
- `get_score.py`：各个 Benchmark 的评分方法。
- `info.py`：模型和数据集路径配置。
- `run_all.sh`：多 GPU 并行运行脚本。
- `transformers/`：官方仓库附带的修改版 Transformers。
- `quick_start.ipynb`：快速推理示例。
- `qwen2_5_implementation.ipynb`：Qwen2.5-VL 的具体实现示例。

首先实际阅读这些文件，不要假设 README 与代码完全一致。

## 5. 已有源码审查发现

以下内容来自此前对官方源码的静态检查，需要在当前本地 Git Commit 上重新核实。

### 5.1 固定注意力层

`qwen2_5_methods.py` 中存在：

`ATT_LAYER = 22`

当前方法使用指定 Transformer 层中，最后一个输入位置对视觉 Token 的 Attention，并在 Attention Head 维度取平均值。

这是后续进行多层融合和动态层选择的主要切入点。

需要检查基础模型实际层数，不能直接假设不同模型尺寸具有相同数量的 Transformer Layer。

### 5.2 Relative Attention 数值稳定性

原始代码采用：

`att_map = att / general_att`

需要检测分母接近零时是否产生异常值、NaN、Inf 或不合理的注意力峰值。

改进版本可以考虑 epsilon、clamp、对数比值等方式，但原始 Baseline 必须保留，不能直接覆盖原算法。

### 5.3 单次视觉观察

Qwen 路径目前只生成一个 Bounding Box，并将原图和一个 Crop 共同用于最终回答。

这是从单次视觉证据增强扩展为多步视觉思维链的主要研究空间。

### 5.4 method 参数实际行为

检查 `run.py` 的 Qwen 分支是否忽略 `method_name`，导致不同方法名称实际上执行了同一个 Relative Attention 算法。

对于尚未实现的算法，应该显式拒绝或报错，禁止静默执行其他算法却使用不同实验名称。

### 5.5 模型与视觉 Token 硬编码

检查 Attention Layer、视觉 Token ID、空间合并比例、image_grid_thw、视觉 Token 数量和 Attention Map reshape 是否存在硬编码。

应从模型配置和 Processor 中动态获取相应信息，并添加维度断言。

需要验证高分辨率、宽图、长图、极小图像等情况下 Bounding Box 是否准确。

### 5.6 数据泄露与答案隔离

原始程序读取完整数据记录，记录中可能包含 labels 等 Ground Truth 字段。

虽然此前检查的主要 Qwen 推理函数没有发现直接读取正确答案，但项目仍必须进行独立数据流审计。

推理模块不得访问正确答案、真实 Bounding Box、人工推理链、评分结果或其他 Oracle 信息。

TextVQA 的 Ground Truth Bounding Box 数据仅能用于离线分析和评测，禁止用于正常 ROI 选择。

### 5.7 多进程结果写入

检查 `run_all.sh` 中多个 GPU 进程是否同时向同一个 JSON 文件写入。

原始 `run.py` 还可能将已有结果与新结果直接拼接。

需要实现独立分片、原子写入、确定性合并、ID 去重、完整性校验及安全的断点续跑。

### 5.8 Transformers 依赖

官方仓库使用修改版 Transformers。

必须首先确认实际导入的 Transformers 文件路径、版本和 Git Commit，检查作者修改的模块是否影响 Attention、模型生成、输入处理或评测。

不要直接升级到最新 Transformers 后假设结果等价。

记录许可证情况，未经确认不要对外重新分发修改版代码。

## 6. 开发原则

- 保留原始官方代码和 Git Commit。
- 所有创新在独立分支或独立模块中实现。
- 不改变基础模型权重。
- 第一阶段禁止任何 SFT、LoRA、GRPO 或其他训练。
- 优先使用本地开源模型，不依赖闭源 LLM API。
- 禁止硬编码答案、伪造结果、复用旧实验结果冒充新实验。
- 禁止使用测试集真实标签决定 Attention Layer、裁剪区域、停止策略或任何推理超参数。
- 禁止只保留表现好的测试样本。
- 所有实验必须保存完整原始输出。
- 工程修复与研究创新必须分别记录。
- 没有实际运行的实验不得填写虚构的准确率。
- 遇到硬件、网络、模型下载或依赖问题时，明确报告阻塞原因。

## 7. 第一阶段：环境和原始 Baseline 复现

首先检查当前工作目录、已有代码、GPU、CUDA、Python、PyTorch 和模型缓存情况。

如果已经存在 ViCrop 仓库，不要重新下载或覆盖用户已有修改。

记录：

- Git Commit Hash。
- Python 版本。
- PyTorch 版本。
- Transformers 版本及实际导入路径。
- CUDA 版本。
- GPU 型号及显存。
- 模型名称及 Hugging Face Revision。
- Processor 配置。
- 图像分辨率及视觉 Token 上限。
- 推理参数和随机种子。

官方推荐命令为：

`bash run_all.sh textvqa qwen2_5 rel_att`

但初次测试不要直接运行八卡脚本。

单卡运行入口可参考：

`CUDA_VISIBLE_DEVICES=0 python run.py --model qwen2_5 --task textvqa --method rel_att --total_chunks 1 --chunk_id 0 --save_path ./outputs/baseline`

具体参数以当前源码为准。

首先完成单图 Demo，再完成 10～20 条样本测试，然后进行 100～500 条固定样本的初步评测。

在完成 Baseline 复现之前，不要实现复杂的研究创新。

## 8. 第二阶段：可信性审计

构建独立的推理和评测数据流。

建议数据结构：

- `questions.jsonl`：仅包含 sample_id、image_path、question，必要时包含 options。
- `ground_truth.jsonl`：仅包含 sample_id 和 labels。
- `predictions.jsonl`：保存模型原始输出和实验信息。
- `traces/`：保存 Attention Map、BBox、Crop 和推理过程。

推理进程不能访问 Ground Truth 文件。

评分进程只能在预测结果固定后读取 Ground Truth。

必须完成以下验证：

1. Answer Leakage Test：检查模型输入和工具调用是否包含真实答案。
2. Synthetic Image Test：构造模型训练完成之后生成的随机数字、文字、颜色和小物体图像。
3. Blank Image Test：用空白或黑色图像替换真实图像。
4. Random Crop Test：用随机裁剪区域替换 ViCrop 选择的区域。
5. Counterfactual Crop Test：用具有相同尺寸但无关的图像区域替换真实 Crop。
6. Option Permutation Test：对多选题随机打乱选项并重新映射正确答案。
7. Independent Scoring Test：编写独立评分程序，与官方 get_score.py 对照。
8. Sample Integrity Test：检查输出数量、唯一 ID、重复样本和漏掉的样本。

注意：某项消融实验表现异常不自动等于造假，必须结合实际数据流和代码分析。

## 9. 第三阶段：建立公平的对照实验

至少建立以下实验组：

A. Direct：原始全局图像直接回答。

B. Original ViCrop：原始 Relative Attention 和单次裁剪。

C. Random Crop：相同数量、尺寸和处理预算的随机裁剪。

D. High-Resolution Direct：提高全局图像分辨率，使视觉 Token 预算尽量与 ViCrop 匹配。

E. Center Crop：使用中心裁剪，排除额外图像输入本身带来的收益。

各实验组必须使用相同基础模型、问题、样本、答案格式及评分规则。

同时记录最终上下文中的视觉 Token 数量，以及整个推理过程中累计处理的视觉 Token 数量。

不能仅比较 Accuracy 而忽略推理开销。

## 10. 第四阶段：候选改进方法

暂定项目名称 Adaptive ViCrop。

以下是候选研究假设，不是已经证明有效或具备原创性的结论。

### Innovation A：Multi-Layer Relative Attention Fusion

原始方法固定使用第 22 层 Attention。

首先提取多个不同深度的 Relative Attention Map，并验证各层定位能力。

可以从实际模型层数的 50%、60%、70%、80% 深度附近选择候选层。

实现以下对照：

- 固定原始层。
- 单层扫描。
- 多层平均融合。
- 多层中位数融合。
- 基于注意力集中程度的动态融合。

对各层 Attention Map 进行合理归一化后再进行融合，避免不同层的数值尺度直接影响结果。

仅使用独立开发集选择层数或超参数，禁止在最终测试集上选择最佳层后报告同一测试成绩。

### Innovation B：Question-Aware Adaptive Layer Selection

研究不同问题类型是否需要不同深度的视觉注意力。

重点关注 OCR、颜色、细粒度物体识别、计数、空间关系及属性比较。

候选方法可以利用注意力熵、峰值集中程度、跨层一致性等不依赖真实答案的信号。

需要比较动态层选择与固定层、多层平均融合的区别。

动态选择的额外开销也必须记录。

### Innovation C：Multi-Region Visual Evidence Acquisition

原始 ViCrop 主要选择一个视觉区域。

对于物体比较、计数和空间关系问题，单个 Crop 可能无法覆盖所有必要证据。

候选改进：

- 从 Attention Map 提取 Top-K 候选区域。
- 使用 IoU 或 NMS 抑制重复区域。
- 保留全局图像作为空间上下文。
- 支持 1、2、3 个 Crop 的消融实验。
- 限制总视觉 Token 预算。

必须与相同预算的随机多区域裁剪进行对照。

### Innovation D：Adaptive Iterative Visual Chain-of-Thought

这是长期核心研究方向。

在第一轮定位和裁剪之后，根据当前视觉证据重新评估模型是否需要继续观察。

流程：

1. Global Observation。
2. Relative Attention Localization。
3. Evidence Cropping。
4. Evidence Integration。
5. Uncertainty / Evidence Sufficiency Estimation。
6. Stop 或继续获取新的视觉证据。
7. Final Answer。

初始实验限制最多 2～3 次视觉观察，避免无约束循环。

每一轮记录：

- Attention Map。
- 新区域 Bounding Box。
- 已访问区域。
- 新旧区域 IoU。
- 当前答案预测。
- 不确定性。
- 累计视觉 Token 数量。
- 累计推理时间。
- 停止原因。

第二轮 Attention 必须正确区分全局图像和历史局部图像中的视觉 Token，并确保局部坐标能够正确映射回原始图像。

不允许直接将原有单图 Attention reshape 逻辑套到多图输入。

### Innovation E：Evidence Gain-Guided Stopping

尝试根据观察新区域前后的答案分布变化，估计证据增益。

对于多选题，可以使用候选答案序列的条件对数似然构建归一化分布。

定义候选信号：

Evidence Gain = Previous Entropy - Current Entropy。

注意：

熵下降仅意味着模型更加确定，不代表答案一定正确。

需要结合答案分布变化、视觉区域覆盖率、反事实 Crop 实验和搜索成本开展研究。

开放式 VQA 的序列置信度更加复杂，不能直接把多选题的候选答案概率方法照搬过去。

## 11. 推荐实验数据集

第一阶段：

- TextVQA：细粒度文字识别。
- V* Bench：高分辨率视觉搜索。

第二阶段：

- DocVQA：文档视觉理解。
- GQA：空间关系及组合推理。

后续根据改进方向增加 HR-Bench 等数据集。

所有开发集与最终测试集必须明确划分。

评分应采用数据集官方或公认标准，例如 TextVQA 的 VQA Accuracy、DocVQA 的 ANLS。

禁止随意修改答案匹配规则以提高指标。

## 12. 推荐工程结构

保留原始仓库，在其基础上新增独立研究模块：

`adaptive_vicrop/attention.py`：注意力提取、归一化、多层融合。

`adaptive_vicrop/localization.py`：BBox 选择和候选区域搜索。

`adaptive_vicrop/evidence.py`：视觉证据记录、去重和融合。

`adaptive_vicrop/controller.py`：多轮视觉观察和停止策略。

`adaptive_vicrop/inference.py`：独立推理入口。

`adaptive_vicrop/evaluate.py`：独立评分程序。

`configs/`：实验参数。

`tests/`：单元测试及可信性测试。

`outputs/`：按 run_id 隔离的实验输出。

`reports/`：复现记录、源码审计及实验报告。

不要为了满足目录结构而提前实现无用模块，应随着研究进度逐步增加。

## 13. 实验指标

每组实验至少记录：

- Accuracy / VQA Score / ANLS。
- 相对于 Direct Baseline 的增益。
- 相对于 Original ViCrop 的增益。
- 平均 Crop 次数。
- 平均模型 Forward 次数。
- 累计视觉 Token 数量。
- 平均推理延迟。
- 峰值显存。
- 实际评测样本数量。
- 推理失败数量。

存在真实 Bounding Box 的数据集，可以额外记录 IoU、Evidence Recall，但真实框只能用于评测。

建议报告配对 Bootstrap 置信区间，并分析 Correct-to-Wrong 和 Wrong-to-Correct 样本。

## 14. 单元测试要求

至少验证：

- Attention Map 的维度正确。
- Relative Attention 不产生 NaN 或 Inf。
- Bounding Box 不越界。
- Bounding Box 宽高大于零。
- 极端长宽比图像能够正确裁剪。
- 视觉 Token 与图像区域正确对应。
- 多图输入不会混淆视觉 Token。
- Ground Truth 不进入推理函数。
- 并发运行不会覆盖结果。
- 合并结果没有重复或遗漏。
- 最大观察次数和视觉 Token 预算严格生效。

## 15. 必须提前阅读的后续研究

FOCUS：
https://arxiv.org/abs/2506.21710

ZoomEye：
https://arxiv.org/abs/2411.16044

LookZoom：
https://arxiv.org/abs/2610.32664

Not All in One View：
https://arxiv.org/abs/2612.15776

这些工作涉及视觉定位效率、多步视觉探索、有限视觉 Token 预算以及多区域证据融合。

不能直接宣称多层 Attention、多区域裁剪或迭代搜索本身具有原创性。

应当结合上述工作和实际错误案例确定最终创新点。

## 16. 当前执行任务

请首先完成以下工作，不要直接跳到复杂创新实现：

1. 检查当前工作目录和已有 ViCrop 项目。
2. 检查实际软硬件环境和模型缓存。
3. 阅读官方核心源码，整理完整数据流和调用关系。
4. 核实本文档列出的潜在工程问题。
5. 审计 Ground Truth 是否可能进入模型推理。
6. 保留官方 Baseline，建立独立实验分支。
7. 尝试运行 Qwen2.5-VL-3B 单图推理。
8. 保存真实 Attention Map、Bounding Box、Crop 和模型输出。
9. 完成最小规模的 Direct、ViCrop、Random Crop 对照实验。
10. 输出 REPRODUCTION.md 和 AUDIT_REPORT.md。

报告必须明确区分已确认事实、潜在问题、已经实际完成的实验和仍未完成的任务。

在 Baseline 可信性和运行稳定性得到验证之后，再优先实现 Multi-Layer Relative Attention Fusion。

本项目的第一原则是研究真实性，第二原则是可复现性，第三原则才是性能提升。
