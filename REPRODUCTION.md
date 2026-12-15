# TraceCrop 复现记录

日期：2026-12-15（Asia/Shanghai）。状态：Qwen 单图推理、三组最小对照与黑图消融已实际完成；标准 Benchmark 复现尚未完成。

- 新工作区最初为空 Git 仓库，无 commit、remote 和已有代码；未覆盖用户修改。
- 官方源码已克隆并 detached 固定至 `a64c5d5a0ece793a2f7dc96e926d283a199033c1`。
- 本机默认 Python 3.6.6，PATH 未发现 nvidia-smi 和 gh；不将此当作无物理 GPU 的证明。
- 已通过 MMCOT 共用 SSH 转发连接 计算服务器，GPU 见远程流程。
- 远端 vcot：Python 3.10.21，torch 2.7.1+cu128，torch CUDA 12.8，Transformers 4.54.0，路径 `<user-home>/miniconda3/envs/vcot/lib/python3.10/site-packages/transformers/__init__.py`。
- 远端 covt_h200：Python 3.10.20，torch 2.5.1+cu124，torch CUDA 12.4，Transformers 4.50.1，路径 `<user-home>/miniconda3/envs/covt_h200/lib/python3.10/site-packages/transformers/__init__.py`。
- 以上是已有环境观察，均未证明等价于作者修改版。没有升级、覆盖已有环境。
- 后续在 MMCOT 挂载盘深层缓存找到完整 3B 模型。两片权重 SHA256、9 个配置/tokenizer 文件 Git blob 哈希均与官方 revision 对应。见 reports/verified_model.json。停止了本任务启动的重复下载，未修改既有缓存。

实际运行环境：独立 venv（继承 vcot 的系统包），Python 3.10.21 / torch 2.7.1+cu128 / torchvision 0.22.1+cu128 / Transformers 4.50.0 / scipy 1.13.1 / scikit-image 0.25.2。具体依赖见 requirements-smoke.txt。完整 pip freeze 留存在私有本地记录。未修改任何原环境。

作者 Qwen notebook 明确安装 4.50.0 并设置 eager；仓库附带的 Transformers 是 4.47.0.dev0，缺少 Qwen2.5-VL 模块。因此 Qwen 采用 notebook 指定版本，不宣称其与附带 fork 等价。fork 内含 Apache-2.0 LICENSE，顶层未发现 LICENSE，本项目不重新分发作者源码。

模型共 36 层，原始 ATT_LAYER=22 合法。最大像素 256×28×28，BF16，max_new_tokens=20，do_sample=False，seed=42。未改动上游 qwen2_5_methods.py / utils.py，哈希记录在每次 manifest 中；原算法 attention 比值未加 epsilon。Processor 在 4.50.0 采用默认 slow 实现。已有 generation_config 的 temperature 在 greedy 模式被忽略，警告保留在日志。

实际完成：3 条新生成合成图、20 条固定 adapted TextVQA val、3 条同问题黑图。全部无失败，全部保存 attention.npy、真实 Crop、随机 Crop、BBox、原始答案、Processor 和环境 manifest。ViCrop / Random Crop 最终视觉 Token 数量逐样本一致；ViCrop 额外定位开销另计，并非累计计算预算完全匹配。

首轮 4.54.0 fast-processor 合成图运行也保留在服务器，仅作兼容性探索，不与 4.50.0 主结果混合。

结果与开销见 [SMOKE_REPORT.md](reports/SMOKE_REPORT.md)。当前只完成工程 smoke；待办包括独立官方 TextVQA 样本/10 人答案与标准评分、100–500 固定样本、OS 级标签不可访问约束、反事实 Crop 与其他可信性测试、并发分片/安全断点。上述门槛通过前不实现研究创新。

