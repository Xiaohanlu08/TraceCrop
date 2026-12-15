# TraceCrop 复现记录

日期：2026-12-15（Asia/Shanghai）。状态：环境与源码初审完成，模型推理尚未运行。

- 新工作区最初为空 Git 仓库，无 commit、remote 和已有代码；未覆盖用户修改。
- 官方源码已克隆并 detached 固定至 `a64c5d5a0ece793a2f7dc96e926d283a199033c1`。
- 本机默认 Python 3.6.6，PATH 未发现 nvidia-smi 和 gh；不将此当作无物理 GPU 的证明。
- 已通过 MMCOT 共用 SSH 转发连接 计算服务器，GPU 见远程流程。
- 远端 vcot：Python 3.10.21，torch 2.7.1+cu128，torch CUDA 12.8，Transformers 4.54.0，路径 `<user-home>/miniconda3/envs/vcot/lib/python3.10/site-packages/transformers/__init__.py`。
- 远端 covt_h200：Python 3.10.20，torch 2.5.1+cu124，torch CUDA 12.4，Transformers 4.50.1，路径 `<user-home>/miniconda3/envs/covt_h200/lib/python3.10/site-packages/transformers/__init__.py`。
- 以上是已有环境观察，均未证明等价于作者修改版。没有升级、覆盖已有环境。
- `/home/hys` 最大深度 5 的目录搜索未找到目标 3B 模型，不能排除其他挂载点缓存。

待办：核实模型缓存和 revision、作者 Transformers 差异与许可证；创建独立环境；记录 Processor、视觉 token 和随机种子；单图 → 10–20 样本 → 固定 100–500 样本。保存真实 attention.npy、BBox、Crop、输入与完整输出，随后运行同预算 Random Crop。

当前没有 Attention Map、模型答案、对照实验成绩或准确率。模型依赖和数据尚未准备完成，不能宣称 Baseline 已复现。
