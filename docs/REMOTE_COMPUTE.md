# 远程计算接入

2026-12-15 实测。已找到 MMCOT 实际工作区；桌面同名目录只是空 Git 仓库。私有连接细节保存在本地忽略目录 `.local/`。

复用 MMCOT 共用接入设施：本机 loopback → SSH 跳板机 → 内网服务器 SSH。脚本以隐藏窗口后台启动 SSH，带 keepalive 与 ExitOnForwardFailure，未修改全局配置或密钥。旧连接入口失败，重建端口转发后成功；不能因单一入口失败判定全部资源不可达。

现已连通计算服务器，8×NVIDIA H200 NVL，每卡 143771 MiB。探测时 GPU 0–7 分别占用 124144、124144、51912、14378、13488、16452、132430、23302 MiB。此为瞬时状态，不是资源预留；启动前重新检查进程和显存。初次单卡，不启动官方八卡脚本，不终止现有任务，避开 GPU 6。

连接参数使用本机 `.ssh/config` 和已有身份文件；具体用户、端口和私钥路径不纳入公共仓库。

代码传输沿用 MMCOT 的 Git bundle 模式：本地提交 → `git bundle create <artifact> <branch>` → scp 经同一端口到新独立目录 → 远端 `git bundle verify` → fetch 到独立分支 → 比对 commit 与工作区 diff。大模型和数据不放入 Git，不修改 MMCOT 目录或复用旧预测冒充新实验。远端是否能直接访问 GitHub 需要单独验证。

GitHub 保存源代码、配置、审计与小型报告；原始大输出存独立运行目录，记录 SHA256 与来源。关联仓库为 `Xiaohanlu08/TraceCrop`；不要推到 MMCOT 或作者仓库。
