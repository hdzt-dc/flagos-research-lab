# FlagOS Research Lab · 本地预览版

在同一张 NVIDIA GPU 上，用相同输入比较 PyTorch 与 FlagGems、FlagBLAS 的算子实现。这个独立项目提供本地网页、实验脚本和结果对比，不属于 FlagOS 官方项目。

## 一个入口

使用发布的单文件压缩包时，解压到本地文件夹，双击 `FlagOS-Lab.cmd`。从本分支源码启动时双击 `FlagOS-Online.cmd`，或在 Linux 运行 `python3 -B lab.py`。网页只监听本机 127.0.0.1 的随机端口，运行中保留后台窗口。Ubuntu 不可用时，Windows Python 可打开诊断界面，但不能替代 WSL 跑算子。程序不上传记录。

1. 「实验台」选库、算子、精度和输入。先试 FlagGems → Softmax → FP32 → 1024 × 1024。自动检查不安装软件，展开可核对依赖版本。Windows 宿主盘与 WSL 虚拟文件系统单独显示；未确认宿主盘时，请先手动核对。都不是内存或显存。首次运行建议实际宿主盘预留至少 20 GiB。
2. 选择「标准环境包」或「复用并补齐」。前者使用可信的独立环境包，没有包时首次联网制作；后者读取已有 Linux Python 3.12 依赖，把缺项安装到独立目录。软件本身不含完整 GPU 环境。准备时才实际导入并验证 CUDA；确认后会下载依赖并执行第三方代码。
3. 运行后按输入查看数值校验、两种实现的耗时和加速比。在「实验记录」中复用参数后再确认运行。随附记录与本机新结果分开。复用参数不会自动恢复旧驱动或更换显卡。
4. 「更多选项」可单独准备、导出标准包，或选一个精度和规模交替对比两种模式（所选→另一种→另一种→所选）。分开看环境准备时间和算子耗时。中途失败时保留已通过的单次记录。
5. 「设备检测」的 Windows 显存往返测试需要 Windows 64 位 CPython（含 pip、venv）、NVIDIA 驱动和约 1 GiB 临时空间。两条路径各执行四次 1 MiB 校验，用后清理临时目录。该测试不是算子跑分。

## 开发检查

- `python3 -B -m unittest test_lab test_modes test_storage`、`node test_results.js`、`node test_dashboard.js`、`python3 -B lab.py --check`。前端使用最小 DOM；部分调度使用测试替身。
- Linux 下 `python3 -B lab.py --compare` 可执行完整四轮 Softmax 对照。Windows 已验证小型环境和显存读写，未验证本版 WSL 大环境完整对照。
- 更新源码后用 `python3 -B build_portable.py FlagOS-Online.cmd` 同步内嵌文件。

## 运行范围与复现

Linux x86-64 或 Windows 的 WSL2 Ubuntu，推荐 Ubuntu 22.04 或更新版本。启动面板需 Python 3.10+。安全解包需提供 tarfile.data_filter 的 Python 补丁版本。系统需可用的 NVIDIA 驱动、nvidia-smi、编译器、可用显存及足够磁盘空间。驱动 ≥570、计算能力 7.5 至 12.0、总显存 2 GiB 起是本工具初筛，不保证所有设备能运行。不自动装驱动、启用 WSL、重启或更改系统代理。WSL 内显卡不可见应先检查 Windows 驱动和子系统。首次制包无 uv 时尝试在私有目录用 venv 安装 uv，缺少 venv 时需要手动准备。在线制作可能访问 GitHub、PyPI、uv 及 PyTorch 轮子站点。

补齐默认使用 `~/flaggems-exp/.venv/bin/python`（若存在），否则使用启动面板的 Python。也可从 Linux 终端设置 `FLAGOS_LAB_PYTHON` 为可信解释器的绝对路径。补充环境读取其 site-packages，不向该解释器执行 pip 安装；这是依赖管理，不是对不可信代码的安全沙箱。标准包也包含可执行代码，只使用可信来源。系统层的 gcc、内核、驱动、WSL 和硬件不会随包转移。

- 两种模式分别存放于 `~/.flagos-lab/standard` 与 `~/.flagos-lab/repair`。准备日志、成功记录保存在 `~/.flagos-lab/runs`。本地导入其他机器的 JSON 不联网，不自动采集用户数据；导入记录由发送者声明。用「导出 JSON」分享单次成绩，不要直接上传完整缓存、运行日志或未经检查的环境包。
- 选「标准环境包」→「导出标准包」，完成后查看 `~/.flagos-lab/packs` 和界面显示的 SHA-256。接收者需在兼容的 Linux x86-64 主机把同名 tar 放在该目录，通过独立可信渠道核对摘要，在 Linux 设置 `FLAGOS_LAB_SHA256` 后运行 `python3 lab.py`，选择同一库的标准环境。已存在该环境目录时优先复用；本版不自动覆盖旧目录或同名包。打包需要额外数 GB，包内可能有本机路径信息，仅在可信范围内流转，分发前自行核对许可。归档摘要只能校验文件一致性。
- 两种模式固定 PyTorch 2.10.0+cu128、Triton 3.6.0。制包时其余传递依赖由安装器解析，两个在线构建不保证逐个包完全相同。结果只比较同条件相交的行。官方 quick 正确性测试可覆盖更多形状，正式计时只跑选中的输入。五轮交错，显示中位数比值，1× 表示持平，超过 1× 表示库实现更快。先测正确性，再看耗时。结果受缓存、供电、温度和后台负载影响，不能外推到整模型。
- FlagGems v5.4.0：Softmax 有早期本机记录。ReLU、GELU、SiLU、Sigmoid、Tanh、矩阵乘已有实验脚本和上游测试定位，尚待逐项实测。使用 PyTorch eager 基线，核对 FlagGems 分派日志、数值正确性和 Triton do_bench（预热 25 ms、测量 100 ms）。
- FlagBLAS 固定源码提交，AXPY 对照 PyTorch 原地 add_，预热 10 次，计时 31 次取中位数。SM 12.0 使用跳过 Hopper GEMM 导入的兼容副本，未改 AXPY 核心。随附历史数据与新运行分开标记。仅代表该兼容路径。
- 标准包暂未发布通用下载，平台不模拟其他 GPU，不上传用户设备或结果。上游测试和本工具实验配置不同。

## 参与改进

欢迎提交 [Issues](https://github.com/hdzt-dc/flagos-research-lab/issues) 或 Pull Request。说明设备、系统、驱动、软件版本、输入规模和现象；分享前请移除个人路径和凭据。本项目为独立研究工具。
