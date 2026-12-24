# FlagOS Research Lab · 本地预览版

在同一张 NVIDIA GPU 上，用相同输入比较 PyTorch 与 FlagGems、FlagBLAS 的算子实现。这个独立项目提供本地网页、实验脚本和结果对比，不属于 FlagOS 官方项目。

## 两种环境模式 · 预览版

下载本分支 ZIP，**完整解压**。Windows 双击 `FlagOS-Online.cmd`（网页运行时请保持窗口开启）。Linux 进入目录运行 `python3 -B lab.py`。网页监听本机 127.0.0.1 的随机端口，不上传实验记录。若 Ubuntu 启动失败但 Windows 已有 Python，可进入诊断界面。没有 GPU 时仍能看随附记录。

1. 选 FlagGems → Softmax → FP32 → 1024 × 1024。选择「仅检测」，查看缺失项，不安装软件。
2. **标准环境包**：有可信包就校验并离线展开，直接使用其中的独立 Python、PyTorch、Triton 和算子库。没有包时会在确认后首次联网制作，不借用原 Python 的第三方包。之后可复用、导出。这个源码 ZIP 不含完整 CUDA 环境，也没有发布预制的 Linux GPU 大包。
3. **检测并补齐**：读取已有 Linux Python 3.12 的包，在平台的独立 venv 写入补充项。没有合适的 Python 时选标准模式；原解释器及原包须保持可用。已装但版本不满足的依赖可能下载新版本，安装器还会解析间接依赖。只读检测是版本初筛，点击「准备并验证」才实际导入库、分配 CUDA 张量并核对结果。
4. 可单独运行；指定一个精度和一个输入规模后，点击「两种模式对比」。按所选→另一种→另一种→所选交替执行四轮。**准备时间与 GPU 单算子计时分开记录。** 冷启动、制包、解包、补装、缓存启动不能当成同一指标。同一张卡、相同算子和规模才能作直接对照。若中途失败，只保留通过的单次记录，不宣布四轮完成。

## 本机测试

- `Check-GPU.cmd`：Windows 常规 64 位 CPython（建议 3.12+，含 pip、venv、DLLs 及标准库），NVIDIA 驱动与约 1 GiB 临时磁盘空间。将最小 Python 和测试模块打包再解包，另一边从已有 Python 识别并安装一个缺失的本地测试轮子；两边对 1 MiB 数据逐字节验证显存往返，各执行 4 次。临时目录用后删除。仅验证两条准备路径和 CUDA 驱动，不是深度学习跑分；不测下载速度、Triton 编译或整模型。
- `Compare-Softmax.cmd`：Windows 已配置 WSL2 Ubuntu 时可双击。确认后执行上述四轮 Softmax，对照基线 torch.nn.functional.softmax，FP32、1024 × 1024。会联网并执行固定上游代码，首次可能下载数 GB，建议至少预留 20 GiB；使用已有环境时先确认其可信。不修改系统驱动、不要求以管理员身份运行。任一环境验证失败则终止。也可在 Linux 用 `python3 -B lab.py --compare`。
- 开发自检：`python3 -B -m unittest test_lab test_modes`、`node test_results.js`、`node test_dashboard.js`、`python3 -B lab.py --check`。测试覆盖请求校验、单一输入选择、计划、归档校验、锁、交替调度与历史记录。部分调度使用测试替身；前端为最小 DOM 测试，不是浏览器 GPU 实测。
- 已在 Windows 验证小型离线包、补充目录和 CUDA 显存往返。尚未在新版本中验证 Linux 大环境的制作、跨机解包或两种模式的完整 GPU 对照。发现问题请保留日志，不应用历史记录代替新结果。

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
