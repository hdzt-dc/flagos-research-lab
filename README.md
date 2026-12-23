# FlagOS Research Lab · 本地预览版

在同一张 NVIDIA GPU 上，用相同输入比较 PyTorch 与 FlagGems、FlagBLAS 的算子实现。这个独立项目提供本地网页、实验脚本和结果对比，不属于 FlagOS 官方项目。

**验证进度**　此前独立运行的 Softmax 脚本在 RTX 5060 Laptop 上产生了六组数据，见 [previous.json](previous.json)。网页启动后展示的是这份历史记录。平台的一键安装、WSL 启动至 GPU 结果保存的完整流程、FlagBLAS 实测和第二台电脑的复现仍待验证。

## 快速开始

[下载 main 分支 ZIP](https://github.com/hdzt-dc/flagos-research-lab/archive/refs/heads/main.zip)，解压后进入项目目录。首次建议选择 FlagGems / Softmax。完成后在实验记录中检查本机时间、设备和逐轮耗时，导出 JSON。另一台电脑运行相同配置后，导入这份 JSON 并选择对照记录。

Windows 用户解压后双击 Start.cmd。需要 WSL2、名为 Ubuntu 的发行版和可用的 NVIDIA 驱动。若浏览器未弹出，将终端显示的 http://127.0.0.1:端口 复制到浏览器。运行期间保留终端，实验结束后按 Ctrl+C 退出。Linux 在解压目录运行 python3 lab.py。只看历史数据可直接用 Windows Python 3.10+ 运行 python lab.py。

## 首次运行

- 推荐 Ubuntu 22.04 或更新版本，需 Python 3.10+、python3-venv、C/C++ 编译工具、可用的 NVIDIA 驱动和网络。已有 uv 可直接使用。无 uv 时尝试在 ~/.flagos-lab/bootstrap 安装。安装和缓存可能占用十几 GB 空间。虚拟环境隔离 Python 包，无法隔离不可信代码。仅在信任上游时运行。
- 选择实验和设备，点击运行。默认优先选择通过初筛且总显存最大的卡。仅提供 Linux x86_64、计算能力 7.5 至 12.0、驱动主版本至少 570、总显存至少 2048 MiB 的 CUDA 12.8 候选配置。这是本工具的保守筛选，实际以运行结果为准。空闲显存不足时请关闭其他 GPU 程序。未接入其他后端。
- Softmax 优先复用 ~/flaggems-exp/.venv 和对应源码，检查版本后测试，不向该环境安装包。新环境独立安装在 ~/.flagos-lab。安装需要能访问 GitHub、PyPI 和 PyTorch 轮子站点。失败时查看 ~/.flagos-lab/runs/ 下对应时间的 run.log。
- 首页随附此前 RTX 5060 Laptop 的六行历史数据。新实验通过后自动出现本机记录。如未完成，只看日志，不计入成功结果。导入的 JSON 只在本页保存，刷新后需重新导入。导出包含设备、软件版本和测量数据，不包含设备 UUID 或运行日志。没有自动上传。

## 实验口径

Softmax 复用既有脚本，官方 quick 测试后检查实际分发标志与 torch.testing.assert_close。种子 42，最后一维，Triton do_bench 预热 25 ms、测量 100 ms，五轮交替取各自中位数后相除。

AXPY 使用固定 FlagBLAS 源码提交 33195309435dbf73933c4f25553a5c498c2e4629。连续向量，步长 1。单次 CUDA Event 计时前重置 y，预热 10 次，取 31 次中位数，五轮交替。小向量可能受调用开销影响。基线为 PyTorch 原地 add_，没有直接比较 cuBLAS。

不同设备可交换 JSON。对比菜单按算子、版本、计时参数、精度和形状匹配。还需检查驱动、电源模式、温度与后台负载。导入数据未经独立验证。结果只代表单算子。此版本没有实机验证全新环境安装及 AXPY 路径。

## 自检

运行 `python3 test_lab.py` 检查硬件筛选、只读模式、HTTP 接口及互斥。运行调度测试使用替身，不会下载或运行 GPU 任务。安装 Node.js 后可用 `node test_results.js` 检查导入和对比逻辑。

## 参与改进

可通过 [Issues](https://github.com/hdzt-dc/flagos-research-lab/issues) 反馈复现情况，或 Fork 后提交 Pull Request。请说明 GPU、驱动、软件版本、输入规模及实际现象，分享日志前先移除个人路径和凭据。

实验调度见 [lab.py](lab.py)，计时与正确性检查见 [softmax.py](softmax.py) 和 [axpy.py](axpy.py)。修改计时方法时请同步更改记录中的实验标识，避免将不同条件下的结果合并对比。

本项目采用 [MIT License](LICENSE)。运行时下载的上游项目遵循各自许可证。
