# FlagOS Research Lab 开发说明

解压整个文件夹，在本地磁盘上双击 FlagOS-Lab.cmd。开发版直接读取 src 中的代码。assets 中的算子源码包用于已有环境功能。

## 打包

在 src 下运行 `python -B build_portable.py --update-source` 更新并校验 `assets/developer-source.zip`，再运行 `python -B build_portable.py ../../release.zip` 创建完整发行包。目标 ZIP 必须在项目外且不存在。 Git 工作区按索引中的 src 文件清单读取当前文件内容，新增文件先 git add。无 Git 的发行目录请使用干净的 src 副本，脚本收录其中除 __pycache__ 外的所有文件。内外源码不一致时停止打包。

## 复核

在 src 下运行 python -B -m unittest discover -v 和四个 node test_*.js 脚本（分别运行）。文件系统相关测试在 Linux 上复测。测试替身不代表真实 GPU 运行。

在 1680×1003 浏览器视口查看四页，检查一级导航数量、标题和按钮溢出、实验选择器、初始空结果以及设备卡的位置。进入 docs 核对不适用状态，进入 FlagAttention 核对未接入状态，再查看已接入的仓库。核对 README 证据、提交和缓存日期。新提交或断网不得继承旧的验证状态。

在支持的 GPU 上用同一提交和 FP32、1048576 个元素分别测试 AXPY 原版与兼容副本，核对各自的 failure.json、preparation.json 或 result.json、run.log、实际加载路径和补丁证据。不要把预检通过计作实验通过。

## 这版的入口与自动更新

完整解压后运行 FlagOS-Lab.cmd。查看随包记录不要求 GitHub 帐号或令牌。
主服务启动后自动核对 flagos-ai 的公开仓库。“FlagOS 仓库”展示组织名单。实验台仅展示已接入的 FlagGems 和 FlagBLAS。深度扫描范围由 discovery.DEEP 控制。
浏览器前台每分钟读取本机状态，到期后服务自动检查组织名单（约 15 分钟）。打开过期目录时会核对文件树（10 分钟内合并重复请求）。网络失败保留最近快照，额度不足优先等 GitHub 响应头指定的恢复时间。
仓库名单时间和每个库的索引时间分开。变化和新仓库分批处理，索引只读取元数据；候选来自文件名和目录规则，无法等同于可执行实验。归档库保留浏览入口。
随包名单是打包前的历史快照。FlagGems 随附索引已与上游默认分支和对应 Git 树核对。其他目录沿用旧记录并展示各自时间。未启动本机服务时 preview.html 仅供离线浏览。
开发版缓存位于用户目录的 .flagos-lab-dev，原版仍可单独使用。Windows 和 Ubuntu 为两个本机服务，启动 Ubuntu 时读取较新的索引。

## Windows 使用

- 已有 Windows Python 3.10+ 时，浏览器连接 127.0.0.1 随机端口。终端保留运行，关闭终端可结束该服务。Windows 和 Ubuntu 分别使用各自用户目录下的 .flagos-lab-dev 保存记录。原版目录不会自动迁移。
- 没有可用的 Windows Python 时，离线页面 preview.html 展示仓库目录、部分配置和随附历史结果。它不进行在线更新。
- GPU 实验需要单独确认启动。当前支持 Program Files 下已安装 WSL 的 Ubuntu（WSL 2，发行版名 Ubuntu），并要求 Ubuntu 内已有 Python 3.10+。调用可能触发 Windows 更新。需要确认系统提示时请看终端。网络代理可能影响同步。
- 开发包默认不沿用旧环境目录，首次准备实验可能需要下载。实验前请看环境检查。浏览无需安装 CUDA 依赖。

## 目录时间

GitHub 限额不足时保留本机目录。大目录按 SHA 逐层拆分，请求预算耗尽、截断、传输失败时不发布残缺目录。
已发现仅表示找到文件，可配置表示已有实验方法，环境预检查不证明能运行。已验证要求有对应提交的本地成功记录，具体输入和设备见结果页。

## 复测记录（旧版历史证据，不代表当前版本）

- 使用已有 GPU 环境独立运行计时脚本，未进行端到端环境重建。Softmax FP32 128 × 256 一组通过。AXPY 原副本导入失败，报 dgemm_hopper。工作区临时副本应用 compat.py 后 FP32 32768 一组通过。AXPY 文件 SHA-256 为 7352e32aaaca38168ee702c3274877d29953f71baca34da426db2730a27102ed，补丁前后一致。源码目录来自旧调研副本，本次没有验证它与上游提交完全一致。
- 正常在线任务执行上游提交；旧兼容逻辑用于固定环境路径。随附旧数据只作示例。
- 真实大库 FlagGems-Experimental 仍需在 GitHub 额度恢复后重新验证，未标记成功。没有无 WSL 的干净 Windows 实机测试。
- 在 src 下运行 python -B lab.py --check 检查本机接口。运行 python -B -m unittest discover 及 node test_registry.js 检查回归。打包见上文。
