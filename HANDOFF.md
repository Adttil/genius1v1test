# 莉镜 v0 续训交接

请接手这台 Windows + NVIDIA 训练机，检查环境、恢复训练、验证仪表盘的暂停与继续，向用户报告实际进度和地址。本机分工是观察原版 v0 后续增长，v1 和 v2 在别的机器独立研究。

## 环境与启动

仓库 [Adttil/genius1v1test](https://github.com/Adttil/genius1v1test/tree/training/v0) 的分支为 **training/v0**。请在新目录接手。README 中的普通启动脚本用于早期实验，本次入口为 v0_worker.py。

验证环境为 Windows x64、支持 CUDA 和 BF16 的 NVIDIA 显卡、Python 3.13.15、Rust 1.101.0 MSVC x64、Visual Studio C++ x64 工具及 Windows SDK。PyTorch 2.9.1+cu128、NumPy 2.5.2 和 safetensors 0.8.0 见 requirements.txt。各台机器分别下载依赖并编译。若 rustc 不在 PATH，可给构建脚本传 -Rustc 和绝对路径。

~~~powershell
git clone --branch training/v0 https://github.com/Adttil/genius1v1test.git
Set-Location genius1v1test
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py tools/fetch_sources.py
& $py tools/fetch_baselines.py --versions 9
.\handoff\build-local.ps1
~~~

从 [v0-resume-15000](https://github.com/Adttil/genius1v1test/releases/tag/v0-resume-15000) 下载 **[v0-15000.pt](https://github.com/Adttil/genius1v1test/releases/download/v0-resume-15000/v0-15000.pt)** 到 handoff/v0-15000.pt。SHA-256 为 `7b5e7fd4f352aea48cd01dcd17b40439efd96430fcb14d6f446e98b85d53e0f2`，程序也会校验。程序会从原件复制，保留本地基线。每台机器选唯一站名，以下示例为 gpu-b。

~~~powershell
& $py v0_worker.py smoke
& $py v0_worker.py prepare --station gpu-b --until 30000
& $py v0_worker.py serve --station gpu-b --port 8770
~~~

- smoke 在临时目录跑两小批训练及换座评测。prepare 建独立副本，重复执行保留现有进度。30000 是可调整的累计批数上限。
- 请将 serve 作为本机后台服务启动，地址 <http://127.0.0.1:8770/>。初始状态暂停，由接手会话启动“继续”。也可确认 GET /api/status 中 status.station 和 can_resume 后向 /api/resume 发送同源 POST，带 Origin 和 X-Console-Action 为 1 的请求头。
- 首次训练日志应出现 resume 15000，初次对冻结 v0 得分约为 50%。确认步数增加。暂停时等状态变为 paused 后再关闭或备份。重启只需重开 serve 和继续。暂停或跑满后可用 `v0_worker.py extend --station gpu-b --until 45000` 提高上限，再继续。
- 本机完整断点在 `runs/v0/gpu-b/latest.pt`。切勿用推理用的 EMA 文件替代。故障查看同目录 train.log。每 10 批定期存档，主动暂停保留完整批次。

## 配方和协作

固定 GI 7.3 莉邪内战，牌表 assets/linnea.toml。恢复两组网络、EMA 及两组 AdamW 状态。每批 128 局，自博弈和对固定 Retaim v9 各半，对 v9 批次保留 KL 权重 0.08。策略学习率保持 1.8e-5。旧自动早停和旧终评已关闭。第一轮先保留此配方，算法调整另开实验。

每 100 批和末批对固定 v9 和原版 v0 第 15000 批 EMA 各测 128 个开局，换座共 256 局。仪表盘显示续训趋势，正式结论需新开局换座复测。README 的第 2600 批、原正式复核的第 14000 批和本次 15000 批是不同权重。

- 各自的代码改动用独立分支，如 work/gpu-b。每 1000 批和末批自动导出 `exchange/v0/gpu-b/ema-批号.pt` 和同名 JSON，包含模型、来源、哈希与评测。用 tools/check_weights.py 加 PT 路径验证。
- 每天可选择一份导出，经用户授权用独立 Release 如 v0-gpu-b-00016000 传递 PT 和 JSON，注明代码提交及实验变化。训练断点、依赖和日志留本机。不覆盖已有 Release，不自动合并权重。
- 交换后先用于交叉评测。v1/v2 的零外部数据主线不使用 v0 参与训练。关注人类反馈的逆风异常，原因尚未确认，不硬编码特定牌的奖惩。
