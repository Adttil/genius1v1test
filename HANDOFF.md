# 第二台训练机交接 · 严傀莉叶林对 Retaim v9 冰草

用户已指定暂停这台 Windows + NVIDIA 机器上的莉镜 v0，接着只训练严傀莉叶林，对手始终为冻结的 v9 冰草 4.0 改。请在本机完成交接、开始训练、确认实际步数增长，回报 v0 暂停点、新面板地址、GPU、批号和预计耗时。另一台机器负责冰草及线上挑战。此机不连接雨酱牌。

## 1. 先停 v0，保存工作目录

从现有 v0 仓库执行。按实际端口和路径调整，原交接默认 8770。先核对 GET 的 `status.station`、`status.v0_worker`、训练进程和目录。若本来就暂停或已完成，跳过暂停。若端口不同，按进程命令行和训练目录确认。不要强杀进程。若有自动恢复 v0 的任务，也需避免其在本次训练时重启。

~~~powershell
$v0 = (Get-Location).Path
$site = 'http://127.0.0.1:8770'
$s = Invoke-RestMethod "$site/api/status"
$s.status | Select-Object station, v0_worker, step, state
if ($s.status.v0_worker -and $s.status.station -and $s.can_pause) {
    Invoke-RestMethod -Method Post -Uri "$site/api/pause" -Headers @{Origin=$site; 'X-Console-Action'='1'}
}
~~~

等 `state` 变为 `paused` 或 `finished` 且训练子进程退出。核对原目录 `runs/v0/<station>/latest.pt` 已保存，记录最后批号。原面板可留在 8770。保留原工作树、未提交修改、权重及优化器文件，以便日后直接恢复。

## 2. 独立工作树与依赖

分支为 [training/lyney](https://github.com/Adttil/genius1v1test/tree/training/lyney)。已创建过此工作树则直接使用它，避免覆盖进度。下面假定在原 v0 工作目录启动。若已在新工作树，指定实际的 v0 路径，跳过重复创建。

~~~powershell
$ly = Join-Path (Split-Path -Parent $v0) 'genius1v1test-lyney'
git -C $v0 fetch https://github.com/Adttil/genius1v1test.git refs/heads/training/lyney
git -C $v0 worktree add --detach "$ly" FETCH_HEAD
Set-Location -LiteralPath $ly
$py = Join-Path $v0 '.venv\Scripts\python.exe'
& $py -B lyney_worker.py deps --from-v0 "$v0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\handoff\build-local.ps1
~~~

- 上面的 Git 命令不切换 v0 分支。需要修改代码时，可在新工作树另开本地分支。若原目录不是 Git 仓库，单独克隆 `git clone --branch training/lyney --single-branch https://github.com/Adttil/genius1v1test.git`。
- 优先复用 v0 在这台机上已有的 Python 3.13 和 PyTorch CUDA 环境。若使用了别的 Python 路径，修改 `$py`。确实缺依赖才新建 `.venv` 并按 `requirements.txt` 安装。不要更改 v0 的依赖。确认可用 CUDA、BF16 和足够磁盘空间，建议 5 GB 以上。
- `deps` 只按清单复制 SHA-256 相符的上游源码、v9 和校验数据，缺失项会下载。离线源目录不可用时可直接执行 `& $py -B lyney_worker.py deps`。不复制 v0 的 DLL 或 .rlib。
- 调用原 v0 使用的 Rust MSVC x64 和 C++ 工具链。若 rustc 不在 PATH，给上述构建脚本追加 `-Rustc '本机的rustc.exe绝对路径'`。只需构建 `arena_ice.dll`。在同一台机上已有本次训练断点时沿用原 DLL，不要重新编译。
- 每一步检查退出码，有错误先修好再继续。若需在后台运行，使用控制台自带的后台方式。

## 3. 恢复并启动

~~~powershell
& $py -B lyney_worker.py start
$ui = 'http://127.0.0.1:8776'
$s = Invoke-RestMethod "$ui/api/status"
$s.status | Select-Object step, state, specialist_deck, ice_step, opponent, ice_seat0, ice_seat1, device_name, iteration_s, eta_s
Get-Content -Encoding utf8 runs/lyney-specialist/train.log -Tail 8
~~~

`start` 首次自动下载[交接包](https://github.com/Adttil/genius1v1test/releases/download/lyney-resume-7760/lyney-7760.zip)，检查源码、牌表、v9、512 局动作回放、专项条件和模型，然后启动 [8776 控制台](http://127.0.0.1:8776/) 和训练。下载失败可通过 GitHub Release 手动下载到 `handoff/lyney-7760.zip` 再重试，SHA-256 为 `e8c5571b74f3c3ec0f8255347b73e70ce228a8ebcc78b4a722f9392de460b841`。原始训练机的本地编译 DLL 与新机可能不同，首次迁移保存两份指纹到 `transfer.json`，此后严格匹配本机指纹。仅准备而不启动时运行 `lyney_worker.py prepare`。

- 日志应先有 `Resuming 7760`、`v9 golden 16/16` 和 NVIDIA 设备名。首次加载可能需要几十秒。至少等到第 7762 批，确认 `state=running`、`specialist_deck=lyney`、`opponent=v9`、冰草两座位计数均为 64，损失有限，之后让它持续运行。若使用 `start` 启动已有断点，将从上次保存处继续。
- 暂停和继续都在 8776 面板，暂停会保存最近完成的批次。只需重开面板可用 `& $py -B v2_console.py --ice --run runs/lyney-specialist --port 8776 --background`。若本目录有自己的虚拟环境也可双击 `start_lyney_specialist.cmd`。控制台及训练进程都使用启动它的 Python。
- 故障看 `runs/lyney-specialist/train.log` 和 `console.log`。不要删除已有断点。意外退出后若训练进程已结束，按控制台提示继续。不要启动旧的 `start.cmd` 或 `v0_worker.py` 来跑本实验。

## 4. 训练、评测及交付

固定[两份牌表与角色顺序](assets/ice.toml)。起点是双向强化分支第 7760 批，独立复测执莉叶林对 v9 冰草 1263 胜 785 负，得分 61.67%。这批来自历史筛选，固定开发集为 159 胜 97 负，62.11%。两组数据分开看。

- 继续 3000 批，到 10760。继承网络、EMA、AdamW 动量、学习率和绝对批号。清空旧对手池与复习局面。每批 128 局平分先后手，PPO 只学习莉叶林的决策，每 10 批同局分叉也始终对 v9 冰草。不做模仿、自博弈或历史对手混训。
- 每 100 批双向评测，首次为 7860。主指标为执莉叶林对 v9 冰草的得分和相对 7760 同种子换座差值 `lyney_vs_start`。另一条曲线从 7860 起用冻结的 7960 冰草对 v9 莉叶林，仅用于对照。7760 处的历史点保留原双向记录。每个方向 128 个种子各打两座位，平局计半分。不要按综合得分选点，也不要将开发集最高分当成最终结论。
- `runs/lyney-specialist/` 内的 `latest.pt` 是常规断点，`best-lyney.pt` 保留含起点在内的莉叶林最佳完整断点，`candidates/<批号>.pt` 保存每次评测的双策略，`pairs` 保存逐局结果。即使之后分数下降，也保留这些文件。日常训练每 25 批另存最新断点。
- `& $py -B lyney_worker.py export` 导出开发集最佳莉叶林，可加 `--step 7860` 等指定评测批号。单侧 FP32 权重和带哈希的记录在 `exchange/lyney/`。若仍以 7760 最佳，主机已有该版本。按用户授权经独立 GitHub Release 或传文件交付新的 PT 和 JSON，勿覆盖主机产物。这个命令本身不上传。主机需在新种子上复核，再配对冰草专项结果。
