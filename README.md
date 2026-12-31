# 莉叶林专项 · 对 Retaim v9 冰草

当前分支为 `training/lyney`。请先读 **[第二台训练机交接说明](HANDOFF.md)**，从第 7760 批恢复，控制台使用 8776 端口。[训练断点](https://github.com/Adttil/genius1v1test/releases/tag/lyney-resume-7760) · [固定牌表](assets/ice.toml)

以下内容保留主分支早期镜像实验的说明。新专项的安装、启动、评测和权重回传均按上方交接说明执行。

## 七圣召唤 · 莉邪 1v1

用一副固定明牌表做镜像对局，研究两个问题。只练这一组对局的小模型，能否打赢通用的 Retaim v9？给同一个模型更多时间推演，能否进一步提高胜率？

**第 2,600 批的直接决策模型对 v9 取得 1,175 胜、873 负，得分率 57.37%。** 共 1,024 组独立开局，每组交换座位打两局。按种子计算的 95% 区间为 55.44% 至 59.30%。本次实验还无法确认长考有额外收益。

[下载最佳权重 · 13.2 MiB](https://raw.githubusercontent.com/Adttil/genius1v1test/main/weights/linnea-2600.pt) · [完整报告](results/main/summary.md) · [逐局数据](results/main/matches/) · [网络、训练与推理图](diagrams/architecture.md) · [固定牌表](assets/linnea.toml)

## 如何理解成绩

双方都用 GI 7.3 的莉邪牌组（Mavuika / Illuga / Linnea），知道双方初始牌表。模型只看到行动方可见的局面。对手用 [Retaim v9 发布权重](https://github.com/piovium/retaim-invokation/releases/tag/weights/v9.0-gi7.3-bw-d384-l8-final-2157m) 选概率最高的合法动作，未加入线上服务的搜索或战术规则。这个专用模型在训练时学习过 v9，也直接和它交过手。结果仅适用于这组对阵，不能单独证明架构更强，或推断其他牌组、人类对战和暗牌表表现。

| 独立样本 | 直接决策 | 短考 | 长考 |
|---|---:|---:|---:|
| 初测，1,024 局 | 58.20% | 未测 | 未测 |
| 复核，1,024 局 | 56.54% | 57.62% | 57.62% |

复核时三种策略使用相同开局。长考比直接决策高 1.07 个百分点，配对差的 95% 区间为 −0.32 至 +2.47 个百分点。短考和长考总分相同，逐局结果有差异。两种搜索分别花了约 2.52 倍和 4.57 倍的批量对局时间。

## 先验证结果和权重

先 [下载源码与权重](https://github.com/Adttil/genius1v1test/archive/refs/heads/main.zip) 并解压，或使用 git clone。进入仓库根目录。第一条命令只需 Python 3.11 或更新版本，从逐局记录重新算分、检查配对统计和权重 SHA-256。第二条需要安装 PyTorch，在 CPU 上用合成输入测试两张网络。两条命令都可以离线运行。

~~~sh
python tools/verify_results.py
python tools/check_weights.py
~~~

[weights/linnea-2600.pt](weights/linnea-2600.pt) 是首轮 3,000 批训练中按固定开发集入选的推理快照。它包括批号、策略与价值网络的指数滑动平均权重和同批信念网络权重。续训的优化器和训练状态独立保存在本地。

~~~python
import torch
from network import Mirror
from belief import Belief

state = torch.load("weights/linnea-2600.pt", map_location="cpu", weights_only=True)
policy, belief = Mirror().eval(), Belief().eval()
policy.load_state_dict(state["actor"])
belief.load_state_dict(state["belief"])
~~~

权重 SHA-256 为 `4450961a0b01ffe860061f250b2d62bb54ec47f6089e002d8552cbb7e1ab2ff4`。

## 模型与训练

![模型结构及各节点的参数量](diagrams/network.png)

| 项目 | 本轮配置 |
|---|---|
| [策略与价值](network.py) | 独立随机初始化，2,546,076 参数，5 层、宽度 192、4 个注意力头。将局面压成 48 个位置，保留最近 14 条历史，用共享手牌头和目标匹配打分 |
| [隐藏信息](belief.py) | 910,952 参数，独立自回归网络，给定公开长度依次预测对手 10 个手牌槽和 16 个排序骰子槽。训练目标来自模拟器，决策时仅用观察预测 |
| [训练](learn.py) | 3,000 批，每批 128 局。前 960 批由 v9 产生轨迹，价值目标混合教师预测与真实胜负。随后 2,040 批按 1 比 1 交替进行 PPO 自博弈及对固定 v9，后者保留弱 KL 约束。每批策略训练两遍、信念训练一遍 |
| 计算 | RTX 5060 Laptop 8 GB，训练使用 BF16、CUDA 图、融合 AdamW。正式根策略和对手评估走 FP32，模拟分支用 BF16。训练期间模型常驻 GPU，Rust 在 CPU 并行维护多个局面 |
| [搜索](search.py) | 每局至多尝试 3 个普通行动节点。最高两项对数概率相差小于 0.68 时比较。短考使用 6 个假想局面、深度 6，长考 24 个、深度 14，深度按动作数计算。每对动作共用假想局面及随机流。用截断价值或实际得分评估，候选分布 KL 上限 0.065，设置改招门槛 |
| 局限 | 在 [Rust 重建](src/latent.rs) 中，隐藏附着、生成牌和库存补齐采用近似规则，无法保证每条假设历史均可达。假设与可见编码或合法动作冲突时，回退到直接决策。改招门槛是启发式，长考需要实测 |

[训练曲线](results/main/trend.png) · [蒸馏后的进步](results/diagnostics/README.md) · [为什么训练得分和开发集不同步](results/diagnostics/policy-gap.md) · [开发集记录](results/main/development.json)

## 重新对战

本项目的原生模拟器和训练控制台在 Windows x64 上运行。实验使用 Python 3.13、PyTorch 2.9.1、Rust 1.101.0 的 MSVC 工具链、Visual Studio C++ 工具和 Windows SDK。构建时使用 x64 Developer PowerShell，确保 rustc 在 PATH 中。可选安装 LLVM 的 lld-link。仅验证权重和统计时无须构建模拟器。

~~~powershell
py -3.13 -m venv .venv
$py = ".venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py tools/fetch_sources.py
& $py tools/fetch_baselines.py --versions 9
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\build.ps1 -Rebuild
& $py tools/match_v9.py --device cpu --pairs 2
~~~

构建示例仅对启动的 PowerShell 子进程设置脚本执行策略，不改变系统设置。下载脚本按固定版本恢复上游源码、表格、基线权重和校验样例，校验 SHA-256。来源和本地适配见 [第三方说明](THIRD_PARTY.md)。单次小样本命令仅验证完整对局能否跑通。以下命令分别重跑直接决策的两组开局、复核组短考和复核组长考，均不读取旧对局缓存。

~~~powershell
& $py tools/match_v9.py --device cuda --pairs 512
& $py tools/match_v9.py --device cuda --split confirm --pairs 512 --mode short
& $py tools/match_v9.py --device cuda --split confirm --pairs 512 --mode long
~~~

同样的种子与座位便于配对。硬件、浮点运算、批大小或软件版本的变化都可能影响选招，随后整局轨迹也可能变化。

也可用以下命令检查采样、统计、可见性及续训逻辑。统计测试中一项早期对照需要外部对局日志，缺少时会跳过。正式发布的 2,048 局可直接用上文的 verify_results.py 复算。

~~~powershell
& $py tests/test_belief.py
& $py tests/test_stats.py
& $py tests/visibility.py
& $py tests/test_extension.py
~~~

## 自己训练

完整训练需要支持 BF16 的 NVIDIA GPU。本机实验使用 RTX 5060 Laptop 8 GB。先获取全部基线，供必要时回退评测 v7 和 v6。短流程测试保存在 runs/cpu，正式训练写入 runs/main。仓库里的 results 只保存历史数据。

~~~powershell
& $py tools/fetch_baselines.py
& $py train.py --cpu --pilot
& $py run.py
~~~

- 访问 [本机控制台](http://127.0.0.1:8765/) 查看指标和暂停训练。关闭网页后训练继续。暂停会保存最近完整批次，释放训练进程占用的显存。重启后可双击 start.cmd 打开控制台再继续。
- 每 10 批及验证前后保存。训练结束后自动在新开局上评测。每 200 批和蒸馏结束时检查 128 对固定开发集种子。控制台绿线是最近 100 个对战批的探索得分，蓝线是固定开发集上的直接决策得分。
- 完成首轮后，关闭原控制台服务，再使用同一虚拟环境运行 `& $py extension.py` 和 `& $py run.py` 可从自己的完整快照续训至最多 15,000 批。续训独立保存在 runs/extended，使用额外的 512 对固定开局选权重，连续四段的平均提升较小时可提前结束。详细规则见 [extension.py](extension.py)。首轮发布权重没有优化器状态。
- 自动模型审阅默认关闭。仅当根目录存在本地的 `.enable-review` 文件时，[watch.py](watch.py) 才会随正式训练启动，使用已登录的 Codex CLI 将指标摘要发送给模型审阅，消耗账号额度。训练、早停与评测独立运行。

## 代码入口

- [策略与价值](network.py)、[隐藏信息预测](belief.py)、[PPO 与蒸馏](learn.py)、[训练流程](train.py)
- [原生模拟器桥接](src/arena.rs)、[假想局面重建](src/latent.rs)、[搜索](search.py)、[评测](evaluate.py)、[统计](stats.py)
- [设计前的 Retaim 调研](retaim-history.md)和[长考方案笔记](search-research.md)保留了早期假设，实际采用的方案以代码和正式报告为准。

## 许可与致谢

本项目的代码与发布的自训练权重采用 [AGPL-3.0-or-later](LICENSE)。感谢 [Piovium Labs 的 Retaim Invokation](https://github.com/piovium/retaim-invokation) 和 [七圣召唤模拟器](https://github.com/piovium/genius-invokation)。基线权重、第三方源码与游戏内容的归属见 [第三方说明](THIRD_PARTY.md)。
