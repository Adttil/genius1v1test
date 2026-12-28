# 七圣固定对阵的长考方案

> 这是立项前的研究笔记。正式实验使用独立策略和信念网络，冻结 v9 残差模型的建议未采纳。训练与实测以 [项目说明](README.md) 和控制台为准。

2026-12-28 核查。以下是公开结果与拟议实验，未在本机复跑对局。

**建议先冻结 v9，在同等耗时下比较原生搜索和受限的根节点策略更新。** 固定双方牌表可以减少对手牌组的不确定性。把新增预算优先花在有分歧的关键回合，先测收益，再决定是否值得训练新网络。

## 哪些结果可以借鉴

| 方法 | 实验能说明什么 | 可获取的材料 |
|---|---|---|
| Ataraxos | [Nature 斗地主实验](https://www.nature.com/articles/s41586-026-11036-y)在 10,000 组相同发牌换角对局中，搜索对同网络无搜索的角色平均得分为 +0.107 ± 0.012（标准误，单位为分）。[FTT 预印本附录 D.2](https://arxiv.org/html/2611.35759v1#A4.SS2)换用固定的 FTT 对手，名义预算每步 200 条模拟，开搜索追回 0.042 ± 0.018 分，仍落后 0.194 分。两组数字不能换算为七圣胜率。 | [斗地主官方仓库](https://github.com/AtaraxosAI/doudizhu)有训练、信念模型、搜索和评测代码。未在仓库或 Release 看到论文用的策略与信念权重对。另有 [Stratego 权重](https://github.com/AtaraxosAI/stratego/tree/master/pretrained/final_run)，抽查行棋权重可读。 |
| ReBeL | [论文](https://proceedings.neurips.cc/paper/2020/file/c61f571dbd2fb949d3fe5ae1608dd48b-Paper.pdf)在公共信念状态上求解子博弈，要维护双方可能私牌的分布并学习相应价值。固定牌表仍有大量手牌、骰子组合，直接移植成本高。 | [官方代码和下载脚本](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/scripts/eval_all.py#L32-L39)只覆盖吹牛骰。抽查两份价值网络权重能读取，德扑版未发布。 |
| Student of Games | [原论文与补充材料](https://www.science.org/doi/10.1126/sciadv.adg3256)结合增量扩树、反事实遗憾最小化和分信息集的价值预测。对 Slumbot 的成绩是整体系统对战，无法分离额外搜索的贡献。 | 原作者公开了伪代码，未找到官方完整实现或权重。[第三方扑克实现](https://github.com/moscars/student-of-games)适合研究小博弈。 |
| 测试时继续训练 | [2026 年预印本 §5.2](https://arxiv.org/html/2608.30635v1#S5.SS2)中，强基线在 Leduc、Goofspiel 上用有限预算重新求解，部分策略反而更易被利用。 | 查到实验和伪代码，未找到配套官方仓库。暂缓局中更新网络参数。 |

斗地主仓库还实现了 [local-subgame](https://github.com/AtaraxosAI/doudizhu/blob/acdcf199cf422e2b683cb22142b8e7cb33b14460/kagami/search/local_subgame.py)。未找到它与上述单步更新在同预算下的公开强度对照，不能把单步更新的成绩算给它。

## 建议的最小实验

1. **先测原生搜索。** [v9.0.0](https://github.com/piovium/retaim-invokation/blob/v9.0.0/crates/retaim-search/src/search_nn.rs#L4-L14)已有斩杀搜索、隐信息粒子和逐轮淘汰，另有[按粒子间分差调整预算的开关](https://github.com/piovium/retaim-invokation/blob/v9.0.0/crates/retaim-search/src/search_nn.rs#L507-L531)。以同一权重无搜索为对照。试比较 4 个隐情样本 × 32 次与 8 × 16 次，再择优加倍。乘积只代表名义预算，记录实际推理数和每步耗时中位数、P95、超时率。[上游对照](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/EMPIRICAL_LEDGER.md#L11-L12)来自 v5/v6，[v9 发布成绩](https://github.com/piovium/retaim-invokation/releases/tag/weights/v9.0-gi7.3-bw-d384-l8-final-2157m)比较的是 v9 和 v7，都不能代替本次消融。
2. **按信息集模拟。** 仅在规则公开双方牌表时固定 30 张牌的构成。根据公开出牌、检索、生成、弃牌和已知骰子约束抽样，保留重复牌数量，重新模拟未知手牌、牌序与未来随机事件。模拟双方各自只看自己的可见信息。改变真实隐藏牌、保持观察与搜索种子不变，根策略也应不变。每个候选共用同一批可能局面，先跨样本汇总各动作得分，再选动作，避免假设自己能分辨隐藏局面。
3. **限制改招幅度。** 参考[斗地主更新公式](https://github.com/AtaraxosAI/doudizhu/blob/acdcf199cf422e2b683cb22142b8e7cb33b14460/kagami/search/update_equivalent.py#L151-L174)，在根节点用冻结策略模拟双方后续行动，以根方视角取终局得分或截断的公开价值。试验温度 1 下的 `πβ(a) ∝ π₀(a) exp(β Q̄(a))`。保留基线首选，未搜索动作沿用原概率，候选组内分配原总概率。用二分缩小 β，使全分布 `KL(πβ || π₀)` 落在预设上限内。先试 0、0.02、0.1 nat。此约束不能保证不被利用，最终取最大概率时还要另报改招率。前两名接近时用新样本复核相对基线的配对分差，证据不足或超时就回退。阈值是待测设定。
4. **锁定评测。** 固定牌表、规则、对手权重和搜索配置。每个种子让新旧策略在相同座位、相同发牌下分别对战同一对手，再换先后手重复。若研究双边表现，再交换两套牌的归属。分开调参和最终种子。胜记 1、平记 0.5、负记 0，以整组种子为单位对新旧得分差做配对 bootstrap，报告 95% 区间及分先后手结果。再换一名未调参对手复测。区间跨零就保留基线，不把同局动作当独立样本。
