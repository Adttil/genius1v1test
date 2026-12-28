# Retaim 历史实验与莉邪 1v1

> 这是立项前的研究笔记。正式实验使用独立策略和信念网络，冻结 v9 残差模型的建议未采纳。训练与实测以 [项目说明](README.md) 和控制台为准。

截至 2026-12-28，核对到 [`5d396b6`](https://github.com/piovium/retaim-invokation/commit/5d396b679b691091a8c0f1e7ec15f6548d34c7c2)。下列成绩来自维护者公开记录，未在本机复跑。**建议先分开测试两种改动，一是冻结 v9 后训练小型策略残差网络，二是在首发及首轮战斗做局部搜索。** 未查到两者在固定莉邪镜像对 greedy v9 上的直接胜率证据。

## 哪些尝试过

| 方向 | 公开结果与适用边界 |
| --- | --- |
| 专精训练 | [v4.1 莉邪 1vN](https://github.com/piovium/retaim-invokation/issues/4#issuecomment-7908458263) 的 100% 是对深度 2 搜索的评测。[通用模型热启动、KL 约束、历史对手池和 25% 镜像](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/ROADMAP_ARCHIVE.md#L189-L192) 是后续规划。[v9 第二阶段](https://github.com/piovium/retaim-invokation/issues/4#issuecomment-8114673913) 强化实战牌池训练 600 次更新，较第一阶段在 `live_meta` 胜 280 负 232，约 +32.7 Elo，95% 区间 [+11.0, +54.6]。牌池和训练进度同时改变，无法单独归功于镜像自博弈。 |
| 固定对手 | [从 v6 热启动打冻结 v7](https://github.com/piovium/retaim-invokation/issues/8#issuecomment-8013026068)，200 次更新后，混合牌池胜率 47.46%，虽校准误差从 0.0426 降到 0.0068，仍未达到项目 58% 的采用门槛。这里起点、牌池和对手都与莉邪镜像不同。 |
| 策略残差 | [v7 提案](https://github.com/piovium/retaim-invokation/issues/6#issuecomment-7963666077) 想用资源估值修正策略，[检查点审计](https://github.com/piovium/retaim-invokation/issues/7#issuecomment-8005105802) 发现该头梯度为零。另一个被弃用的 [BlockAttnRes](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/EMPIRICAL_LEDGER.md#L26) 是网络层间连接，因显存和吞吐开销出局。两者均不能判断冻结 v9 后直接修正动作分数的效果。 |
| 辅助学习与蒸馏 | [实验台账](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/EMPIRICAL_LEDGER.md#L7-L20) 报告特权价值网络、延迟终局监督等组合有收益，PPO 阶段随机遮掉实体 ID 会扰动概率比。[旧版搜索蒸馏](https://github.com/piovium/retaim-invokation/issues/8#issuecomment-8039421636) 受未访问动作估值、单点目标及动作掩码影响，增强锚定仍未解决。[v9 再试](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/EMPIRICAL_LEDGER.md#L28) 设定 8 个假想局面，每个模拟 32 次，第二代原始权重 −13.6 Elo，滑动平均权重 −0.9，近似 KL 升至 0.0265，提前停止。 |

## 冻结 v9 时要改什么

- **初始化与对手。** [`--init-from`](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/train.py#L3057-L3144) 热启动后仍会更新学习方参数。[`--frozen-opp`](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/train.py#L3493-L3507) 固定对手权重，双方依然[用 Gumbel 噪声采样](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/train.py#L3612-L3631)。要针对 greedy v9，训练时只把对手改成合法动作取最大值，学习方保留采样。用官方 [v9 课程](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/crates/retaim-env/src/vec_env.rs#L636-L659) 做精确镜像时，sharp 池仅放目标牌表，设 `--v9-slice-probs 1,0,0,0 --v9-sharp-mirror-prob 1`，避免随机换 2–4 张牌。
- **策略约束。** 全量固定对手时，[学习方掩码 lm 有效，自博弈掩码 sp 为零](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/train.py#L4132-L4143)。[R-NaD 损失](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/train.py#L2540-L2555) 和[奖励修正](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/train.py#L4666-L4709) 均跳过这部分对局。[PPG 锚点](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/train.py#L5163-L5170) 每次从 PPO 更新后的策略取得。[IMEX-RNaD、PEG 和 AA 的组合](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/EMPIRICAL_LEDGER.md#L16-L18) 曾回退 118.4 Elo，作者归因于 KL 项与 PPO 梯度冲突，单独锚定的效果仍须验证。建议在学习方合法动作上另加 `β KL(πθ ‖ π9)`，与 PPO 采样旧策略的概率比分开记录，比较无约束和弱约束两组。
- **8 GB 显存下的起点。** 冻结一份 v9 并关闭梯度，复用其特征和[合法动作对数概率](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/model_v9.py#L1310-L1324)。小网络输出 `δ`，末层置零，令 `πθ ∝ π9 × exp(δ)`，先检查训练前动作与 v9 一致，首次反传后末层有梯度。策略和价值头合计控制在 1,000 万可训练参数内，分小批实测峰值显存。价值辅助先用终局结果，按座位分别检查。[议题 #22](https://github.com/piovium/retaim-invokation/issues/22) 记录了开局辅助样本偏向座位 0、玛薇卡特殊能量语义遗漏等问题，[新版预设](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/retaim_train/train.py#L1163-L1198) 才开启多项训练修正。

## 长考应花在哪里

[v6 对照](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/ROADMAP_ARCHIVE.md#L239-L244) 中，单步战术规则对原策略 64 胜 64 负，多步搜索对加规则策略 41 胜 23 负。扩大重骰预设的 556 次决策平均收益仅 0.00043。[换牌专项](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/ROADMAP_ARCHIVE.md#L384-L385) 因开局 ΔQ 仅 0.0020 被放弃。[现行搜索](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/crates/retaim-search/src/search_nn.rs#L6834-L6872) 已把换牌与重骰候选分别限制为最多 4 和 6 个。这些均为跨牌组结果，值得单测莉邪的首发与首轮关键行动。

[#22 的 303 局实战](https://github.com/piovium/retaim-invokation/issues/22) 记录的搜索深度仅 4.6–6.3 手，8,139 次搜索均未触及截止时间。只延长时限可能无效。旧版[动态循环网络及多房间后台思考](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/docs/ROADMAP_ARCHIVE.md#L358-L359) 受静态调度和并发开销限制。最新 [FastLeaf](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/crates/retaim-search/src/search_nn.rs#L7677-L7692) 可在第二层起改用[蒸馏小模型](https://github.com/piovium/retaim-invokation/blob/5d396b679b691091a8c0f1e7ec15f6548d34c7c2/train/scripts/distill_v9_fastleaf.py#L4-L18)，未见莉邪胜率对照。

**建议试验**

同时保留原策略首选与少数高概率候选，按可见信息重新采样对手手牌、抽牌顺序和骰子。各候选共用一批假想局面，对手按其自身视角行动。追加模拟后仍分歧大时保留原选，避免[少量样本误推低概率动作](https://github.com/piovium/retaim-invokation/issues/21)。用独立的一批假想局面复核胜出的候选。最后用未参与调参的种子成对换座，分测原版、仅残差、仅长考和两者叠加。报告胜率差的配对区间、实际搜索深度和每步耗时。另测采样或带搜索的 v9，区分针对固定对手的收益与可迁移收益。
