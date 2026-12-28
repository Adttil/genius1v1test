# 第三方来源与本地改动

本项目基于 [Piovium Labs 的 Retaim Invokation](https://github.com/piovium/retaim-invokation)，使用其 Rust 规则引擎、输入编码、合法动作空间和发布模型进行研究。上游代码采用 [AGPL-3.0-or-later](LICENSE)，版权归原作者所有。以下版本固定到提交，更新分支不会改变本实验的下载目标。

| 用途 | 源码版本 |
|---|---|
| v9 规则核心、生成数据与基线网络 | [88043ad](https://github.com/piovium/retaim-invokation/tree/88043ad94908b49e6808776e4d75e6893bf504dc) |
| v6 和 v7 对照所需的旧核心及基线网络 | [b73eca2](https://github.com/piovium/retaim-invokation/tree/b73eca25f63bb30cfd0814b920d5f70088031e0b) |
| 两版引擎固定的 GI 7.3.0 规则数据 | [piovium/genius-invokation @ 4f9cf0b](https://github.com/piovium/genius-invokation/tree/4f9cf0ba124eccfa03829e774c9eba7ceefd9d3e) |
| 本实验的牌表 | [meta.toml](https://github.com/piovium/retaim-invokation/blob/88043ad94908b49e6808776e4d75e6893bf504dc/decks/meta.toml#L15-L19)，固定使用 [linnea.toml](assets/linnea.toml) 中的分享码 |

## 源码与改动

[源码恢复脚本](tools/fetch_sources.py) 按 [文件清单](assets/upstream.json) 提取两个版本的 crates/retaim-core/src、内嵌牌表以及 train/retaim_train 下所需的 Python 模型文件。词表与语义表来自各版本的 crates/retaim-core/src/v2/generated。完整源代码、生成器和构建配置见表中的上游提交。

本地适配日期为 2026-12-28。两个版本的 model.py 在选择 CUDA 注意力后端时增加了非 FP32 条件，使 FP32 评测可使用默认注意力实现。脚本核对修改前后的哈希。[v7 适配](model7/_retaim_native.py)和 [v9 适配](model9/_retaim_native.py) 读取固定版本的词表和二进制表格，替代原项目 Python 扩展中本实验用到的接口。原生对局由本项目的 [Rust 桥接](src/arena.rs) 提供。

## 模型和素材

[基线清单](assets/versions.json) 记录 v6、v7、v9 的上游发布地址与校验值。[基线下载脚本](tools/fetch_baselines.py) 从原始发布页获取模型与校验样例。仓库内的 [linnea-2600.pt](weights/linnea-2600.pt) 是本项目独立训练的策略、价值及信念网络参数，训练使用了 v9 作为教师和对手。上游基线权重与校验样例不随本仓库再分发。

本项目是非官方研究实验。游戏名称、角色名称和相关内容归各自权利人所有。本项目的许可证不改变第三方内容的许可。
