# 大怪路子 · 明牌残局 + AlphaZero 最小工程

一个**能跑**的最小骨架：牌型判定、合法动作生成、明牌残局构造、PUCT 搜索、策略/价值网络、自对弈、小规模训练、残局求解演示。

设计目标不是"打完大怪路子"，而是让你在一天内拥有一个**规则可替换、搜索可替换、编码可替换**的实验台，把明牌残局先解出来，再往上叠隐藏信息。

---

## 0. 三条明确的设计取舍

**取舍一：先做明牌，是因为它把问题降了一个维度。**
明牌残局是完全信息博弈，不需要信念状态、不需要信息集 MCTS、不需要完美信息蒸馏。AlphaZero 的标准套路可以直接套上去，而且残局可以**被验证对错**（赢了就是赢了）。等这一步稳了，再做隐藏信息，你至少知道自己输在"搜索"还是"信息"。

**取舍二：策略头不用"固定动作全表"，用"状态-动作打分"。**
大怪路子双副牌 108 张，固定动作表会膨胀到几十万，策略头根本铺不开。这里走 PerfectDou / DouZero 的路子：网络分别编码状态和每个候选动作，再算一个 logit，softmax **只在合法动作上做**。动作空间随局面变化这件事就被自然吸收了。

**取舍三：规则集中在 `rules.py`，其余代码不写死任何"桌上规矩"。**
顺子几张起、连对几对起、炸弹几张算、王炸要不要四张怪——全部是 `RuleSet` 的字段。

---

## 1. 目录结构

```
daguailuzi-az/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── base.toml                 # 规则与训练超参（tomllib 读，无额外依赖）
├── src/dglz/
│   ├── cards.py                  # 牌的表示：15 维计数向量、牌名互转、洗牌发牌
│   ├── rules.py                  # RuleSet：全部"桌上规矩"开关
│   ├── combos.py                 # 牌型识别 + 压制关系（单张/对/三/三带二/顺/连对/飞机/炸/王炸）
│   ├── moves.py                  # 合法动作生成（领出 / 跟牌两套）
│   ├── state.py                  # GameState：不可变状态、apply、终止与胜负
│   ├── env.py                    # 发牌器 + 对局封装
│   ├── encode.py                 # 状态特征 (96) / 动作特征 (28)
│   ├── policy.py                 # 评估器接口：均匀先验、随机 rollout 先验
│   ├── mcts.py                   # PUCT 搜索（含根节点 Dirichlet 噪声）
│   ├── network.py                # torch 双塔网络（需要 torch）
│   ├── selfplay.py               # 自对弈生成训练数据（不需要 torch）
│   ├── train.py                  # 训练循环（需要 torch）
│   └── evaluate.py               # 对战评测 / 残局求解
├── scripts/
│   └── demo_endgame.py           # 给一副明牌残局，打印一条完整应对线
├── tests/
│   ├── test_combos.py
│   ├── test_moves.py
│   ├── test_env.py
│   └── test_mcts.py
└── data/endgames/
    ├── example_last_card.json    # 一张大王收尾（秒解，用来验证代码正确）
    └── example_midgame.json      # 十几张牌的中局残局
```

---

## 2. 牌与牌型的表示

**牌只用"点数"表示，不用花色。** 大怪路子比大小不看花色，两副牌里同点数的 8 张完全等价。

一副牌 15 个点数位：

```
下标 0  1  2  3  4  5  6  7  8  9  10 11 12 13 14
牌面 3  4  5  6  7  8  9  10 J  Q  K  A  2  小怪 大怪
```

一手牌 = 长度 15 的 `int8` 计数向量，例如 `3,3,4,5,5` → `[2,1,0,0,1,...]`。
一个动作 = 同样格式的计数向量，全 0 表示 pass。

这样做的直接好处：合牌、比牌、去重全是数组运算；**同一手牌的不同花色组合天然算同一个动作**，动作空间自动收缩。

---

## 3. 默认规则集（需要你确认的地方）

`rules.py` 里的默认值，是我按通行玩法定的最小闭环，**不是任何一地的官方规则**：

| 项目 | 默认 | 说明 |
|---|---|---|
| 牌数 | 2 副共 108 张 | `n_decks=2` |
| 人数 | 4 人，对家为队友（0/2 一队，1/3 一队） | `n_players=4`，`team_of = p % 2` |
| 起手 | 每人 27 张 | 自动 `108 // 4` |
| 单张/对/三张/三带二 | 支持 | |
| 顺子 | ≥5 张，最大到 A，不含 2 和怪 | `min_straight=5` |
| 连对 | ≥3 对连续 | `min_consec_pairs=3` |
| 飞机 | ≥2 个连续三张，**不带翅膀** | `min_plane=2` |
| 炸弹 | 同点 ≥4 张，比大小先比点数再比张数 | `bomb_min=4` |
| 王炸 | 2 小怪 + 2 大怪，压一切 | `rocket_needs_all_jokers=True` |
| 结束 | 谁先走完，其队伍直接胜 | 简化，不做名次与进贡 |

**要改的 5 个地方**（都在 `rules.py`）：顺子起张数、连对起对数、飞机要不要翅膀、炸弹张数下限、王炸的构成。改完 `tests/` 里的用例会立刻告诉你哪里不自洽。

飞机带翅膀、四带二这类"带牌"牌型我没做——带牌会把动作空间乘上一个组合数，极简版先不背这个包袱。真要用，在 `moves.py` 里加两个 `_gen_plane_wings` / `_gen_four_with_two` 即可，`combos.py` 的 `parse` 也只需要多两个分支。

---

## 4. 编码

**状态 96 维**：4 家手牌 60 + 上家出牌 15 + 上家牌型 9 + 上家点数 1 + 连段长度 1 + 当前行动者 4 + 各家余牌数 4 + 过牌计数 1 + 已出炸弹数 1。

**动作 28 维**：牌 15 + 牌型 9 + 点数 1 + 连段长度 1 + 张数 1 + 是否 pass 1。

`encode.state_features(state, reveal=False)` 把别家手牌置零，就得到**隐藏信息版**的观测——同一套网络代码，两个信息档位都能跑，这是为后面做蒸馏留的口子。

---

## 5. 跑起来

```bash
cd daguailuzi-az
pip install -e .            # 只依赖 numpy

# 1) 单测：牌型、动作、对局、搜索
python tests/test_combos.py && python tests/test_moves.py \
  && python tests/test_env.py && python tests/test_mcts.py

# 2) 解一副明牌残局（一张大怪收尾，必须一步赢）
python scripts/demo_endgame.py --endgame data/endgames/example_last_card.json --sims 50

# 3) 解一副中局残局（默认 rollout 估值，200 次模拟约 1 秒）
python scripts/demo_endgame.py --endgame data/endgames/example_midgame.json --sims 200

#    想换成最便宜的对照：--evaluator uniform

# 4) 随机发牌自对弈，出训练数据（不需要 torch）
python -m dglz.selfplay --games 20 --sims 30 --out data/selfplay.pkl

# 5) 训练（需要 torch）
pip install torch
python -m dglz.train --data data/selfplay.pkl --steps 500 --out data/net.pt

# 6) 网络对战随机基线
python -m dglz.evaluate --net data/net.pt --games 50 --evaluator net
```

`python -m dglz.xxx` 依赖 `pip install -e .` 装好的包；不想装就 `export PYTHONPATH=src`。

### 这套骨架在 3.12 上的实测

| 场景 | 设置 | 结果 | 耗时 |
|---|---|---|---|
| 单测 4 个文件 | — | 全绿 | < 2 s |
| 一张大怪收尾 | 50 sims, rollout | 一步走完，0 队胜 | < 1 s |
| 中局残局 | 200 sims, rollout | 7 手结束，队友走完 | ~1 s |
| MCTS(uniform) vs 随机 | 20 局, 20 sims | 队胜率 0.85 | 1.8 s |
| MCTS(rollout) vs 随机 | 10 局, 20 sims | 队胜率 1.00 | 72 s（约 7 s/局） |
| 自对弈 → 训练 → 部署 | torch 2.15 CPU | 234 样本 / 30 步跑通，能出模型并回灌评测 | 约 15 s |

最后两行说明了 rollout 的代价：棋力上来了，速度掉两个数量级。**这正是训练网络的理由**——把 rollout 的算力换成一次前向。表里那次 30 步训练只是为了验证管道连通，**不代表任何棋力**，别拿它当基线。

---

## 6. 从明牌到实战的三条升级路线

**路线 A：明牌最优解 → 残局库。**
现在的 MCTS 只搜到"能赢的一条线"。把 `n_sims` 拉到几万、加置换表（同一局面不同出牌顺序会重复到达），就能给常见残局定胜负，存成 `{(hands, last): win/lose/depth}` 的残局库。这是最稳、最快的收益。

**路线 B：明牌策略 → 隐藏信息执行（完美信息蒸馏）。**
训练时把 4 家手牌全喂给网络（`reveal=True`），学一个"上帝视角"的策略；推理时把别家手牌置零（`reveal=False`），只用自己可见的信息。这正是 PerfectDou 的做法，`encode.py` 已经把这个开关留好了。

**路线 C：不改网络，改搜索。**
隐藏信息下用 PIMC（对别家手牌采样若干套，每套各搜一次，按访问数加权）或信息集 MCTS。代价是慢，好处是**不用训练**就能比现在的随机基线强很多，适合当"能不能赢"的对照组。

建议顺序：A 验证规则和搜索没写错 → B 得到主策略 → C 当基线。

---

## 7. 已知的坑

- **动作空间别铺全表**。双副牌固定动作表在十万量级，光是 softmax 就吃掉大部分算力。用状态-动作打分。
- **`np.int8` 做计数够用，但别用 int8 存中间结果**。8 张同点已经是上限，减到负数会静默回绕，`state.apply` 里专门做了 `np.any(move > hand)` 的校验。
- **MCTS 的价值视角每层翻转一次**。四人两队是交替入座（0/1/2/3 队色交替），所以"下一层是对手"这个假设成立，备份时逐层取负即可。如果你改成三人或换座位，这段必须重写。
- **Deep copy 状态比想象中便宜**。4×15 的 `int8` 才 60 字节，明牌搜索里放心 clone，不用做增量状态。
- **Python 3.12 可用**。全程只依赖 numpy，`tomllib` 是标准库，没有 `distutils` 之类的历史包袱。

---

## 8. 下一步该动的三个 TODO

1. `combos.py` 补"飞机带翅膀 / 四带二"，`moves.py` 同步加生成器。
2. `state.py` 的名次结算：现在是"先走完即胜"，真正的大怪路子要算双下、单下、进贡。
3. `mcts.py` 加置换表 + 迭代加深，把"求解"从"下棋"里分离出来。