# Guai Zero · 大怪路子强化学习

Guai Zero 实现六人三副牌的大怪路子，支持完整单局、明牌残局精确求解、PUCT、自对弈和策略价值网络。引擎沿用 `Card`、`Rank` 和 `Suit`，以 15 字节记录一份手牌。搜索分支共享未出牌玩家的手牌，合法动作按需展开，神经网络在推理和训练时才构造浮点特征。

## 文档与入口

- [大怪路子规则](docs/rules.md)记录固定点数顺序、五路百搭、同花比较、轮转和单局计分。
- [游戏引擎与强化学习设计](docs/design.md)说明两种手牌布局、三层动作生成和搜索训练的接口。
- [训练路线与长训条件](docs/training-roadmap.md)区分明牌验证、网络训练和暗牌搜索对照，说明每个阶段何时停止或扩大规模。
- [实施与实验记录](docs/training-progress.md)汇总已完成的工作、历轮训练与对局、下一步计划，并随之后的验证持续更新。
- [六人引擎](src/guai_zero/game)提供 `GameEngine` 的纯状态转移，以及 `GamePlay` 的单局封装和玩家可见观测。
- [四人原型](src/dglz_sketch)保留独立的实验规则，可用 [原型残局脚本](scripts/demo_endgame.py)运行。

## 运行六人主线

从仓库根目录执行。规则、搜索和自对弈依赖 NumPy，网络训练和推理额外依赖 PyTorch。

```bash
python -m pip install -e .
python -m unittest discover -s tests -t . -v

# 精确求解和均匀先验 PUCT。示例均可由座位 0 打出大怪，0 队得 8 分。
python -m guai_zero.solve --endgame data/endgames/six_player_last_cards.json --exact
python -m guai_zero.solve --endgame data/endgames/six_player_last_cards.json --sims 32

# 生成一局自对弈样本
python -m guai_zero.selfplay --games 1 --sims 16 --out data/guai_selfplay.pkl

# 训练模型并用其指导残局搜索
python -m pip install -e '.[torch]'
python -m guai_zero.train --data data/guai_selfplay.pkl --steps 30 --out data/guai_net.pt
python -m guai_zero.solve --endgame data/endgames/six_player_last_cards.json --checkpoint data/guai_net.pt
```

用 uv 时，可执行 `uv sync` 或 `uv sync --extra torch`，然后用 `uv run python` 运行这些命令。精确搜索适合少牌残局，可用 `--max-nodes` 限制节点数。PUCT 可用 `--rollout` 切换到随机模拟估值，也可传入明牌网络。

单元测试在 `tests/` 下按模块组织，例如可用 `python -m unittest tests.test_game_engine -v` 单独运行环境测试。网络和训练测试需要 PyTorch。

新残局按示例 JSON 的格式提供六个座位的有花色手牌。牌面支持 `S3`、`H10`、`♦A`、`SJ`、`BJ` 等写法，已出完的座位在 `finish_order` 中依次列出。应压牌用 `last` 记录，`passes` 表示此后已连续过牌的人数。

### 限额精确残局接管

`solve` 和 `selfplay` 都可用 `--exact-endgame [NODES]` 启用 12 张接管，也可用 `--exact-endgame-cards {12,14,16}` 启用指定范围。

| 总余牌 | 启用条件 | 合法动作数 | 节点上限 |
|---|---|---:|---:|
| 至多 12 张 | 任一开关 | 2～12 | 默认 6,000，可用 `--exact-endgame NODES` 调整 |
| 13～14 张 | 选择 14 或 16 张 | 2～10 | 9,000 |
| 15～16 张 | 选择 16 张 | 2～10 | 9,000 |

13 张起使用 alpha-beta 求解，并选取首个已证明最优的动作。各档在预算内无法证明时回到 MCTS。自对弈在 12 张以内用剩余预算检查并列最优动作，并在已证明的最优动作间均分策略目标。局末积分用于生成价值标签。

```bash
python -m guai_zero.solve --endgame data/endgames/six_player_last_cards.json --exact-endgame
python -m guai_zero.selfplay --games 4 --sims 24 --exact-endgame-cards 14 --out data/guai_exact_selfplay.pkl
```

### 持久化明牌残局库

用 `guai_zero.tablebase` 从一个或多个 JSON 局面建库，也可从合法随机对局采集总余牌至多 14 张且有选择的局面。使用 Python 内置 SQLite，无需安装数据库服务。

```bash
python -m guai_zero.tablebase --db data/endgames.sqlite --endgame data/endgames/six_player_last_cards.json
python -m guai_zero.tablebase --db data/endgames.sqlite --games 48 --seed 35800
python -m guai_zero.solve --endgame data/endgames/six_player_last_cards.json \
  --tablebase data/endgames.sqlite --exact-endgame-cards 14
```

每条证明保存 0 队最优分差、一个最优实体动作及搜索节点数。建库时 alpha-beta 默认在 12 张以内用 6,000 节点，其余用 9,000 节点，可用 `--max-nodes` 覆盖。重复建库复用已有证明，超预算的未知局面可以重试。规则及编码变化需使用匹配版本的库。

`solve --tablebase` 在每步只读查库，未命中或未知时沿用命令指定的搜索。根分差假设双方之后均最优，实际续打可能在未覆盖处走出不同比分。需要完整证明线路时单独用 `--exact`。暗牌玩家不能读取真实六手牌查库。

### P 核与 E 核调度

`--hybrid` 可用于残局 PUCT 和自对弈，默认关闭。启用后，主进程在 P 核池内运行树搜索及可选的网络推理，E 核池内的工作进程只执行 rollout。程序使用系统现有的频率和电源设置。

```bash
python -m guai_zero.solve --endgame data/endgames/six_player_last_cards.json \
  --sims 32 --hybrid --rollout-workers 16 --rollouts-per-leaf 16

python -m guai_zero.selfplay --games 1 --sims 16 --hybrid --out data/guai_selfplay.pkl
```

- `--rollout-workers` 是进程数上限，实际进程数受可用 E 核逻辑 CPU 数及每叶模拟数约束。省略时自动使用可用 E 核数。`--rollouts-per-leaf` 独立控制每个待估叶节点的随机模拟数，省略时等于所选进程数。
- Linux 读取 Intel 混合核心的 `cpu_core` 和 `cpu_atom` 列表。64 位、单处理器组的 Windows 10 及以上按 CPU Set 的 `EfficiencyClass` 分组。程序启动时打印选中的逻辑 CPU 编号。这些是操作系统的编号，P 核开启 SMT 时，一颗物理 P 核可能对应多个编号。[Linux perf 混合核心说明](https://man7.org/linux/man-pages/man1/perf-stat.1.html) · [Windows CPU Set 字段](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-system_cpu_set_information)
- 已知本机编号时，可以同时传入 `--p-cpus` 和 `--e-cpus`，例如 `--p-cpus 0-7 --e-cpus 8-23`。这两个列表必须互斥，并处于系统允许该进程使用的范围内。自动检测或启动绑核失败时会提示并回到常规估值，显式指定的无效列表会报错。
- 同时指定 `--checkpoint` 或自对弈的 `--teacher` 时，网络提供策略先验，叶节点价值默认由网络和 rollout 均值各贡献一半。`--rollout-weight` 调整 rollout 权重，取值为 `(0, 1]`。无网络时直接使用 rollout 均值。比较并行收益时，保持 `--sims` 和 `--rollouts-per-leaf` 一致，再调整进程数。

### 暗牌策略

给 `guai_zero.selfplay` 加 `--hidden`，可用明牌搜索的访问分布作为监督目标，只保存行动者可见的模型输入。可用 `--teacher` 指定明牌网络，训练命令相同。暗牌模型用 `NetEvaluator(model)(observation, actions)` 对合法候选打分，其中观测和候选可由 `GamePlay.observe()`、`GamePlay.get_legal_actions()` 提供。明牌残局搜索使用完整局面。

### 整局训练与换边评测

以下命令复现明牌教师评测与暗牌 Actor-Critic 短训，需要本地实验检查点。也可将路径换成相应模式的自有权重。训练方三座位共享网络，在每个可选局面从全部合法动作中采样。训练直接使用本队终局分差，过牌与出牌共同参与策略更新。规则策略只充当对手。

```bash
python benchmarks/teacher_arena.py \
  --checkpoint data/training/mac-whole-game-20261228/candidate-907-step240.pt \
  --out data/training/teacher-replay
python benchmarks/actor_critic_pilot.py \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --out data/training/actor-replay
```

短训同时运行两个种子，每个种子采集 4 批各 64 副牌。每批执行一次策略与价值联合更新，另用相同数据只更新价值作对照。每批结束保存模型和优化器。同一输出目录重跑会接续已完成批次并重新评测，换实验请用新目录。每个 `metrics.json` 中的三元组依次为均值及 95% 配对区间的下界、上界。

复现第 36 节短训时，在上述 `actor_critic_pilot.py` 命令中改用新的输出目录，并增加 `--split-policy-bias --eval-start 37600`。该实验让网络分别学习领出、响应队友、响应对手的动作偏置，跟牌时保留过牌。默认仍共享偏置。检查点加载器兼容原版和拆分版。评测使用从 `--eval-start` 及其后第 200 个种子开始的两批各 48 副牌。

### 策略梯度诊断

以下命令使用同一个暗牌父模型重复采样，比较同牌和换牌后的策略梯度。全程不执行优化器更新。输出包括逐局回报与决策数、梯度内积矩阵和统计汇总。

```bash
python benchmarks/gradient_probe.py \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --out data/training/gradient-replay
```

复现第 38 节时，在原 `actor_critic_pilot.py` 命令中改用新目录，增加 `--opponent-baseline --eval-start 39200`，沿用共享动作偏置。该选项用同批中面对同一对手的其他发牌的平均回报计算策略优势，每副牌等权，排除当前局。价值头仍拟合本队实际终局分差。对手标识仅用于训练时分组，网络输入和出牌方式保持不变。

第 39 节使用另一新目录和 `--opponent-baseline --seeds 911 919 --train-start 39600 --eval-start 40000`。两个训练种子必须不同，256 副训练牌与两批评测牌不能重叠。复用输出目录时会检查训练起始发牌和基线设置。

### 分支续打与策略梯度方差

复现[实验记录](docs/training-progress.md)第 45 节时，使用同一暗牌父模型和历史对手。程序在 CPU 上运行四个进程，不更新模型，使用从 40800 开始的 48 批发牌，每批 64 局，相邻起点间隔 66。

```bash
python benchmarks/branch_probe.py \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --out data/training/branch-replay
```

每组第一批对局各抽取至多两个决策，独立重抽动作并续打，允许抽到相同动作。与保留全部决策的按对手分组基线、仅保留同样位置的基线及两批基线梯度的均值比较。`deals.json` 记录发牌、决策位置、动作索引、回报和模拟步数，`grams.npz` 保存梯度内积，`metrics.json` 汇总梯度方差和区间。`cost_ratio_to_64` 按环境步数折算相对 64 局基线的方差，越低越好。该指标不衡量实际耗时或对局得分。

### 分开控制训练发牌与采样

默认情况下，发牌编号同时决定首领座位和动作随机数，训练种子还决定训练方和对手的分配。固定以下两个参数后，可以只换手牌或只换动作采样种子。

- `--play-start 36400` 固定逐局首领座位及动作采样使用的编号。默认跟随 `--train-start`。
- `--schedule-seed 901` 固定每批训练队和对手的安排。默认跟随各自的训练种子。

第 41 节在 `actor_critic_pilot.py` 中使用 `--opponent-baseline --play-start 36400 --schedule-seed 901`，分别组合 `--train-start 36400`、`--train-start 39600` 与 `--seeds 901 907`、`--seeds 911 919`。每个组合用单独输出目录。通过 `--eval-start 39200` 和 `--eval-start 40000` 分别评测两组牌，第二次运行复用该组合已训练的模型。这里复用的是诊断牌，不能用来挑选晋级模型。

### 冻结策略的一致性与等权平均

复现[实验记录](docs/training-progress.md)第 42～43 节的分支复盘和完整对局时，需要第 41 节的八份暗牌检查点。`--grid` 下的 `fixed36400/` 和 `fixed39600/` 各包含 `actor-901.pt`、`actor-907.pt`、`actor-911.pt`、`actor-919.pt`。指定新的输出目录以保留原始结果。

```bash
python benchmarks/policy_consensus.py \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --grid data/training/mac-training-cross-20261229 \
  --out data/training/consensus-replay
```

脚本在 CPU 上用四个进程评测，保持所有权重不变。`audit-*.json` 记录沿父模型路径只改一步的结果，同一局面每个替代动作只续打一次。`arena-*.json` 记录整局换边比分。`metrics.json` 中的 `mean` 表示逐步平均合法动作概率后取首选，`individuals` 表示八个模型分别参赛后再平均得分。评测用牌已公开，重跑仅用于复现。

## 运行四人原型

```bash
python scripts/demo_endgame.py --endgame data/endgames/example_last_card.json --sims 50 --evaluator uniform
python scripts/demo_endgame.py --endgame data/endgames/example_midgame.json --sims 50 --evaluator uniform
```

原型自对弈和训练入口是 `python -m dglz_sketch.selfplay`、`python -m dglz_sketch.train`。其样本与模型使用原型的编码。
