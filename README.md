# Guai Zero · 大怪路子强化学习

Guai Zero 实现六人三副牌的大怪路子，支持完整单局、明牌残局精确求解、PUCT、自对弈和策略价值网络。引擎沿用 `Card`、`Rank` 和 `Suit`，以 15 字节记录一份手牌。搜索分支共享未出牌玩家的手牌，合法动作按需展开，神经网络在推理和训练时才构造浮点特征。

## 文档与入口

- [大怪路子规则](docs/rules.md)记录固定点数顺序、五路百搭、同花比较、轮转和单局计分。
- [游戏引擎与强化学习设计](docs/design.md)说明两种手牌布局、三层动作生成和搜索训练的接口。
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

`solve` 和 `selfplay` 都支持 `--exact-endgame [NODES]`。启用后，总余牌至多 12 张且有 2 到 12 个合法动作时，先尝试精确求解。默认节点上限为 6,000，可在开关后给出其他上限。预算内无法证明最优动作时，沿用原 MCTS。自对弈在证明最优后用剩余预算检查并列最优动作，在已证明的最优动作间均分策略目标。局末积分继续作为训练的价值标签。

```bash
python -m guai_zero.solve --endgame data/endgames/six_player_last_cards.json --exact-endgame
python -m guai_zero.selfplay --games 4 --sims 24 --exact-endgame --out data/guai_exact_selfplay.pkl
```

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

## 运行四人原型

```bash
python scripts/demo_endgame.py --endgame data/endgames/example_last_card.json --sims 50 --evaluator uniform
python scripts/demo_endgame.py --endgame data/endgames/example_midgame.json --sims 50 --evaluator uniform
```

原型自对弈和训练入口是 `python -m dglz_sketch.selfplay`、`python -m dglz_sketch.train`。其样本与模型使用原型的编码。
