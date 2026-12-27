# Guai Zero · 大怪路子强化学习

Guai Zero 实现六人三副牌的大怪路子，支持完整单局、明牌残局精确求解、PUCT、自对弈和策略价值网络。引擎沿用 `Card`、`Rank` 和 `Suit`，以 15 字节记录一份手牌。搜索分支共享未出牌玩家的手牌，合法动作按需展开，神经网络在推理和训练时才构造浮点特征。

## 文档与入口

- [大怪路子规则](docs/rules.md)记录固定点数顺序、五路百搭、同花比较、轮转和单局计分。
- [游戏引擎与强化学习设计](docs/design.md)说明两种手牌布局、三层动作生成和搜索训练的接口。
- [六人引擎](src/guai_zero/game)提供 `GameEngine` 的纯状态转移，以及 `GamePlay` 的单局封装和玩家可见观测。
- [四人原型](src/dglz_sketch)保留独立的实验规则，可用 [原型残局脚本](scripts/demo_endgame.py)运行。

## 运行六人主线

从仓库根目录执行。规则、搜索和自对弈依赖 NumPy，网络训练和推理额外依赖 PyTorch。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v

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

新残局按示例 JSON 的格式提供六个座位的有花色手牌。牌面支持 `S3`、`H10`、`♦A`、`SJ`、`BJ` 等写法，已出完的座位在 `finish_order` 中依次列出。应压牌用 `last` 记录，`passes` 表示此后已连续过牌的人数。

### 暗牌策略

给 `guai_zero.selfplay` 加 `--hidden`，可用明牌搜索的访问分布作为监督目标，只保存行动者可见的模型输入。可用 `--teacher` 指定明牌网络，训练命令相同。暗牌模型用 `NetEvaluator(model)(observation, actions)` 对合法候选打分，其中观测和候选可由 `GamePlay.observe()`、`GamePlay.get_legal_actions()` 提供。明牌残局搜索使用完整局面。

## 运行四人原型

```bash
python scripts/demo_endgame.py --endgame data/endgames/example_last_card.json --sims 50 --evaluator uniform
python scripts/demo_endgame.py --endgame data/endgames/example_midgame.json --sims 50 --evaluator uniform
```

原型自对弈和训练入口是 `python -m dglz_sketch.selfplay`、`python -m dglz_sketch.train`。其样本与模型使用原型的编码。
