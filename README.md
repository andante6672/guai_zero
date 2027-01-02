# Guai Zero · 大怪路子强化学习

Guai Zero 实现六人三副牌的大怪路子，支持完整单局、明牌残局精确求解、PUCT、自对弈和策略价值网络。引擎沿用 `Card`、`Rank` 和 `Suit`，以 15 字节记录一份手牌。搜索分支共享未出牌玩家的手牌，合法动作按需展开，神经网络在推理和训练时才构造浮点特征。

**[B2.5 多局并行与训练性能测试](docs/b25-throughput.md)** 提供 4070 Ti SUPER 一键测试包、同牌 CPU 基线与动态合批对照。实际测试结果见[实验记录](docs/training-progress.md)第 121 节。

## 先看一局牌

在仓库根目录运行下面的命令。使用 Python 3.10 以上版本，无需模型、PyTorch 或服务端。运行后在浏览器打开打印出的本地 HTML 地址。

```bash
PYTHONPATH=src python3 -m guai_zero.replay
# 在 macOS 上打开默认牌局
open data/replays/h1-17-0.html
```

默认是 H1 六家自对弈，种子 17，座位 0 领出。座位 0、2、4 为绿队，1、3、5 为橙队。用左右键逐步看，或按步号、记录列表和「下次领出」跳转。绿色行表示当前行动者，黄色高亮的是实际打出的实体牌。桌面显示上一手未过牌的组合和连续过牌数。合法动作列表可搜索牌型、花色和点数，例如「同花顺」「♥」「大怪」。全手牌只用于复盘，策略各自只看本座位的观测。

```bash
PYTHONPATH=src python3 -m guai_zero.replay --seed 7 --leader 3 --policy h2
PYTHONPATH=src python3 -m guai_zero.replay --seed 29 --policy random --out data/replays/check.html
```

每步试走所有候选，检查重复、过牌条件、实际扣牌、其他玩家手牌与三副牌守恒。行动者余牌不超过 10 张时，另从实体牌组合穷举可出集合，检查漏招。枚举与生成器共用牌型判定和大小比较，所以仍需按[规则](docs/rules.md)人工核对百搭、比较点、离场后轮转和得分。报告问题时记录种子、首发座位、策略、步号和候选编号。同一版本用相同参数可重放，重跑会覆盖同名 HTML。

### 看第 4 批网络对 H1

本机保留了第 67 节模型。安装 PyTorch 后，在仓库根目录运行以下命令，一次生成两份同牌换边的 HTML。可将模型种子换为 907、911 或 919。新检出需要另备 `single-main`、`single-confirm` 指标和对应父模型权重。

```bash
PYTHONPATH=src python3 -m benchmarks.arena.replay --model-seed 901 --seed 17 --leader 0
open data/replays/model-901-17-0-team0.html
open data/replays/model-901-17-0-team1.html
```

`team0` 表示模型控制绿队三人，`team1` 表示模型控制橙队三人。模型回合的合法动作按策略概率从高到低显示，编号保留引擎原始顺序。概率包含第 4 批单张数修正，表示模型如何分配选择权重，与胜率无关。H1 回合按原顺序显示，不提供概率。

## 代码导航

| 要做的事 | 从这里开始 |
| --- | --- |
| 核对规则、发牌、出牌 | [game](src/guai_zero/game) 的 `rule.py`、`combo_generator.py` 和 `game_engine.py`。完整对局用 `game_play.py`，旧草稿 `game_play_scratch.py` 不参与运行 |
| 看牌局或查错误动作 | [replay](src/guai_zero/replay) 的 `record.py` 记录和校验，`viewer.html` 展示 |
| 理解 H1 和 H2 | [strategy](src/guai_zero/strategy) 的 `heuristic.py` 选择动作，`team_play.py` 从历史推断队友需求 |
| 解残局、调搜索 | [endgame](src/guai_zero/endgame) 的 `exact.py` 与 `tablebase.py` 负责求解和存库，[mcts](src/guai_zero/mcts) 负责搜索、接管与并行模拟 |
| 看网络和训练 | [encoder](src/guai_zero/encoder) 构造输入，[network.py](src/guai_zero/network.py) 定义模型。[learning](src/guai_zero/learning) 下 `demonstrations` 生成示范，`behavior_cloning` 模仿，`actor_critic` 与 `team_critic` 做强化学习 |
| 复现实验 | [arena](benchmarks/arena) 对战评测，[training](benchmarks/training) 短训和续训，[diagnostics](benchmarks/diagnostics) 查分歧、梯度及失分，[micro](benchmarks/micro) 测底层性能 |
| 跑测试 | [tests](tests) 按 `game`、`strategy`、`search`、`learning`、`experiments` 分组。单独跑回放用 `PYTHONPATH=src python3 -m unittest tests.game.test_replay` |

从仓库根目录以 `python -m benchmarks.分组.模块名` 运行实验。下文已更新模块路径。根目录的 `guai_zero.solve`、`guai_zero.selfplay`、`guai_zero.train` 仍为原入口，样本序列化类型仍放在 `guai_zero.training_data`。本地模型、历史实验和生成的回放不进入 Git。

## 文档与入口

- [大怪路子规则](docs/rules.md)记录固定点数顺序、五路百搭、同花比较、轮转和单局计分。
- [暗牌启发式策略设计](docs/heuristic-policy.md)用牌例说明两手路子、五路争权、记牌、送队友和关对手，列出 H1、H2 的对战验收方法。
- [游戏引擎与强化学习设计](docs/design.md)说明两种手牌布局、三层动作生成和搜索训练的接口。
- [训练路线与长训条件](docs/training-roadmap.md)区分明牌验证、网络训练和暗牌搜索对照，说明每个阶段何时停止或扩大规模。
- [实施与实验记录](docs/training-progress.md)汇总已完成的工作、历轮训练与对局、下一步计划，并随之后的验证持续更新。
- [六人引擎](src/guai_zero/game)提供 `GameEngine` 的纯状态转移，以及 `GamePlay` 的单局封装和玩家可见观测。
- [四人原型](src/dglz_sketch)保留独立的实验规则，可用 [原型残局脚本](scripts/demo_endgame.py)运行。

**训练进展。** 同队三人共享暗牌策略。[B2.4 大网络长训](docs/b24-long-run.md)已完成每种子 178,560 局。192 副开发牌上直接对第 12 批领先 0.734 分/局，固定对手增益 0.486 分/局。独立确认与正式验收待进行，稳定版保留[第 12 批](#b2-第-12-批训练与独立复测)。[同牌学习曲线](data/training/b24-large-1024/curves.html) · [实验记录](docs/training-progress.md)第 119～120 节。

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

### 暗牌启发式对战

H1 负责整牌和牌权，H2 额外读取公开历史。两者都只接收当前玩家的观测和全部合法动作。无需网络权重即可对战。复盘可用 `decide(obs, moves, team_play=True)` 查看首选、备选、决定排序的原因、余牌拆法和假设全过后的领出者。

```python
from guai_zero.game import GamePlay
from guai_zero.strategy.heuristic import choose

game = GamePlay()
scores = game.run_episode(
    lambda obs, moves: choose(obs, moves, team_play=obs.player % 2 == 1),
    seed=7, leader=1,
)
print(scores)  # 偶数座 H1，奇数座 H2
```

以下复现两轮评测，需 PyTorch 和本地检查点。每轮从指定起点、起点加 200、起点加 400 分别取 48 副换边，最后一组只评留出对手。主评测比较前后两版的直接分差及面对相同网络的得分增益。

```bash
base=data/training
python -m benchmarks.arena.heuristic_arena --start 84600 --workers 6 \
  --singleton "$base/mac-split-singleton-20261230" \
  --history "$base/mac-hidden-baseline-20261229/control-901-step480.pt" \
  --holdout "$base/mac-parameter-long2-confirm-20261230/actor-919.pt" \
  --out "$base/h1-replay"
python -m benchmarks.arena.heuristic_arena --team-play --start 85200 --workers 6 \
  --singleton "$base/mac-split-singleton-20261230" \
  --history "$base/mac-hidden-baseline-20261229/control-901-step480.pt" \
  --holdout "$base/mac-parameter-long2-confirm-20261230/actor-911.pt" \
  --out "$base/h2-replay"
```

### H1 行为克隆

从仓库根目录运行，需要已安装本项目和 PyTorch。前三条命令生成全局示范、从随机权重训练两个学生并同牌换边评测。首轮评测需要本地第 67 节的四个检查点及其单张数系数。使用新的输出目录，已存在的目录不会被覆盖。

```bash
root=data/training/h1-bc-replay
python -m guai_zero.learning.demonstrations --start 85800 --train 192 --validation 48 --workers 6 --out "$root/deals"
python -m guai_zero.learning.behavior_cloning --data "$root/deals" --epochs 8 --seeds 901 907 --out "$root/models"
python -m benchmarks.arena.cloning_arena --models "$root/models" --start 86202 --workers 6 \
  --singleton data/training/mac-split-singleton-20261230 --out "$root/arena"

# 在相同发牌上比较学生实际走到的局面和 H1 自对弈局面，两组均由 H1 标注
python -m benchmarks.training.cloning_followup --models "$root/models" --arena "$root/arena" \
  --start 86802 --workers 6 --out "$root/followup"
python -m benchmarks.arena.cloning_arena --models "$root/followup/student" --control "$root/followup/teacher" \
  --start 87000 --workers 6 --out "$root/paired"
```

每副牌单独存放，按整副牌切分。只读取自己生成或可信来源的样本。学习目标为 H1 首选的实体动作，保留所有合法候选。只有一个合法动作时照常执行并跳过监督。模型只训练策略，价值头没有训练，不宜直接用作搜索估值。评测看 `metrics.json` 的 `combined` 和 `holdout`，补训对照还应查看 `paired_seeds`，以区分同一起点比较与全交叉结果。

### 余牌输入对照

`--remaining-hand` 在动作编码器首层追加行动者出牌后的 54 个实体牌面计数，沿用原有的三分之一归一化。过牌后余牌不变，怪按实际打出的实体牌扣减。仅在前向计算时生成余牌，不扩大手牌、动作或样本的存储布局。新增权重初始化为零，不改变原始策略的起点。启用后保存为版本 4 检查点，加载时自动恢复。未启用时沿用原格式。

下列命令使用上节生成的同一份 `deals` 目录，每组都从头训练两版。第一组种子为 901、907，第二组为 911、919。对照时两版的发牌划分、种子、学习率与轮数保持一致。评测开始编号与之前的训练及评测分开。

```bash
data=data/training/h1-bc-replay/deals
out=data/training/bc-remaining-replay
for group in main confirm; do
  if [ "$group" = main ]; then
    seeds=(901 907)
    start=87600
  else
    seeds=(911 919)
    start=88200
  fi
  python -m guai_zero.learning.behavior_cloning --data "$data" --epochs 8 --seeds "${seeds[@]}" --out "$out/$group/control"
  python -m guai_zero.learning.behavior_cloning --data "$data" --epochs 8 --seeds "${seeds[@]}" --remaining-hand --out "$out/$group/remaining"
  python -m benchmarks.arena.cloning_arena --models "$out/$group/remaining" --control "$out/$group/control" \
    --start "$start" --workers 6 --out "$out/$group/arena"
done
```

训练日志的 `finish` 和 `missed` 分别表示验证集中 H1 当手走完的决策数、学生未选同一手的次数。两项均不参与损失计算。整局得分和学生自己走到的局面另见[复盘记录](docs/training-progress.md#79-余牌版同牌换边跨种子复现与第-4-批对战--2026-12-30)。

### 过牌与出牌概率对照

冻结上节两组余牌模型，对比直接取概率最大的动作（`flat`）和先比较出牌、过牌两类概率（`mass`）。例如过牌为 0.41，两手可出的牌分别为 0.26 和 0.33，前者会过牌，后者会选 0.33 的那手牌。两类概率相等时保留原选择。领出和只有一个合法动作时不变。该选法只用于评测，默认推理不变。

从项目根目录运行。`--singleton` 指向[第 4 批对照](#单张数对照与续训)的目录，需要保留两组 `metrics.json` 及其 `parent` 指向的模型。

```bash
base=data/training
out="$base/bc-remaining-replay"
python -m benchmarks.arena.pass_arena --models "$out/main/remaining" "$out/confirm/remaining" \
  --singleton "$base/mac-split-singleton-20261230" --start 89004 --workers 6 \
  --out "$base/pass-mass-replay"
```

从起点、起点加 200、起点加 400 各取 48 副新牌。前两批对 H0、H1、同种子第 4 批及原选法，最后一批只对 H2。查看 `metrics.json` 中的 `combined.combined.direct`（两种选法直接对战）、`combined.combined.gain/pool`（对 H0、H1 等权增益）与 `holdout.combined.gain/h2`。各项依次为团队平均分差或增益、按发牌重采样的 95% 区间下限和上限。逐局记录保存在 `pairs-*.json`。

### 独立过牌头短训

`--pass-head` 启用版本 5 检查点。过牌头从共享状态编码中学习过牌概率，队友控牌和对手控牌各有一组可学习权重。动作网络在所有可出的实体牌间分配剩余概率。领出只训练选牌，教师过牌时只训练过牌判断。接口仍返回每个合法动作的联合概率。评测时先比较两类概率，直接对联合概率取最大值可能选出不同动作。

复用上文的示范和两组余牌模型。训练命令的 `--pass-head` 是开关，评测命令的同名选项接收新模型目录。

```bash
base=data/training
out="$base/bc-remaining-replay"
student="$base/bc-pass-head-replay"
python -m guai_zero.learning.behavior_cloning --data "$base/h1-bc-replay/deals" --remaining-hand \
  --pass-head --epochs 8 --seeds 901 907 911 919 --out "$student/models"
python -m benchmarks.arena.pass_arena --models "$out/main/remaining" "$out/confirm/remaining" \
  --pass-head "$student/models" --singleton "$base/mac-split-singleton-20261230" \
  --start 89604 --workers 6 --out "$student/arena"
```

两版都先比较过牌与出牌概率。`direct` 是独立过牌头直接对同种子汇总版的分差，`gain/*` 是独立过牌头相对汇总版面对同一对手的分差变化。分数越高越好。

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

用 `guai_zero.endgame.tablebase` 从一个或多个 JSON 局面建库，也可从合法随机对局采集总余牌至多 14 张且有选择的局面。使用 Python 内置 SQLite，无需安装数据库服务。

```bash
python -m guai_zero.endgame.tablebase --db data/endgames.sqlite --endgame data/endgames/six_player_last_cards.json
python -m guai_zero.endgame.tablebase --db data/endgames.sqlite --games 48 --seed 35800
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
python -m benchmarks.arena.teacher_arena \
  --checkpoint data/training/mac-whole-game-20261228/candidate-907-step240.pt \
  --out data/training/teacher-replay
python -m benchmarks.training.actor_critic_pilot \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --out data/training/actor-replay
```

短训同时运行两个种子，每个种子采集 4 批各 64 副牌。每批执行一次策略与价值联合更新，另用相同数据只更新价值作对照。每批结束保存模型和优化器。同一输出目录重跑会接续已完成批次并重新评测，换实验请用新目录。每个 `metrics.json` 中的三元组依次为均值及 95% 配对区间的下界、上界。

复现第 36 节短训时，在上述 `actor_critic_pilot.py` 命令中改用新的输出目录，并增加 `--split-policy-bias --eval-start 37600`。该实验让网络分别学习领出、响应队友、响应对手的动作偏置，跟牌时保留过牌。默认仍共享偏置。检查点加载器兼容原版和拆分版。评测使用从 `--eval-start` 及其后第 200 个种子开始的两批各 48 副牌。

### 整局参数探索与长训验收

以下命令分别复现第 48 节正式验收与独立复现。训练和评测均取网络打分最高的合法动作。训练时向网络的动作评分参数加上和减去同一组随机扰动，在相同队伍和对手安排下比较两局的本队终局分差。评测时关闭扰动。网络仍可在跟牌时选择过牌。

```bash
python -m benchmarks.training.parameter_pilot \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --distinct-deals --seeds 901 907 --train-start 49600 --eval-start 50000 \
  --out data/training/parameter-replay

python -m benchmarks.training.parameter_pilot \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --distinct-deals --seeds 911 919 --train-start 50400 --eval-start 50800 \
  --out data/training/parameter-replication
```

每个种子跑 4 批，`--distinct-deals` 使每批 64 局各用一副新牌。复现第 47 节同牌正反扰动对照时去掉该参数，每批使用 32 副牌。分别将训练和评测起点改为 48400、48600 和 49000、49200，另用新目录。

每批写入 `progress-<种子>.pt`，相同命令可从完整批次恢复。末轮导出 `actor-<种子>.pt` 和同轨迹价值对照 `control-<种子>.pt`。用 `load_checkpoint` 加载新版检查点，旧版仍可读。输出目录下的 `metrics.json` 中，`checks` 逐项核对两批新牌、两个训练种子、主要指标区间和对规则策略的相对变化。正式验收还需检查恢复、观测隔离和数据互斥。上述发牌已用于实验，再次复现不能计作新的验收。

### 分轮长训与回退

用 `--continue-from` 指定上一轮的输出目录。目录中需有 `metrics.json` 以及各训练种子的 `actor-*.pt`、`progress-*.pt`。程序分别恢复每条训练线的策略、价值网络、两套优化器和累计批号，新一轮新增批数是上一轮的两倍，每批 64 副新牌。每条训练线的对手和评测基准都使用该线冻结的上一轮模型，匹配对照只沿用本轮价值更新。历史对手和规则策略保持不变。

```bash
python -m benchmarks.training.parameter_pilot \
  --continue-from data/training/mac-parameter-distinct-20261230 \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --seeds 901 907 --train-start 51200 --eval-start 51800 \
  --out data/training/mac-parameter-long1-20261230
```

本轮从第 5 批跑到第 12 批。沿用同一命令可恢复中断的批次。输出目录与父目录分开，方便回退。程序检查当前训练与评测牌互斥，并排除同一训练线的历轮用牌。不同实验之间另行安排互斥的发牌范围。下一轮是否扩量按[长训与停止条件](docs/training-roadmap.md#长训与停止条件)判断。各轮实际发牌和结果见[实验记录](docs/training-progress.md)。

下面各目录均在 `data/training/` 下。复现时替换上面命令中的对应参数，选择新的输出目录以保留原始结果。

| 轮次 | `--continue-from` 目录 | `--seeds` | `--train-start` | `--eval-start` |
| --- | --- | --- | ---: | ---: |
| 第一轮复现 | `mac-parameter-confirm-20261230` | 911 919 | 52200 | 52800 |
| 第二轮主组 | `mac-parameter-long1-20261230` | 901 907 | 53200 | 54400 |
| 第二轮复现 | `mac-parameter-long1-confirm-20261230` | 911 919 | 54800 | 56000 |

### 单独替换训练对手

第 53 节保持第 12 批起点、发牌、训练队、扰动和规则对手不变。参数 `--training-peers` 按 `--seeds` 的顺序接收两份冻结的暗牌检查点，只替换训练中原来面对历史网络的场次。正式评测仍使用 `--history`，每个种子仍与自己的父模型直接对局。

```bash
python -m benchmarks.training.parameter_pilot \
  --continue-from data/training/mac-parameter-long1-20261230 \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --seeds 901 907 --train-start 53200 --eval-start 56800 \
  --training-peers data/training/mac-parameter-long1-confirm-20261230/actor-911.pt \
                   data/training/mac-parameter-long1-confirm-20261230/actor-919.pt \
  --out data/training/peer-replay
```

复现组以 `mac-parameter-long1-confirm-20261230` 为起点，种子 911、919 分别对阵 `mac-parameter-long1-20261230` 中的 901、907，训练和评测起点为 54800、57200。两组各自去掉 `--training-peers` 并使用独立输出目录即可跑同牌原方案。快照记录训练对手的路径和文件摘要，更换对手文件后继续使用同一输出目录会被拒绝。

第 55 节新牌重训使用相同的第 12 批起点，省略 `--training-peers`。主组将训练与评测起点分别设为 57600、58800，复现组设为 59200、60400，使用新的输出目录。

### 团队 Critic 短训

训练队为 0、2、4 或 1、3、5。轮到谁出牌，共享 Actor 就读取该座位的观测并在全部合法动作中选择。每个有选择的决策都使用本队终局分差除以 8 作为回报。集中训练、分散执行（CTDE）实验只在训练时额外保存出牌前的状态引用。三个 Critic 分别看本人手牌、本队三家手牌、全部六家手牌，均可见公开信息。Critic 单独保存，实战只加载暗牌 Actor。

下列命令复现第 56～57 节，需要本地第 12 批和历史模型检查点。实验在 CPU 上运行，每个工作进程使用一个 PyTorch 线程。请用新目录保留已有结果。

```bash
parents=data/training/mac-parameter-long1-20261230
history_model=data/training/mac-hidden-baseline-20261229/control-901-step480.pt
out=data/training/team-critic-replay
python -m benchmarks.diagnostics.team_critic_probe --parent "$parents/actor-901.pt" \
  --history "$history_model" --seed 901 --start 60804 --out "$out/probe-901"
python -m benchmarks.diagnostics.team_critic_probe --parent "$parents/actor-907.pt" \
  --history "$history_model" --seed 907 --start 65202 --out "$out/probe-907"
python -m benchmarks.training.team_critic_pilot --parents "$parents" --history "$history_model" \
  --probes "$out" --train-start 69600 --eval-start 70000 --out "$out/pilot"
```

前两条命令固定 Actor，同轨迹比较回报预测和策略梯度。第三条命令冻结 Critic，按动作概率采样短训，评测时取最高概率动作。此试验独立于整局参数探索，未续用长训优化器。各组 `metrics.json` 记录训练和晋级检查，`pilot/comparison.json` 给出同牌换边的组间分差。复用这些牌局只用于复现。

### 应牌决策复盘与单参数训练

复盘使用第 55 节重训的第 28 批检查点，以及第 58 节按座位记录的头家和比分。两个版本首次选择不同动作时，分别用两套冻结模型从两种动作续打。程序会核对两条原始路径的头家座位和分差。新牌试验只根据当前可见信息区分头家出现前响应对手和其他决策，同一场景下三位队友使用相同模型。

```bash
base=data/training
main=$base/mac-parameter-long1-20261230
confirm=$base/mac-parameter-long1-confirm-20261230
fresh=$base/mac-peer-opponent-20261230
records=$base/mac-team-critic-20261230/rule-deals.json
out=$base/first-choice-replay
python -m benchmarks.diagnostics.first_choice --parent "$main" --candidate "$fresh/main-fresh" \
  --records "$records" --seeds 901 907 --out "$out/main"
python -m benchmarks.diagnostics.first_choice --parent "$confirm" --candidate "$fresh/confirm-fresh" \
  --records "$records" --seeds 911 919 --out "$out/confirm"
python -m benchmarks.diagnostics.response_probe --parent "$main" --confirm-parent "$confirm" \
  --candidates "$fresh" --start 70404 --out "$out/responses"
```

第 62 节在第 12 批快照上加 `--response-rank-only`，只扰动和更新 `context_weights[2, 1]`。这个系数影响整局响应对手时的关键点数评分，方向和幅度由团队回报学习。其他动作评分系数冻结，价值更新照常进行。去掉该参数可按原方案训练，请使用独立输出目录。

```bash
history_model=$base/mac-hidden-baseline-20261229/control-901-step480.pt
python -m benchmarks.training.parameter_pilot --continue-from "$main" --history "$history_model" \
  --response-rank-only --seeds 901 907 --train-start 71200 --eval-start 72400 --out "$out/rank-main"
python -m benchmarks.training.parameter_pilot --continue-from "$confirm" --history "$history_model" \
  --response-rank-only --seeds 911 919 --train-start 72800 --eval-start 74000 --out "$out/rank-confirm"
```

### 余牌结构与单张数短训

第 63～64 节用行动者自己的手牌分析首次改选，再固定出牌类型、关键点数、大小怪各自用量，比较剩余单张数不同的两个选择。单张数指余牌中恰有一张的普通点数个数，不计怪。复现需要第 12 批父模型、第 55 节重训模型和第 59 节的两份 `games.json`。

```bash
base=data/training
main=$base/mac-parameter-long1-20261230
confirm=$base/mac-parameter-long1-confirm-20261230
fresh=$base/mac-peer-opponent-20261230
out=$base/hand-shape-replay
python -m benchmarks.diagnostics.hand_shape_probe --parent "$main" --confirm-parent "$confirm" \
  --candidates "$fresh" --archive "$base/mac-first-choice-20261230" --start 74400 --out "$out"
python -m benchmarks.diagnostics.matched_singles --parent "$main" --confirm-parent "$confirm" \
  --candidates "$fresh" --start 74802 --out "$out/matched"
```

第 65 节冻结第 12 批网络。头家出现前响应对手时，给每个合法动作的原始评分加上「学习到的系数 × 出牌后单张数的变化」。每局三名队友采用同一个系数。过牌的变化量为零，仍参加排序。每轮四批，输出 `metrics.json` 内的 `weights` 按种子记录最终系数，`parent` 指向配套网络目录。这个实验不改动原检查点格式和默认推理入口。

```bash
history_model=$base/mac-hidden-baseline-20261229/control-901-step480.pt
python -m benchmarks.training.singleton_pilot --parent "$main" --history "$history_model" \
  --seeds 901 907 --train-start 75102 --eval-start 75504 --out "$out/pilot-main"
python -m benchmarks.training.singleton_pilot --parent "$confirm" --history "$history_model" \
  --seeds 911 919 --train-start 76002 --eval-start 76404 --out "$out/pilot-confirm"
```

### 单张数对照与续训

默认使用单系数。加 `--split-singletons` 可分别学习出牌大小和实体牌组合的系数，顺序为 `[strength, cards]`。按牌型和关键点数分组，过牌单独成组。第一项决定每组的最高分，第二项决定组内相对得分。两项相等时每个动作的得分与单系数模式完全一致。训练和评测均保留全部合法动作。

复现第 67 节时，两种方案共享训练发牌、队伍、对手和评测牌。使用上节定义的 `base`、`main`、`confirm` 和 `history_model`。

```bash
out=$base/split-singleton-replay
for mode in single split; do
  extra=()
  if [ "$mode" = split ]; then extra=(--split-singletons); fi
  python -m benchmarks.training.singleton_pilot --parent "$main" --history "$history_model" \
    --seeds 901 907 --train-start 77202 --eval-start 77604 "${extra[@]}" --out "$out/$mode-main"
  python -m benchmarks.training.singleton_pilot --parent "$confirm" --history "$history_model" \
    --seeds 911 919 --train-start 78000 --eval-start 78402 "${extra[@]}" --out "$out/$mode-confirm"
done
```

第 69 节从单系数第 4 批继续。程序从 `metrics.json` 重放梯度，逐批核对系数，恢复 Adam 状态。每个种子冻结上一轮的系数，作为本轮训练对手和评测对照。每轮新增批数为上轮的两倍，同一轮中断后可原命令恢复 `progress-<种子>.json`。双系数续训需保留 `--split-singletons`。不同轮次用独立目录，训练和验收发牌避开此前已用范围，独立诊断使用的范围需另行排除。

```bash
python -m benchmarks.training.singleton_pilot --continue-from "$out/single-main" --history "$history_model" \
  --seeds 901 907 --train-start 79002 --eval-start 79602 --out "$out/long-main"
python -m benchmarks.training.singleton_pilot --continue-from "$out/single-confirm" --history "$history_model" \
  --seeds 911 919 --train-start 80004 --eval-start 80604 --out "$out/long-confirm"
```

当前回退点是 `single-main` 和 `single-confirm` 的 `metrics.json`。使用 `weights` 中对应种子的系数和 `parent` 指向的 `actor-<种子>.pt` 构造 `SingletonPolicy`。基础网络检查点和默认推理接口保持不变。

### B2 加入 H1 对手的短训

从上节的 `single-main`、`single-confirm` 恢复第 4 批单张数系数和 Adam 状态，另需指标中 `parent` 和 `history` 指向的模型文件。冻结基础网络，只用三名队友共享的团队终局分差更新单张数系数。训练程序同时跑两组，复现时用新的输出目录。

```bash
base=data/training
out="$base/b2-h1-pool-replay"
python -m benchmarks.training.h1_pool --singleton "$base/mac-split-singleton-20261230" \
  --train-start 90402 --eval-start 91602 --workers 6 --out "$out"
python -m benchmarks.arena.h1_pool --root "$out" --workers 6
```

每个种子续训 8 批，每批 64 局。对照组 `control` 原样使用父模型、历史网络、H0，分别占 24、20、20 局。实验组 `mixed` 增加 H1，四类各 16 局。每个种子的两组使用相同发牌、队伍、首发座位和正反扰动。主组与复现组各用连续 512 副不同的牌。训练中断后用原命令恢复，评测目录 `arena` 须尚不存在。

评测从 `--eval-start` 开始，每隔 198 个编号取 48 副牌，各副换边。前两批比较父模型、两组末轮策略及固定对手，后两批单独测 H1 和未参加训练的 H2。查看 `arena/metrics.json` 的 `combined.combined`，其中 `mixed/parent` 和 `mixed/control` 为直接对战分差，`control_gain` 为实验组相对对照组在 H0、历史网络上的等权增益。另看 `h2.combined.gain/h2` 和两组 `groups.*.checks`。区间以发牌为单位，正值有利于实验组。

### B2 重置 Adam 与首次分歧复盘

复用上节两个入口，训练和评测都加 `--reset-adam`。两组均使用原训练对手池，保留第 4 批的单张数系数。实验组 `reset` 在第 5 批开始前一次性清空 Adam 的两个矩估计和计步，对照组 `control` 继承原状态。两组共用全局批号和探索随机数，各自根据实际对局更新。重启时按日志重建优化器，未完成的批次重跑。

```bash
base=data/training
out="$base/b2-adam-replay"
python -m benchmarks.training.h1_pool --singleton "$base/mac-split-singleton-20261230" \
  --reset-adam --train-start 92400 --eval-start 93600 --workers 6 --out "$out"
python -m benchmarks.arena.h1_pool --root "$out" --reset-adam --workers 6
```

在 `arena/metrics.json` 中查看 `reset/control`、`reset/parent` 和 `control_gain`，分别为重置版直接对继承版、直接对第 4 批、在固定对手组相对继承版的增益。

另可独立复盘第 70 节的单系数续训。需要其 `single-main`、`single-confirm` 训练日志及基础网络。命令生成 192 副牌的逐局记录和分组统计。`first` 只改第一次分歧动作，后续交回第 4 批。`whole` 使用整局续训策略。两者均相对第 4 批计算分差。

```bash
python -m benchmarks.diagnostics.singleton_forks --source data/training/mac-pass-score-20261230 \
  --start 94404 --workers 6 --out data/training/singleton-forks-replay
```

### B2 新增动作评分层

在第 67 节模型上冻结基础网络和单张数系数。将状态和动作嵌入逐元素相乘，减去同局面合法动作的均值，再按每个动作的向量长度归一化。用 128 个从零开始的权重线性打分，加回原策略。作用于全部合法候选，包括过牌。默认模型推理保持不变。

训练和评测都加 `--residual`，使用新的输出目录。实验组只训练新增权重，对照组按原方案继续训练单张数系数。评测中的 `residual/parent`、`residual/control` 分别表示实验组对第 4 批和同预算对照的直接分差。实验组的 `metrics.json` 在各模型种子的 `weights` 中保存冻结系数和新增权重，加载时还需要 `parent` 指向的网络。

```bash
base=data/training
out="$base/b2-action-residual-replay"
python -m benchmarks.training.h1_pool --singleton "$base/mac-split-singleton-20261230" \
  --residual --train-start 94800 --eval-start 96000 --workers 6 --out "$out"
python -m benchmarks.arena.h1_pool --root "$out" --residual --workers 6
python -m benchmarks.arena.replay --residual "$out" --model-seed 901 --seed 17
```

可选诊断只重放对局，不更新参数。第一条命令补齐训练牌上的反向扰动，比较同牌和不同牌估计的梯度差异。后面三组对战在 H0 评测牌上分别交换领出、队友控牌和对手控牌时的整套决策。

```bash
python -m benchmarks.diagnostics.residual_pairs --root "$out" --workers 4
for part in lead teammate opponent; do
  python -m benchmarks.diagnostics.response_probe --residual "$out" --focus "$part" \
    --out "$out/cross-$part"
done
```

### B2 同牌与异牌短训

训练与评测都加 `--same-deal`。两组都冻结第 67 节第 4 批，从零训练同一结构的动作评分层。每批 32 个扰动方向各打两局，正向都用前 32 副牌。负向在 `paired` 组重用对应正向牌，在 `control` 组使用后 32 副牌。两组使用相同的扰动方向、队别和对手。只评第 12 批。`paired/parent` 和 `paired/control` 分别为同牌组直接对第 4 批和异牌组的分差。

在 Windows PowerShell 中从仓库根目录复现第 91 节，需保留第 67 节的指标、父网络和历史对手。使用新输出目录，原参数重跑训练可以从进度文件恢复，评测需要尚未创建的 `arena` 子目录。

```powershell
$py = ".\.venv\Scripts\python.exe"
$out = "data/training/b2-same-deal-replay"
& $py -X utf8 -m benchmarks.training.h1_pool --singleton data/training/mac-split-singleton-20261230 --same-deal --train-start 97200 --eval-start 98400 --workers 8 --out $out
& $py -X utf8 -m benchmarks.arena.h1_pool --root $out --same-deal --workers 8
```

### B2 评分层倍率诊断

第 92 节读取第 91 节的末批权重和训练记录。冻结基础网络与单张数系数，比较新增评分权重的 0、0.1、0.25、0.5、1、−0.25 倍。复用训练牌，仅作诊断。

```powershell
$root = "data/training/win-b2-same-deal-20261231"
& .\.venv\Scripts\python.exe -X utf8 -m benchmarks.diagnostics.residual_scale --root $root --out data/training/b2-residual-scale-replay --workers 8
```

请使用新的输出目录。`games.json` 记录逐局分差和改选次数，`metrics.json` 中的 `gain` 为相对零倍率的增益，`direction` 为正 0.25 倍减负 0.25 倍的分差。数组依次为均值和 95% 配对区间的两个端点。

### B2 单批更新交叉验证

第 93 节从第 91 节首批记录恢复零初始化的动作评分层。前后各 32 副训练牌分别估计一次 Adam 更新，只将该步的正负四分之一用在另一半牌上，与零更新换边比较。保持基础网络和单张数系数不变。

```powershell
$root = "data/training/win-b2-same-deal-20261231"
& .\.venv\Scripts\python.exe -X utf8 -m benchmarks.diagnostics.residual_cross --root $root --out data/training/b2-residual-cross-replay --workers 8
```

使用新的输出目录。`updates.json` 保存补跑记录、梯度和完整首步，`games.json` 保存逐局分差。`metrics.json` 中 `pool` 沿用训练对手，`h0` 固定对 H0。`forward`、`reverse` 分别是正向、反向相对零更新的增益，`direction` 为正向减反向。数组依次为均值与按发牌重采样的 95% 区间端点。

### B2 等长度负梯度对照

第 94 节读取第 93 节的 `updates.json`、`games.json`、`metrics.json`，以及其中记录的第 91 节目录和模型。把每份负梯度缩放到对应 Adam 首步四分之一的长度，沿用 A、B 两半牌交叉验证。直接复用零更新和 Adam 正向的逐局分差，只补跑负梯度。

```powershell
$source = "data/training/win-b2-residual-cross-20261231"
& .\.venv\Scripts\python.exe -X utf8 -m benchmarks.diagnostics.residual_gradient --source $source --out data/training/b2-residual-gradient-replay --workers 8
```

使用新的输出目录。`deltas.json` 保存实际使用的负梯度向量，`games.json` 保存三种策略的逐局分差。`metrics.json` 中 `raw_minus_zero` 和 `raw_minus_adam` 分别是负梯度相对零更新和 Adam 的平均增益与 95% 配对区间。

### B2 扰动方向稳定性

第 95 节从第 94 节结果目录读取记录，沿用第 91、93 节的训练牌、对手和模型。每个种子在 A、B 两半牌上分别比较 32、64、128 对扰动。每档用两套互不重叠的方向样本，先平均梯度，再缩放到第 94 节的更新长度，换到另一半牌验证。零更新和第一套 32 对的对局直接复用。

```powershell
$source = "data/training/win-b2-residual-gradient-20261231"
& .\.venv\Scripts\python.exe -X utf8 -m benchmarks.diagnostics.residual_stability --source $source --out data/training/b2-residual-stability-replay --workers 8
```

使用新的输出目录。`samples.json` 保存补采的回报和梯度，`deltas.json` 保存两套更新，`games.json` 保存逐局分差。`metrics.json` 中 `mean_cosine` 衡量不同扰动样本的方向一致性，`gain` 和 `vs32` 分别表示相对零更新和 32 对的分差增益及 95% 配对区间，`by_lane` 列出两套更新各自相对零更新的增益。

### B2 低维扰动诊断

第 96 节只复用第 95 节的训练牌。在每个种子的每半组牌上单独拟合主成分，比较 4、8、16 维与 128 维等长度更新在另一半牌上的收益。输出目录须为新目录。

```powershell
$source = "data/training/win-b2-residual-stability-20261231"
& .\.venv\Scripts\python.exe -X utf8 -m benchmarks.diagnostics.residual_pca --source $source --out data/training/b2-pca-replay --workers 8
```

### B2 实体牌点数短训

第 98 节用 `--rank-sum` 冻结第 67 节各自的暗牌网络和单张系数，从零学习一个系数。领出或响应对手时，按候选实际打出的每张牌累加 `(12 - 点数索引) / 10`，再乘以系数加到动作得分。3、2、小王、大王的索引依次为 0、12、13、14。过牌增量为零，接队友时沿用原策略。训练目标仍为本队终局分差除以 8。

在项目根目录执行以下 PowerShell 命令可复现两组短训。需要本地的第 67 节结果、对应网络和历史对手。

```powershell
$py = ".\.venv\Scripts\python.exe"
$base = "data/training/mac-split-singleton-20261230"
$history = "data/training/mac-hidden-baseline-20261229/control-901-step480.pt"
$out = "data/training/b2-rank-sum-replay"
& $py -X utf8 -m benchmarks.training.singleton_pilot --continue-from "$base/single-main" --history $history --rank-sum --train-start 100200 --eval-start 100602 --seeds 901 907 --out "$out/single-main"
& $py -X utf8 -m benchmarks.training.singleton_pilot --continue-from "$base/single-confirm" --history $history --rank-sum --train-start 101202 --eval-start 101604 --seeds 911 919 --out "$out/single-confirm"
& $py -X utf8 -m benchmarks.arena.replay --singleton $out --model-seed 901 --seed 17 --out "$out/replays"
```

同一轮中断后重跑原命令，从 `progress-*.json` 恢复。每组 `metrics.json` 的 `weights` 保存完整系数，`training` 仅记录本轮可训练系数及其梯度，`checks` 给出七项验收结果。保留原网络文件。下一轮继续带 `--rank-sum`，将 `--continue-from` 指向本轮对应组目录，另设新输出目录和互不重叠的新牌段。程序恢复点数系数的 Adam 状态，按第 5～12 批训练，每批 64 副，每组评测从指定起点和起点加 200 处各取 48 副。两组之间也需分开发牌。

### B2 第 12 批训练与独立复测

第 99 节直接续训点数系数。第 101 节从相同的第 4 批另开分支，冻结点数系数，增加 `--split-cost`，只训练拆牌代价。领出或响应对手时，每种只打出一部分的实体点数扣一次代价。新系数从零开始，独立初始化 Adam，沿用全局批号 5～12。下列命令在项目根目录运行，需要第 98 节两组结果及其依赖的网络文件。

```powershell
$py = ".\.venv\Scripts\python.exe"
$parent = "data/training/win-b2-rank-sum-20261231"
$history = "data/training/mac-hidden-baseline-20261229/control-901-step480.pt"
$rank = "data/training/b2-rank-long-replay"
$cost = "data/training/b2-split-cost-replay"
& $py -X utf8 -m benchmarks.training.singleton_pilot --rank-sum --continue-from "$parent/single-main" --history $history --seeds 901 907 --train-start 103002 --eval-start 103602 --out "$rank/single-main"
& $py -X utf8 -m benchmarks.training.singleton_pilot --rank-sum --continue-from "$parent/single-confirm" --history $history --seeds 911 919 --train-start 104004 --eval-start 104604 --out "$rank/single-confirm"
& $py -X utf8 -m benchmarks.arena.rank_holdout --root $rank --starts 105006 105204
& $py -X utf8 -m benchmarks.training.singleton_pilot --rank-sum --split-cost --continue-from "$parent/single-main" --history $history --seeds 901 907 --train-start 106002 --eval-start 106602 --out "$cost/single-main"
& $py -X utf8 -m benchmarks.training.singleton_pilot --rank-sum --split-cost --continue-from "$parent/single-confirm" --history $history --seeds 911 919 --train-start 107004 --eval-start 107604 --out "$cost/single-confirm"
& $py -X utf8 -m benchmarks.arena.rank_holdout --root $cost --starts 108006 108204
& $py -X utf8 -m benchmarks.arena.rank_recheck --root $cost --starts 109002 109202 110004 110204 --holdout 108006 108204
```

`rank_holdout` 固定两组各自的初始和末批系数，按 H1、H2 的顺序各用 48 副新牌。第 102 节的 `rank_recheck` 只评测一次，两组各两批 48 副。它在 `recheck/metrics.json` 中分别记录独立复测（`independent`）和保留首测的合并结果（`pooled`），不会覆盖首次验收。留出和复测均要求使用新的输出子目录。续训时保留该轮完整目录，以便排除留出和复测牌。其他分支用过的牌也要另行避开。

### B2 拆牌代价第 13～28 批

从第 101 节拆牌版的两个组目录分别恢复第 12 批。保留第 102 节复测目录和留出对手的评测记录。旧系数与网络继续冻结，拆牌代价继承此前 8 次 Adam 更新。每种子继续 16 批 × 64 副，正式验收仅用第 28 批。

```powershell
$py = ".\.venv\Scripts\python.exe"
$parent = "data/training/win-b2-split-cost-20270101"
$history = "data/training/mac-hidden-baseline-20261229/control-901-step480.pt"
$out = "data/training/b2-split-cost-long2-replay"
& $py -X utf8 -m benchmarks.training.singleton_pilot --rank-sum --split-cost --continue-from "$parent/single-main" --history $history --seeds 901 907 --train-start 111000 --eval-start 112200 --out "$out/single-main"
& $py -X utf8 -m benchmarks.training.singleton_pilot --rank-sum --split-cost --continue-from "$parent/single-confirm" --history $history --seeds 911 919 --train-start 113004 --eval-start 114204 --out "$out/single-confirm"
& $py -X utf8 -m benchmarks.arena.rank_holdout --root $out --starts 115002 115200 --workers 8
```

两组分别与各自的第 12 批同牌换边比较。H1、H2 各用另外 48 副牌，单独报告。以上发牌只用于复现第 103 节，后续训练与评测须换新牌段。

### B2.1 局面条件化策略学习

[训练入口](benchmarks/training/conditional_pilot.py)从拆牌版第 12 批主组的基础网络和三项系数恢复冻结策略 P。S 学习全局修正量，N8、N128 使用状态嵌入、动作嵌入及拆牌数预测修正量。局内按当前策略采样本队三席的可选动作，整局只用终局团队分差除以 8。每局计算所选动作对数概率之和的梯度，整批按同对手其他牌的平均回报减基线，按局平均。采用 Adam，学习率 0.001，裁剪前的梯度范数与实际更新幅度写入检查点。

在项目根目录运行，需保留第 101 节的 `metrics.json` 及其中引用的基础网络和历史对手。复现请使用单独目录。进程数可按 CPU 和可用内存调整。

```powershell
$py = ".\.venv\Scripts\python.exe"
$parent = "data/training/win-b2-split-cost-20270101/single-main/metrics.json"
$out = "data/training/b21-curve-replay"
foreach ($stage in 256, 1024, 4096, 16384) {
    & $py -X utf8 -m benchmarks.training.conditional_pilot --parent $parent --out $out --target $stage --workers 5
    if ($LASTEXITCODE) { break }
    & $py -X utf8 -m benchmarks.training.conditional_eval --parent $parent --out $out --stage $stage --workers 3
    if ($LASTEXITCODE) { break }
}
```

每个配置及种子的 `progress.pt` 可断点恢复，达到节点时另存 `256.pt` 等快照。发牌从 120000 起，每个种子按牌号、阵营重建随机流，各配置共用相同安排。每 16 局更新的三组贯穿中期，每 64 局更新的 N8、N128 对照截至 1,024 局。[开发评测](benchmarks/training/conditional_eval.py)按节点依次运行，读取上个节点的 `dev-*.json` 计算同牌变化。每次同时运行冻结基线作为零步对照。开发牌 186000～186047 仅供观察曲线。训练牌预留到 185535，正式验收另取新牌。详见[实验设计](docs/training-roadmap.md#局面条件化策略学习)。

### B2.1 训练温度对照

温度 0.3 对照只跑 N8、N128，每 16 局更新一次。复用温度 1 的训练牌、开发牌、种子、对手与冻结父模型，建立独立的输出目录。检查点包含训练温度，跨温度恢复会被拒绝。

```powershell
$py = ".\.venv\Scripts\python.exe"
$parent = "data/training/win-b2-split-cost-20270101/single-main/metrics.json"
$out = "data/training/b21-t03-replay"
& $py -X utf8 -m benchmarks.training.conditional_pilot --parent $parent --out $out --temperature 0.3 --target 16384 --workers 4
if ($LASTEXITCODE -eq 0) {
    foreach ($stage in 256, 1024, 4096, 16384) {
        & $py -X utf8 -m benchmarks.training.conditional_eval --parent $parent --out $out --temperature 0.3 --stage $stage --workers 4
        if ($LASTEXITCODE) { break }
    }
}
```

训练中使用 `softmax(z / T)` 采样，求导使用同一分布的对数概率。贪心评测使用未缩放分数。温度 0.3 的开发评测在所有 48 副牌上同时跑贪心和采样，P 也按相同方式出牌。对手策略不变。`gain` 对 H0 和历史对手等权计算贪心增益，`sample_gain` 和 `greedy_gain` 对 P、H0、历史对手等权，分别比较相同出牌方式下相对 P 的增益。温度 1 的原始评测仍仅采样前 12 副，比较采样结果时须对齐牌段和温度。

### B2.1 离线运行 A128 与 N128 对照

在已有第 107 节完整训练目录的 Windows 电脑上执行。使用本机 `.venv`，不需要联网。请在项目根目录打开 PowerShell，运行一次下列命令。

```powershell
.\scripts\run_b21_action_control.cmd
```

[启动脚本](scripts/run_b21_action_control.cmd)调用[实验程序](benchmarks/training/action_control.py)。保留 `data/training/win-b21-t03-20270101` 的两个 N128 种子快照、`calibration.json` 及第 12 批与历史模型文件。程序核对种子、模型指纹、发牌、对手和温度，复用已经完成的 N128，只从第 12 批训练 A128。新增分支从第一步起屏蔽状态嵌入，拆牌数仍含部分手牌信息。两个种子各训练 16,384 局，每 16 局更新一次，温度 0.3。报告 256、1,024、4,096 和 16,384 局的原始版及去均值版。校准取训练牌 120000～120031，沿用第 109 节规则。四个节点均在 186000～186047 换边测贪心与采样。末节点另在 186336～186527 共 192 副预留开发牌上换边测贪心，单独报告。正式晋级需另取新牌。

预计总计约 1～1.5 小时，取决于机器负载。保持窗口打开并避免系统睡眠。请勿同时启动两份。结果保存到 `data/training/b21-action-control/`。看到 `DONE` 后可分享其中的 `results.zip`，包含汇总、训练统计及配对逐局结果。请在本机保留模型和检查点。报告中的 `N128-minus-A128-centered` 为同牌去均值 N128 减 A128 的差异，`gain` 比较 H0 和历史对手的等权增益，`direct` 比较各自对 P 的分差。压缩包不含模型权重。

训练每 16 局在同一目录写入独立临时文件，关闭文件后替换 `progress.pt`。替换遇到权限错误时最多尝试 8 次。若持续失败，终端会打印已写完的临时副本路径。保留现场，确认原进程已结束、目录可写后重新执行同一命令。脚本只从已成功保存的 `progress.pt` 恢复，按原发牌与采样流重算未提交的批次，并复用已完成的整组评测。无需手动改名或覆盖检查点。

仅需检查环境时可加 `--smoke`。小规模试跑使用独立的 `b21-action-smoke` 目录，不会参与正式对照。

### B2.1 A128 与 N128 对照结果

对照已完成，结果保存在 `data/training/b21-action-control/`。训练脚本从温度 0.3 的 N128 实验恢复四个参考快照，两个种子各完成 16,384 局，再从第 12 批独立训练 A128。完整目录需保留 `win-b21-t03-20270101` 与第 12 批检查点。

最终 192 副开发牌上，N128 减 A128 的贪心固定对手增益为 −0.021 [−0.085, 0.039] 分/局，直接分差为 +0.053 [−0.070, 0.177]。去均值后分别为 −0.001 [−0.072, 0.074] 和 −0.046 [−0.181, 0.087]。尚未发现局面嵌入的额外收益。两模型均未晋级。

[完整结果包](data/training/b21-action-control/results.zip) · [逐局总结](data/training/b21-action-control/summary.json) · [交互曲线](data/training/b21-action-control/curves.html) · [第 111～112 节实验记录](docs/training-progress.md#111-b21-a128-与-n128-完整训练对照--2027-01-01)

### B2.2 离线运行 I128 交互对照

在项目根目录的 PowerShell 中运行[启动脚本](scripts/run_b22_interaction.cmd)，预计约 1～2 小时，取决于机器负载。

```powershell
.\scripts\run_b22_interaction.cmd
```

保留本机第 12 批、历史对手、`win-b21-t03-20270101` 和 `b21-action-control` 下的模型与报告。脚本检查 A128、N128 四个节点的快照与指纹，两个种子各从第 12 批新训 I128 16,384 局。诊断用的拟合权重不会载入。每 16 局保存并更新一次，温度 0.3，奖励仍为终局团队分差除以 8。请避免睡眠或重复启动。若中断，等原进程退出后重跑同一命令，自动读取 `progress.pt` 并复用完整评测组。可加 `--smoke` 在独立目录试跑。

程序按 B2.1 的训练牌校准，在 256、1,024、4,096、16,384 局对比原始和去均值版本。每个节点在相同的 48 副开发牌上换边测贪心与采样，末节点另在 186528～186719 的 192 副开发牌上换边测贪心。重点看 `final-192` 的 `I128-minus-A128-centered` 和 `I128-minus-N128-centered`。其中 `gain` 衡量固定对手组的增益差，`direct` 衡量对第 12 批的分差变化。各项依次给出均值和 95% 配对区间的下、上限。

看到 `DONE` 后分享 `data/training/b22-interaction-control/results.zip` 即可。包内有训练统计、交互诊断、逐局评测和汇总，模型和断点留在本机。本轮不会自动晋级。

本轮已经完成。去均值 I128 在 192 副开发牌上直接对第 12 批领先 0.289 分/局，固定对手增益为 +0.096 [−0.017, +0.207]。后期追加训练没有带来跨种子一致的增益。[交互曲线](data/training/b22-interaction-control/curves.html) · [冻结复核](data/training/b22-interaction-control/frozen.json)

### B2.3 离线运行 I128 训练温度对照

从项目根目录运行[脚本](scripts/run_b23_temperature.cmd)，预计约 50～90 分钟，视机器负载而定。

```powershell
.\scripts\run_b23_temperature.cmd
```

保留第 12 批、历史模型及 `data/training/b22-interaction-control` 的训练报告与四节点快照。脚本核对温度 0.3 组（T03）的指纹，只从第 12 批新训温度 0.1 组（T01）。两种子各 16,384 局，每 16 局更新一次，其余设置沿用 B2.2。两组都报告原始和去均值策略。四节点在固定 48 副开发牌上测贪心和统一温度 0.1 的采样，最终在 186720～186911 额外 192 副开发牌上测贪心。主要看 `final-192` 的 `T01-minus-T03` 原始贪心固定对手增益差和对第 12 批的分差变化，去均值对照单列。

避免休眠或并发启动。中断后等进程退出，重跑同一命令恢复。看到 `DONE` 后可分享 `data/training/b23-temperature-control/results.zip`，保留本机模型和断点。可加 `--smoke` 在独立目录试跑。不会自动晋级。

### 过牌得分对照

第 70 节在第 67 节单系数第 4 批的基础上续训。加 `--learn-pass` 后，头家出现前响应对手时，所有出牌仍按单张数变化调整得分，过牌另加一个从零学习的分数。两者与基础网络的动作评分合并排序。没有过牌率目标或强制应牌条件。原单张数参数恢复 Adam 状态，新增参数独立计步。该模式与 `--split-singletons` 互斥。

以下命令从仓库根目录运行。复现需本地训练产物，若已按上节命令重新生成父模型目录，将 `source_dir` 改为对应路径。

```bash
base=data/training
source_dir=$base/mac-split-singleton-20261230
history_model=$base/mac-hidden-baseline-20261229/control-901-step480.pt
out=$base/pass-score-replay
for mode in single pass; do
  extra=()
  if [ "$mode" = pass ]; then extra=(--learn-pass); fi
  python -m benchmarks.training.singleton_pilot --continue-from "$source_dir/single-main" \
    --history "$history_model" --seeds 901 907 --train-start 81000 --eval-start 81600 \
    "${extra[@]}" --out "$out/$mode-main"
  python -m benchmarks.training.singleton_pilot --continue-from "$source_dir/single-confirm" \
    --history "$history_model" --seeds 911 919 --train-start 82002 --eval-start 82602 \
    "${extra[@]}" --out "$out/$mode-confirm"
done
```

联合训练时 `weights` 按种子保存含 `singleton`、`pass` 的字典，可直接传给 `SingletonPolicy`。再次续训此模式需保留 `--learn-pass`。未开启新选项时沿用原权重格式。

### 策略梯度诊断

以下命令使用同一个暗牌父模型重复采样，比较同牌和换牌后的策略梯度。全程不执行优化器更新。输出包括逐局回报与决策数、梯度内积矩阵和统计汇总。

```bash
python -m benchmarks.diagnostics.gradient_probe \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --out data/training/gradient-replay
```

复现第 38 节时，在原 `actor_critic_pilot.py` 命令中改用新目录，增加 `--opponent-baseline --eval-start 39200`，沿用共享动作偏置。该选项用同批中面对同一对手的其他发牌的平均回报计算策略优势，每副牌等权，排除当前局。价值头仍拟合本队实际终局分差。对手标识仅用于训练时分组，网络输入和出牌方式保持不变。

第 39 节使用另一新目录和 `--opponent-baseline --seeds 911 919 --train-start 39600 --eval-start 40000`。两个训练种子必须不同，256 副训练牌与两批评测牌不能重叠。复用输出目录时会检查训练起始发牌和基线设置。

第 46 节用独立发牌拟合仅观察当前玩家可见信息的价值网络。以下命令冻结出牌策略，在另 32 批、每批 64 局上比较原基线和加入价值预测后的均方误差及策略梯度方差。

```bash
python -m benchmarks.diagnostics.critic_probe \
  --parent data/training/mac-hidden-baseline-20261229/masked-907.pt \
  --history data/training/mac-hidden-baseline-20261229/control-901-step480.pt \
  --out data/training/critic-replay
```

### 分支续打与策略梯度方差

复现[实验记录](docs/training-progress.md)第 45 节时，使用同一暗牌父模型和历史对手。程序在 CPU 上运行四个进程，不更新模型，使用从 40800 开始的 48 批发牌，每批 64 局，相邻起点间隔 66。

```bash
python -m benchmarks.diagnostics.branch_probe \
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
python -m benchmarks.arena.policy_consensus \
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
