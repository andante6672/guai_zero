# B2.5 多局并行与训练吞吐

B2.5 只改变计算调度和数据传递。基线和实验组都从第 12 批的两个父模型出发，宽度默认 1024。901 和 907 各有自己的网络和 Adam。每个种子用同一版权重采完 64 局，按固定对手分组计算优势，每 8 局累积一次梯度，每 64 局只更新一次。温度 0.1，奖励为终局团队分差除以 8，强制动作不参与梯度。发牌、对手、隐藏信息边界及评测逻辑沿用 B2.4。

## 在 Linux 上测试 4070 Ti SUPER

以下以 Ubuntu 24.04 x86_64 为例。使用 Python 3.12 和 [PyTorch 2.11.0 的 CUDA 12.8 安装源](https://pytorch.org/get-started/previous-versions/)，建议 NVIDIA 驱动 570.26 或更新，见 [CUDA 12.8 驱动版本表](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)。先确认 `nvidia-smi` 能识别显卡。

将 `b25-portable.zip` 解压到新目录，或在已检出本次提交的仓库根目录解压 `b24-inputs.zip`。二者包含相同的四个数据文件。以下命令均在含有 `src`、`benchmarks` 和 `data` 的根目录执行。

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'numpy>=1.24'
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda").item())'
```

确认打印出目标显卡名称和 1.0 后执行测试。重新打开终端时也从根目录执行下面的命令。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m benchmarks.training.throughput --device cuda --matrix
```

容器中请用 `df -h /dev/shm` 检查共享内存。仅两块动作缓冲合计约 130 MiB，建议给容器至少 1 GiB 共享内存。测试参数和结果文件与 Windows 相同。

## 在 Windows 上测试 4070 Ti SUPER

将 [b25-portable.zip](../data/training/b25-portable.zip) 解压到新的可写目录，准备好 64 位 Python 3.12 和 NVIDIA 驱动。首次安装依赖需要联网。在解压根目录打开 PowerShell 执行

```powershell
.\scripts\run_b25_4070.cmd
```

脚本复用 B2.4 环境准备逻辑，新环境安装 NumPy 和 PyTorch 2.11.0 cu128，已有环境不替换依赖。CUDA 不可用会退出，请检查驱动和虚拟环境是否安装了 CPU 版 PyTorch。内存吃紧时可追加 `--workers 10` 限制最大进程数。只需短测时可追加 `--rounds 1`。请关闭其他占用大量 CPU/GPU 的程序，保持供电，避免睡眠。

- 初筛采用系统调度，依次试 6、10、14、18 个工作进程，限制在可用逻辑处理器数以内。每档跑五种配置各一轮。识别出 P/E 核后，对最快的进程数另测一次分组绑定。初筛按轨迹完全匹配的最快配置选择复测进程数，单轮选择有噪声。
- 复测默认三轮，各轮包含基线、两种本地优化和两种合批模式。每种合批模式分别试 20/8/0.5、32/16/1、64/32/1、64/32/2、64/64/3，依次为活跃局上限、请求数上限、首个请求的等待预算（毫秒）。每轮 13 组，每组两个种子共 128 局，实际反传并更新两次。四档加一次分组时共 8,192 局计时样本，另有预热和分析。不会启动长训或保留基准测试产生的权重。
- 等待最后的 **MATRIX DONE**。请返回该行指向的整个 `data/training/b25-bench-日期时间/results.zip`。内含 matrix.json、每一档的 benchmark.json 和可用时的 gpu.csv。中间的 DONE 仅代表单档完成。若中断，已完成的单档及当前已写入的 benchmark.json 仍可分析，重跑会建立新目录。

从源码重新打包用 `.\.venv\Scripts\python.exe scripts\pack_b25.py`。压缩包内 B25-SHA256.txt 列出全部源文件与输入的校验值。四个未纳入 Git 的数据文件为第 12 批 single-main/metrics.json、其中 parent 指向的 actor-901.pt、actor-907.pt，以及 history 指向的冻结模型。无需复制长训断点或整份 data 目录。

## 单独测试与训练

```powershell
.\scripts\run_b25.cmd --device cpu --workers 6 --rounds 3
.\scripts\run_b25.cmd --device cuda --workers 10 --affinity os --sweep
.\scripts\run_b25.cmd --train --mode full --smoke
```

前两行测试吞吐。第三行只测试保存和评测流程，每个种子两批 16 局。去掉 `--smoke` 并保留 `--train` 才会开始正式批量的探索训练，默认累计 4.5 小时。沿用 B2.4 定时预算和阶段评测，输出在 `data/training/b25-宽度-模式[-smoke]`，再次执行读该目录的 progress.pt。此入口复用 B2.4 的训练牌和开发牌，不用于独立复现。持续训练前先核对目标硬件结果。

| 模式 | 工作进程 | 主进程 |
| --- | --- | --- |
| baseline | 原始 B2.4 采样 | 依次更新 |
| fast | 复用特征、缓存动作分类、共享动作缓冲 | 训练默认交错，可用 --serial 关闭 |
| residual | 多局轮转，冻结策略本地计算 | 合批推理新增网络 |
| full | 多局轮转，规则对手与原有分数修正在本地 | 按角色合批推理新增网络和冻结网络 |

每局只向推理服务提交一个未完成请求，按版本、工作通道、槽位、局号和序号校验。按局号还原训练顺序。共享缓冲容纳每个槽位 4,096 个候选，超长请求回退本地计算，超长轨迹按普通进程通信传递，均保留全部动作。单个推理批默认还限制总候选数为 8,192。模型输入只含行动者观测和合法动作。采样与训练的交错只发生在不同种子之间，两个更新完成后才进入下一轮。

## 如何看结果

计时前预热进程、网络和缓存，各配置从同一轮基线更新前的网络和 Adam 状态出发，只有基线推进至下一轮。计时含采样、轨迹校验摘要、反传和更新，不含启动、独立性能分析、评测或写盘。比较同一机器同一轮的 games_s、decisions_s 和 updates_s。交错时 rollout_s 和 update_s 有重叠。batch_mean 是每次调度收到的请求数，可能分属多个模型。p95_wait_ms 含进程调度和服务排队，可能超过凑批等待预算。显存分配峰值来自 PyTorch，gpu.csv 是整卡采样。parent_peak_mb 仅覆盖主进程。

matched_games 核对终局回报、训练方观测、候选动作特征、候选数和采样下标。max_grad_delta 为裁剪后梯度最大绝对差，max_weight_delta 为单次更新后权重最大绝对差。logp_error 核对采样动作与训练重算的对数概率，达到 0.002 时中止。跨设备浮点误差可能改变采样或贪心结果，若有轨迹分歧，需先核查分歧来源和统计表现。速度排行不能替代等价性检查或棋力验收。
