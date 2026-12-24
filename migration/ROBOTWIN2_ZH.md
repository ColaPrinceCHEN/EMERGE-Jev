# RoboTwin 2.0 双卡训练与评测

可复用已有 Jev Python 环境，首次使用仍需运行 RoboTwin 安装脚本。示例使用物理卡 2 和 6，按 `nvidia-smi` 修改。脚本自动读取 `configs/machine.env`，也支持在已激活的 Jev 环境里运行。

## 1. 新服务器安装

准备 Linux、NVIDIA 驱动、Vulkan、Git、curl、tar、zstd 和 Python 3.11。完整仿真还需要 C++ 编译器和 CUDA 12.4 开发工具包，以便编译 cuRobo。将下面的 `CUDA_HOME` 换为本机安装位置。

```bash
git clone git@github.com:ColaPrinceCHEN/EMERGE-Jev.git
cd EMERGE-Jev
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model]' uv huggingface_hub
hf auth login
export CUDA_HOME=/usr/local/cuda-12.4
bash scripts/setup_robotwin2.sh
```

只训练 Jev 时可先用 `bash scripts/setup_robotwin2.sh --train-only`。完整安装会另建 `.venv-robotwin-sim` 和 `.venv-robotwin-policy`，将 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) 和 cuRobo 安装到 `third_party/RoboTwin`。脚本按 `configs/robotwin2.lock.json` 下载并校验[原始 Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)、[演示与仿真资产](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)、[双臂 π0.5](https://huggingface.co/SidneyXie/pi05_robotwin) 及分词器。中断后重跑安装命令即可续传。演示保留在 `data/robotwin2`，读取时直接打开 ZIP 中的 HDF5。π0.5 存放在 `checkpoints/pi05_robotwin`。

训练底座优先使用 `EMERGE_JEV_MODEL_PATH`，否则使用 `EMERGE_MODEL_ROOT` 下的 `Qwen3-1.7B`，默认目录为 `checkpoints/Qwen3-1.7B`。安装和训练均校验锁定版本。旧版迁移实验保留在原目录，独立训练使用新目录。

### 远程安装和断点续传

在服务器的独立终端打开或重新接入同一个 tmux 会话。若已经能看到下载输出，直接查看进度即可。先按 Ctrl+B，再按 D 可以离开会话，下载会继续运行。

```bash
tmux new-session -A -s robotwin
```

首次运行或旧安装命令已退出时，在该会话的仓库根目录执行下面的命令。

```bash
bash scripts/setup_robotwin2.sh --train-only --workers 2
```

安装脚本通过 flock 防止重复运行。脚本默认同时下载两个文件。遇到传输中断会按现有 `.partial` 文件的字节数续传，每次取得进展都会重新计算重试次数。连续 16 次无进展、无法写入或校验失败时，脚本报错并保留已有文件。大小和 SHA-256 均通过后才发布正式文件。可在另一个终端用 `du -sh data/robotwin2` 查看占用空间。

使用 VS Code Remote-SSH 时，在本机 SSH 配置中找到连接该服务器的 Host 段，加入以下两行并重新连接。它们能缓解空闲断开，无法保证网络故障期间连接持续可用。

```sshconfig
    ServerAliveInterval 15
    ServerAliveCountMax 20
```

## 2. 训练 Jev

```bash
bash scripts/run_robotwin2_stage1.sh --gpus 2 6 --check-only
bash scripts/run_robotwin2_stage1.sh --gpus 2 6
```

首条命令检查文件并抽查每个任务的观测。第二条在首卡运行本地 Qwen3-VL-8B 教师。默认先标注 4 条训练演示。通过检查的 48 条训练决策发布后，双卡训练即可启动。后台继续标注剩余 2246 条训练演示，期间穿插标注 250 条开发演示。两组演示按预先固定的编号隔离。启动时两张卡分别需有 40 GiB 可用显存，首卡按加载教师后的余量计算。训练等待新样本时不会反复读取已发布的开头部分。标注中断后重跑原命令即可。加 `--prepare-only` 可单独生成数据，加 `--teacher-device cpu` 可用 CPU 标注。加 `--smoke` 在独立目录用 2 条训练和 1 条验证演示试跑 6 步。

| 项目 | 默认设置 |
| --- | --- |
| 初始化 | 从原始 Qwen3-1.7B 独立训练 Jev，新建优化器。π0.5 仅用于仿真评测 |
| 数据 | 50 个任务，每个任务 50 条 Clean 演示，编号 0–44 训练，45–49 验证 |
| 监督 | 每局均匀取 4 帧，每帧标注完成、恢复、技能选择，训练 27,000 条，验证 3,000 条 |
| 训练 | seed 7，一遍，全局批量 4，共 6,750 步，学习率 1e-5 |
| 目标 | Stage 1 原有评分损失加 0.1 倍选项交叉熵，缓解选错且置信度过高导致的梯度消失 |
| 保存 | 每 500 步保存并保留最近一个中间检查点，最后另存完整检查点 |

演示没有逐帧的仿真成功标记。教师看三路图像，判断完成状态和技能，并报告可见问题。对未完成的任务，当教师报告目标不可见、抓取失败或物体滑落时，标为需要恢复并选择重新规划。教师判断完成时选择核验。图像描述和问题类别只供审查，不进入 Jev 的输入。Clean 演示主要是成功轨迹，真实失败恢复的监督可能较少。

在 `artifacts/robotwin2-qwen-formal/ready.json` 查看标签分布。每 500 步离线验证至多 150 条决策。每个任务首条开发演示都就绪后可用预览集，全部开发演示就绪后切换为正式验证集。两者都覆盖每个任务的三个节点，未就绪时跳过该轮。整局成功率需要另跑仿真。评测配置和训练配置在 `configs/robotwin2-experiment.json`，如需复现原始 Stage 1 目标，可将 `stage1_ce_weight` 设为 0 并指定新的工作目录。

在工作目录的 `labels.log` 查看标注进度。`online-ready.json` 表示已备齐首批样本，`ready.json` 表示所有标注完成。训练开始后查看进度，最后一行的 `step` 为当前步数。

```bash
RUN=$(cat artifacts/robotwin2-qwen-formal/latest-training-path.txt)
tail -f "$RUN/updates.jsonl"
```

如训练中断，保留原工作目录和配置，用含 `training.pt` 的中间检查点恢复。下面的命令适用于至少完成一次定期保存的运行。

```bash
RUN=$(cat artifacts/robotwin2-qwen-formal/latest-training-path.txt)
LAST=$(find "$RUN" -maxdepth 1 -type d -name 'checkpoint-*' | sort | tail -1)
test -f "$LAST/training.pt" && bash scripts/run_robotwin2_stage1.sh --gpus 2 6 --resume "$LAST"
```

## 3. 评测与对照

```bash
RUN=$(cat artifacts/robotwin2-qwen-formal/latest-training-path.txt)
bash scripts/run_robotwin2_eval.sh --gpus 2 6 --checkpoint "$RUN/checkpoint" --smoke --scene clean
bash scripts/run_robotwin2_eval.sh --gpus 2 6 --checkpoint "$RUN/checkpoint" --work-dir artifacts/robotwin2-after
bash scripts/run_robotwin2_eval.sh --gpus 2 6 --mode policy --work-dir artifacts/robotwin2-policy
```

首条评测跑一局敲方块。完整评测用相同的任务、场景、指令生成规则和种子比较 Jev 与独立 π0.5。Jev 评测省略 `--checkpoint` 时读取最近一次 RoboTwin 正式运行的最终权重。自定义工作目录请显式指定权重。默认按专家可完成的场景筛选种子，用 unseen 指令，在 Clean 和 Randomized 各测 50 个任务，每任务每场景 10 局，合计 1,000 局。可用 `--trials-per-task 100` 扩展到 10,000 局，或用 `--task adjust_bottle --scene randomized` 指定子集。每组实验固定一个 `--work-dir`，中断后原命令跳过已落盘的局。

首卡执行仿真和 π0.5，第二张卡运行 Jev。独立 π0.5 对照只用首卡。策略读取头部与双腕 RGB、14 维关节状态和指令，返回 50 步绝对关节目标。Jev 读取指令、关节状态与三个视角的分区颜色摘要。Harness 将技能映射为执行 50 步、10 步后重新规划、3 步后再次核验。完成或恢复置信度高时可缩短动作段。此适配使用双臂策略重新观测与规划，未接入 LIBERO 专用的 SAM3 和 VGGT 工具。仅以仿真的 `eval_success` 判成功，沿用各任务步数上限。

工作目录下的 `summary.json` 汇总成功率、成功局平均耗时、动作步数、模型调用次数和模型用时。`validation` 下逐局保存 `result.json` 和 Jev 决策记录。耗时从首个观测前计到结束，包含推理和执行，排除服务加载、专家筛选与场景重建。发布结果时应报告评测局数、指令类型和策略训练数据。该 π0.5 的模型卡记录了 27,500 条训练轨迹，不能将整套系统标注为仅用 2,500 条 Clean 演示训练。
