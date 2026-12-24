# 五个基准的统一评测

在已配置好的服务器上，进入 EMERGE-Jev 仓库根目录，更新当前的 main 分支。脚本自动读取本机的 `configs/machine.env`。请保留本机的路径配置、模型和实验目录。

```bash
git pull --ff-only origin main
bash scripts/run_jev_eval.sh task20 --model all --plan
```

第一次克隆可用 `git clone https://github.com/ColaPrinceCHEN/EMERGE-Jev.git`。Git 只同步代码。两台服务器默认分别保存进度，在另一台机器上运行相同命令会生成相同的测试计划。

## 双卡启动与续测

下面用物理卡 0、1 测 LIBERO-PRO。第一张卡运行 π0.5，第二张卡运行 Jev，LIBERO 的视觉工具也放在第二张卡。更换基准和卡号只需改前两行。

```bash
MODEL=pro
GPUS=(0 1)
bash scripts/run_jev_eval.sh task20 --model "$MODEL" --gpus "${GPUS[@]}" --check-only &&
bash scripts/run_jev_eval.sh task20 --model "$MODEL" --gpus "${GPUS[@]}" --wait-for-gpus
```

- `--plan` 只列出局数。程序不下载模型，也不访问 GPU。
- `--check-only` 解析并校验权重、检查仿真配置、生成测试清单。缺少默认 Jev 权重时会尝试从 Hugging Face 下载。预检不会做真实推理。
- `--wait-for-gpus` 在显存不足时等待。LIBERO 两张卡默认各需 40 GiB，RoboTwin 分别需 20 和 12 GiB。可用 `--policy-min-free-mib 32768` 修改首卡阈值，`--min-free-mib` 控制 Jev 卡阈值。调整时请留足模型加载空间。
- 中断后在原目录重跑启动命令，保留已完成的有效局，重试基础设施错误和未完成的局。要另开实验，使用新的 `--output-root`。同一输出根目录同时只允许一个评测进程。
- `--model all` 会顺序运行全部五项。原来的 `--model both --cross` 仍可在 90 和 Plus 上配对比较两份权重。
- 试跑时可把 `task20` 换成 `smoke`，实际运行少量闭环轨迹。不同模式的结果独立保存。

## 比较口径

`task20` 固定 seed 7，每个基础任务在所有条件中合计 20 局，共 5,200 局。保留各环境的成功判定与动作步数上限。下表均为计划局数。

| 参数 | 基准 | 默认 Jev 权重 | 每个基础任务的 task20 分配 | smoke | quick | task20 | full |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `40` | LIBERO-40 | 40 第 25,854 步 | 四套件共 40 个任务，各取初始状态 0–19 | 4 | 40 | 800 | 2,000 |
| `90` | LIBERO-90 | 90 第 19,394 步 | 90 个任务，各取初始状态 0–19 | 1 | 90 | 1,800 | 4,500 |
| `pro` | LIBERO-PRO | 40 迁移 | Position、Task 各取状态 1–10 | 2 | 80 | 800 | 800 |
| `plus` | LIBERO-Plus | Plus 第 5,394 步 | 排除训练变体，跨七类扰动均衡抽取 20 个不同变体 | 7 | 84 | 800 | 9,638 |
| `robotwin` | RoboTwin 2.0 | 本机最近一次独立训练的 RoboTwin Jev | 50 个任务，Clean 和 Randomized 各 10 局 | 2 | 100 | 1,000 | 5,000 |

Pro 使用固定留出划分。Plus 的默认权重排除 392 个训练变体，每个入选变体只跑一次。RoboTwin 使用双臂 π0.5、unseen 指令和专家可完成的初始场景。不同环境的任务、控制器和动作步含义不同，建议在各基准内比较方法，并注明所用权重。

RoboTwin 默认读取 `artifacts/robotwin2-qwen-formal/latest-training-path.txt` 指向的运行目录下的最终权重。若需指定其他 RoboTwin 或 Pro 权重，请使用 `--checkpoint` 指定包含 `jevlocal.json` 的 Stage 1 目录。自定义权重按内容单独保存结果。Plus 自定义权重还需包含训练变体清单 `train_episodes`。

```bash
RUN=$(cat artifacts/libero-pro-formal/latest-training-path.txt)
bash scripts/run_jev_eval.sh task20 --model pro --gpus 0 1 --checkpoint "$RUN/checkpoint" --wait-for-gpus
```

## 查看进度和效率

```bash
bash scripts/run_jev_eval.sh task20 --summary
```

命令读取本机的已落盘结果，更新 `artifacts/jev-eval/task20/summary.md` 和 `efficiency.json`。使用自定义输出根目录时，查看进度也要传入相同的 `--output-root`。

- 成功率分母为有效局。超时计失败。基础设施错误单列，修复后只计同一局的最新结果。
- 每局执行时间从环境就绪计到结束，包含决策、策略推理和执行，排除服务启动和场景准备。成功用时和成功动作步数仅统计成功局。每局执行预算为 900 秒，RoboTwin 在调用和动作之间检查，正在执行的调用可能越过时限。
- JSON 还包含成功用时中位数、计入失败耗时的每次成功成本、按套件或扰动或场景的分组结果。各实验目录有 `run.log`，运行期间的 `gpu.csv` 为整张卡的采样，可能包含其他进程。

## 新机器缺少依赖时

按需安装目标基准。已有环境可复用。可在 LIBERO 安装命令后传入 `--env-root`、`--model-root`、`--data-root`，多次安装请保持三个目录一致。缺少权重时需登录有相应访问权限的 Hugging Face 账号。新版 LIBERO 入口会启动本机视觉服务，无需单独启动 Ollama。

| 目标 | 安装命令 | 系统依赖与说明 |
| --- | --- | --- |
| 40 或 90 | `bash scripts/setup_libero90.sh --with-eval` | [LIBERO-90](LIBERO90_ZH.md) |
| Pro | `bash scripts/setup_libero_pro.sh --with-eval` | [LIBERO-PRO](LIBERO_PRO_ZH.md) |
| Plus | `bash scripts/setup_libero_plus.sh --with-eval` | [LIBERO-Plus](LIBERO_PLUS_ZH.md) |
| RoboTwin | `bash scripts/setup_robotwin2.sh --eval-only` | [先准备 Jev 环境、uv、Vulkan 和 CUDA 开发工具包](ROBOTWIN2_ZH.md)，评测安装会跳过训练演示 |

已安装旧版 LIBERO 评测环境、仅缺少本机视觉服务时，可在根目录执行以下命令。

```bash
source configs/machine.env
"$EMERGE_AGENT_PYTHON" scripts/libero_teacher.py
```
