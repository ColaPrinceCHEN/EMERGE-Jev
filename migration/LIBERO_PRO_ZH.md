# LIBERO-PRO 新服务器运行指南

## 安装环境和权重

用有权限的 GitHub 账号克隆私有仓库。以下命令适用于已配置 SSH 登录的账号。

```bash
git clone git@github.com:ColaPrinceCHEN/EMERGE-Jev.git
cd EMERGE-Jev
bash scripts/setup_libero_pro.sh --with-eval
```

安装入口需要 Linux、Conda、Git、可用的 NVIDIA 驱动和 MuJoCo 的 OSMesa 渲染库。Ubuntu 的系统依赖包括 `libosmesa6`、`libegl1`、`libgl1`、`ffmpeg`、`git-lfs` 和编译工具。安装环境及模型下载和转换应放在容量充足的盘上。用 `--env-root`、`--model-root` 和 `--data-root` 可以指定三个根目录。脚本为每个服务安装自己的 Python 环境，并生成 `configs/machine.env`。训练和评测入口会自动读取这个文件。

下载需要有访问 `ColaPrince/EMERGE-Jev-LIBERO40` 权限的 Hugging Face 账号。`--with-eval` 还会安装感知环境和下载 VGGT、SAM3，完整闭环测试需要这两个模型。下载 SAM3 要求该账号已获官方访问权限。只准备微调时可直接运行 `bash scripts/setup_libero_pro.sh`。 [Jev 权重](https://huggingface.co/ColaPrince/EMERGE-Jev-LIBERO40) · [SAM3 官方权重](https://huggingface.co/facebook/sam3)

## 启动本地视觉教师

安装支持 Qwen3-VL 的 Ollama。在一个终端让服务跑在 CPU 上，双卡留给训练和评测。 [Ollama Linux 安装](https://docs.ollama.com/linux)

```bash
CUDA_VISIBLE_DEVICES=-1 OLLAMA_HOST=127.0.0.1:11484 ollama serve
```

在执行任务的终端设置同一地址并下载模型。

```bash
cd EMERGE-Jev
export LIBERO_TEACHER_URL=http://127.0.0.1:11484
OLLAMA_HOST=127.0.0.1:11484 ollama pull qwen3-vl:8b-instruct
```

默认教师标签是 `qwen3-vl:8b-instruct`。训练会记录 Ollama 返回的模型摘要。测试可以沿用这个视觉模型，或用 `--agent-config` 指定已有的视觉子 Agent 配置。

## 双卡测试与训练

把下面的 `0 1` 改成 `nvidia-smi` 显示的两个物理卡号。可先用 `--check-only` 查看任务计划并重置仿真，再用 `--smoke` 做两局闭环检查。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 0 1 --check-only
bash scripts/run_libero_pro_eval.sh --gpus 0 1 --smoke
```

用 LIBERO-40 初始化权重跑正式基线，然后开始 Pro 适配。

```bash
bash scripts/run_libero_pro_eval.sh --gpus 0 1 --work-dir artifacts/libero-pro-eval-before
bash scripts/run_libero_pro_stage1.sh --gpus 0 1
```

训练完成后用同一批测试初始状态评测新权重。

```bash
PRO_RUN=$(cat artifacts/libero-pro-formal/latest-training-path.txt)
bash scripts/run_libero_pro_eval.sh --gpus 0 1 \
  --checkpoint "$PRO_RUN/checkpoint" --work-dir artifacts/libero-pro-eval-after
```

训练先用第一张卡的 π0.5 采集轨迹，再调用视觉教师打标签，最后两卡进行 Jev Stage 1。训练从第 25,854 步权重初始化新优化器。π0.5 在采集和评测时保持冻结。需要分开准备数据时，可在训练命令末尾加 `--prepare-only`。同一 Pro 训练中断后，`--resume` 指向该次输出目录里包含 `training.pt` 的保存点。

| 划分 | 初始状态编号 | 局数 |
| --- | --- | ---: |
| 训练 | 11–15 | 400 |
| 验证 | 45–46 | 160 |
| 测试 | 1–10 | 800 |

80 个任务变体由四个套件各 10 个任务乘上 Position 和 Task 两类扰动组成。测试统一使用 seed 7 和每局 900 秒上限。第一张卡运行 OpenPI，第二张卡运行 Jev、VGGT 和 SAM3。相同的 `--work-dir` 可以续测当前评测计划。测试逐局结果保存在 `validation/results.jsonl`，评测汇总在同一目录。训练进度在运行目录的 `updates.jsonl`，最终参数在 `checkpoint/`。 [参考评测划分](https://arxiv.org/html/2610.28589#S4)
