# LIBERO-Plus 新服务器运行指南

## 安装环境和权重

用有权限的 GitHub 账号克隆私有仓库。脚本接受三个绝对路径，分别用于 Python 环境、权重和数据。省略时使用仓库内的 `.venv`、`checkpoints` 和 `data`。Ubuntu 需要 Conda、Git、Git LFS、可用的 NVIDIA 驱动，以及 `libosmesa6`、`libegl1`、`libgl1`、`ffmpeg` 等运行库。

```bash
git clone git@github.com:ColaPrinceCHEN/EMERGE-Jev.git
cd EMERGE-Jev
bash scripts/setup_libero_plus.sh --with-eval
```

安装器生成 `configs/machine.env`，获取固定版本的 Plus、标准 LIBERO 和 OpenPI，安装 Sensor Noise 所需的 ImageMagick 7，校验并解压约 6.4 GB 的 Plus 资产压缩包。它准备 `pi05_libero` 和 LIBERO-40 Jev 第 25,854 步权重。`--with-eval` 加装 VGGT 和 SAM3。Hugging Face 账号需要有 Jev 仓库和 SAM3 的下载权限。已有兼容环境可沿用实际路径，并补齐缺少的源代码和资源。 [Jev 权重](https://huggingface.co/ColaPrince/EMERGE-Jev-LIBERO40) · [SAM3 权重](https://huggingface.co/facebook/sam3)

用 Ollama 启动同一个视觉模型，用于训练标注和默认评测。已运行该服务时直接设置相应的 `LIBERO_TEACHER_URL`。 [Ollama 安装](https://docs.ollama.com/linux)

```bash
# 服务终端
CUDA_VISIBLE_DEVICES=-1 OLLAMA_HOST=127.0.0.1:11484 ollama serve

# 实验终端
export LIBERO_TEACHER_URL=http://127.0.0.1:11484
OLLAMA_HOST=127.0.0.1:11484 ollama pull qwen3-vl:8b-instruct
```

## 双卡测试与训练

把所有示例的 `0 1` 换成 `nvidia-smi` 的两个物理卡号。首卡运行 π0.5，第二张卡负责评测时的 Jev 和感知服务。训练先由首卡采集，然后由教师标注，最后用两卡训练 Jev Stage 1。

```bash
bash scripts/run_libero_plus_stage1.sh --gpus 0 1 --check-only
bash scripts/run_libero_plus_eval.sh --gpus 0 1 --check-only --work-dir artifacts/libero-plus-check
bash scripts/run_libero_plus_eval.sh --gpus 0 1 --smoke --work-dir artifacts/libero-plus-smoke

bash scripts/run_libero_plus_eval.sh --gpus 0 1 --work-dir artifacts/libero-plus-eval-before
bash scripts/run_libero_plus_stage1.sh --gpus 0 1

PLUS_RUN=$(cat artifacts/libero-plus-formal/latest-training-path.txt)
bash scripts/run_libero_plus_eval.sh --gpus 0 1 \
  --checkpoint "$PLUS_RUN/checkpoint" --work-dir artifacts/libero-plus-eval-after
```

默认使用本项目的适配划分。以 seed 7 在每套 10 个原始任务中取 6 个训练、2 个验证、2 个测试，同一个原始任务的所有扰动留在同一划分。训练和验证分别选 392、140 局用于冻结 π0.5 的仿真采集。默认评测留出的 2,093 个扰动变体，微调前后用同一计划。该划分针对 Plus 适配，初始化权重曾在标准 LIBERO-40 上训练。每变体运行一次，覆盖七类扰动，单局上限 900 秒。短测每类一局。

用未在 Plus 上适配的 LIBERO-40 第 25,854 步权重，可另跑全部 **10,030** 个官方变体。这组评测用于报告从 LIBERO-40 直接迁移的表现。 [LIBERO-Plus 官方协议](https://github.com/sylvestf/LIBERO-plus)

```bash
bash scripts/run_libero_plus_eval.sh --gpus 0 1 --full-robustness \
  --work-dir artifacts/libero-plus-eval-official
```

评测中断后用相同命令和 `--work-dir` 续测。逐局结果在 `validation/results.jsonl`，维度汇总在同一目录。用 `--prepare-only` 可先采集和标注。Stage 1 从 LIBERO-40 权重初始化新优化器，训练进度在运行目录的 `updates.jsonl`，最终权重在 `checkpoint/`。同一 Plus 训练中断后，`--resume` 指向含 `training.pt` 的保存点。

## GPU 空闲邮件

在服务器终端使用 QQ 邮箱的 SMTP 授权码配置发件人。命令会交互读取授权码，向指定收件人发送一封带服务器名的测试邮件，并将本机配置保存为仅账号本人可读写。

```bash
MAIL_CONFIG="$HOME/.config/emerge-jev/gpu-watch/qq-mail.json"
python3 scripts/watch_gpu_availability.py --qq-mail-file "$MAIL_CONFIG" \
  --configure-qq-mail "发件人@qq.com" --recipient "收件人@qq.com"
python3 scripts/setup_gpu_mail_monitor.py --mail-config "$MAIL_CONFIG"
systemctl --user status libero-gpu-mail.service
```

监控自动枚举全部物理卡，每 5 秒检查一次。显存空闲至少 40 GiB 且 GPU 健康时发送邮件，同一段空闲状态只提醒一次。配置已存在时，单独使用 `--recipient` 可用原发件账号发送测试邮件并更新收件人。若服务器退出登录后还需要监控，检查该账号的 systemd linger 设置。
