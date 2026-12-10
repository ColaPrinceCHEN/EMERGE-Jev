# LIBERO-90 新服务器运行指南

从 EMERGE-Jev 仓库根目录执行命令。需要 Linux x86-64、Conda、Git、curl、tar、zstd、可用的 NVIDIA 驱动和 MuJoCo 的 OSMesa 渲染库。

```bash
bash scripts/setup_libero90.sh
bash scripts/run_libero90_stage1.sh --check-only
bash scripts/run_libero90_stage1.sh --gpus 0 1
```

把 `0 1` 换成 `nvidia-smi` 显示的物理卡号。安装脚本默认把环境放到 `.venv/`，模型和视觉教师放到 `checkpoints/`。可用 `--env-root`、`--model-root` 和 `--data-root` 指定本机目录。由脚本生成的 `configs/machine.env` 保存实际路径。

Stage 1 会下载固定版本的约 **66.7 GB** 原始 HDF5 演示到 `data/libero90-raw/`。默认配置使用种子 7，从 Qwen3-1.7B 开始训练 Jev。每任务使用 40 条专家回放和 10 条中断回放训练，另留 10 条专家回放做验证。训练命令自动启动固定版本的 CPU 视觉教师，复用同一目录中已完成的回放和标注。 [数据源锁定配置](../configs/benchmarks.lock.json) · [教师锁定配置](../configs/libero-teacher.lock.json)

训练准备进度保存在 `artifacts/libero90-formal-online/labels.log`，训练目录由 `latest-training-path.txt` 记录，目录内的 `updates.jsonl` 保存逐步指标。中断后可用 `--resume` 指向该次 LIBERO-90 训练里包含 `training.pt` 的保存点。

## 评测公开发布的权重

加 `--with-eval` 可准备 OpenPI、VGGT、SAM3 和 Jev 的 LIBERO-40 第 25,854 步权重。Hugging Face 账号需要有 Jev 和 SAM3 权重的下载权限。

```bash
bash scripts/setup_libero90.sh --with-eval
source configs/machine.env
"$EMERGE_AGENT_PYTHON" -u scripts/evaluate_libero_checkpoints.py \
  --checkpoint "$EMERGE_MODEL_ROOT/emerge-jev-libero40" --seed 7 \
  --gpus 0 1 --profile libero90 --official-initial-states \
  --local-vision-cuda --harness-config configs/harness-libero-guard.json \
  --trials-per-task 20 --workers 2 --episode-timeout-s 900 \
  --max-agent-feedback-rounds 0 --policy-min-free-mib 20480 \
  --port-base 18360 --output-dir artifacts/libero90-jev25854-trials20
```

评测使用仿真自带的官方初始状态。上述配置每任务评测 20 个初始状态，共 1,800 局，可以加 `--check-only` 先生成计划。使用同一命令和输出目录可以续测。要评测在 LIBERO-90 训练好的 Jev，将 `--checkpoint` 替换为对应权重，并指定新的输出目录。
