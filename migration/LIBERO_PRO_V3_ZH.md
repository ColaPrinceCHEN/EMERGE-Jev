# LIBERO-PRO V3 双卡训练

此版本尚无实训成功率。保持 LIBERO-40 第 25854 步初始化、冻结 π0.5、全局批量 4、三遍训练、种子 7。使用 V2 的可观测输入和教师提示，学习率 2e-6，沿用 PLUS 的 Stage 1 评分损失，去掉 V2 的额外交叉熵。仅对训练集中的未成功轨迹，均匀保留最多 6 组策略决策（含首尾），额外保留恢复正例组和真实工具转移。6 来自 PLUS 平均每条轨迹约 5.8 次技能决策，是待验证的采样选择。成功轨迹保留全部对齐后的决策。采样不改写标签。可在 audit.json 对比采样前后分布。

## 开始训练

在仓库根目录运行。确保本机 Ollama 标注服务可用，第二张卡用于本地视觉工具，默认每卡检查 60000 MiB 空闲显存。目录为 artifacts/libero-pro-stage1-v3。按每个完整检查点约 20 GiB 预估磁盘，每段保留一个最终检查点，另留一个滚动检查点和轨迹日志空间。避免同时下载 RoboTwin 数据。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 6 7 --pro-v3 --check-only
bash scripts/run_libero_pro_stage1.sh --gpus 6 7 --pro-v3
```

自动采集 400 条训练和 160 条开发轨迹，使用第 11 号训练状态补充定位和验证转移，重新标注。仅持有完整匹配的原始轨迹目录时，可加 --reuse-traces 目录路径，缺少的轨迹会重新采集。只准备数据可加 --prepare-only。要先单独做小实验，可在训练命令加 --pilot-subset --pilot-steps 100，结果另存于带 -pilot 后缀的目录。

正式训练第 100 步、之后每 6000 步和末步在第 45 号开发状态验证。覆盖四个任务套件和两种扰动，每项取任务 0。若有基础设施错误、缺失结果、零动作失败或全部未成功，自动停止。该检查用于筛查严重退化，8 局中成功 1 局也不能证明能泛化。训练期间不执行测试集。

## 监控和恢复

```bash
D=artifacts/libero-pro-stage1-v3
R=$(cat "$D/latest-training-path.txt")
tail -n 1 "$R/updates.jsonl"
python3 scripts/plot_pro_training.py "$D"
cat "$D"/training-*/closed-loop/closed-loop.json
```

每 100 步记录验证指标。曲线位于目录下的 curves.svg。切换训练段后重新读取 R。准备阶段如中断可重跑启动命令。训练中断后使用包含 training.pt 的目录，段内中断时将下方 checkpoint 改为实际的 checkpoint-XXXXXX。恢复段末检查点会核对开发验证，若此前因基础设施故障未完成则调用评测恢复。若验证全部未成功，先检查 validation/results.jsonl 和轨迹。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 6 7 --pro-v3 --resume "$R/checkpoint"
```

## 评测

将 MODEL 指向根据开发验证选定的检查点。首条为开发验证，第二条为最终 800 局测试。仅在确定模型后运行第二条。

```bash
bash scripts/run_libero_pro_eval.sh --gpus 6 7 --pro-v3 --checkpoint "$MODEL" --dev-smoke
bash scripts/run_libero_pro_eval.sh --gpus 6 7 --pro-v3 --checkpoint "$MODEL" --work-dir artifacts/libero-pro-v3-test
```
