# LIBERO-PRO V3 双卡训练

训练期间仅计算离线验证指标。仿真评测由单独的评测入口启动。训练使用 LIBERO-40 第 25854 步初始化、冻结 π0.5、全局批量 4、三遍训练、种子 7、学习率 2e-6。

第 100 步的旧版预览验证中，40 条技能决策全部选择定位，有 24 条标签要求执行动作。新训练保留 Stage 1 评分损失，仅给技能选择叠加 0.05 倍交叉熵，以便极度自信的错误预测也有纠错梯度。该系数是实验设置，效果还需在新模型上验证。完成和恢复判断保持原目标。实际训练配置保存在 stage1-pro-v3-skill.json。

## 在线训练和从旧任务切换

启动命令保持不变，以下示例使用物理卡 0 和 1。若旧版 V3 仍在运行，请在原终端按一次 Ctrl+C，等进程退出再执行下面的命令。沿用原目录、原端口和相同采集参数。已完成的轨迹会被跳过，未写完的单局会重采。程序为每个工作目录加锁，请勿同时启动两份。切换新损失时不要加 --resume，将从 LIBERO-40 重新初始化优化器和模型，沿用原始轨迹和已完成标注。之后中断可使用新配方的检查点恢复。

在仓库根目录运行。确保本机 Ollama 标注服务可用。首卡在采集时加载 π0.5，开始双卡训练时默认要求两张卡分别仍有 40960 MiB 可用。目录为 artifacts/libero-pro-stage1-v3。按每个完整检查点约 20 GiB 预估磁盘，额外预留一个滚动检查点和轨迹日志空间。避免同时下载 RoboTwin 数据。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 0 1 --pro-v3
```

### 正式训练的执行顺序

1. 固定训练、开发和测试场景清单。先采集 400 条训练轨迹，再采集 160 条开发轨迹。教师逐条读取写完的训练轨迹，按整局完成冲突过滤、失败轨迹采样和局内打乱，随后追加到 train.sqlite。重启后按首次保存的 online-order.json 恢复顺序。
2. 至少 4 条训练轨迹标注完成后，检查是否够一个全局批次、是否有开局执行标签、开局无需恢复的数量是否多于需要恢复的数量。通过时生成 ready.json，开始双卡训练。若样本不足，训练在当前队列末端等待新数据。
3. 有旧工具转移样本时继续使用，训练入口不再启动工具采集、闭环验证或达标检查。训练流封存后按最终有效决策数计算三遍的总步数。
4. 每 500 步查看最多 120 条开发集决策。updates.jsonl 中的 validation_status 取 pending、preview 或 full，分别表示等待标签、使用最多 8 条开发轨迹的预览数据、使用完整开发集生成的固定验证子集。不同阶段的指标应分开比较。
5. dataset-complete.json 表示训练和开发数据都准备完成。采集、标注子进程报错时，主程序会报告对应日志路径。

旧版已经创建离线 dataset-binding.json 的目录沿用离线流程。此时如需在线训练，请使用新目录导入旧轨迹，重新标注。只在旧任务退出后执行下列命令，后续工作目录也切换到新路径。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 0 1 --pro-v3 \
  --work-dir artifacts/libero-pro-stage1-v3-online \
  --reuse-traces artifacts/libero-pro-stage1-v3
```

只准备数据可加 --prepare-only。小实验可加 --pilot-subset --pilot-steps 100，结果另存于带 -pilot 后缀的目录，仍使用离线标注及训练。

## 监控和恢复

采集和标注期间，在另一个终端查看日志。首次启动需要等待 π0.5 服务加载。按 Ctrl+C 退出日志查看。

```bash
D=artifacts/libero-pro-stage1-v3
tail -F "$D/collector.log" "$D/labels.log"
```

训练启动后，查看最近的优化步骤和曲线。

```bash
D=artifacts/libero-pro-stage1-v3
R=$(cat "$D/latest-training-path.txt")
tail -n 1 "$R/updates.jsonl"
python3 scripts/plot_pro_training.py "$D"
```

曲线位于目录下的 curves.svg。准备阶段如中断可重跑启动命令。训练中断后使用含 training.pt 的新版中间检查点。

```bash
R=$(cat artifacts/libero-pro-stage1-v3/latest-training-path.txt)
LAST=$(find "$R" -maxdepth 1 -type d -name 'checkpoint-*' | sort | tail -1)
test -f "$LAST/training.pt" && bash scripts/run_libero_pro_stage1.sh --gpus 0 1 --pro-v3 --resume "$LAST"
```

## 评测

将 MODEL 指向根据开发验证选定的检查点。首条为开发验证，第二条为最终 800 局测试。仅在确定模型后运行第二条。

```bash
bash scripts/run_libero_pro_eval.sh --gpus 0 1 --pro-v3 --checkpoint "$MODEL" --dev-smoke
bash scripts/run_libero_pro_eval.sh --gpus 0 1 --pro-v3 --checkpoint "$MODEL" --work-dir artifacts/libero-pro-v3-test
```
