# LIBERO-PRO V3 双卡训练

此版本尚无实训成功率。保持 LIBERO-40 第 25854 步初始化、冻结 π0.5、全局批量 4、三遍训练、种子 7。使用 V2 的可观测输入和教师提示，学习率 2e-6，沿用 PLUS 的 Stage 1 评分损失，去掉 V2 的额外交叉熵。仅对训练集中的未成功轨迹，均匀保留最多 6 组策略决策（含首尾），额外保留恢复正例组和真实工具转移。6 来自 PLUS 平均每条轨迹约 5.8 次技能决策，是待验证的采样选择。成功轨迹保留全部对齐后的决策。采样不改写标签。可在 audit.json 对比采样前后分布。

## 在线训练和从旧任务切换

启动命令保持不变，以下示例使用物理卡 2 和 3。若旧版 V3 仍在采集，请在原终端按一次 Ctrl+C，等进程退出再执行下面的命令。沿用原目录、原端口和相同采集参数。已完成的轨迹会被跳过，未写完的单局会重采。程序为每个工作目录加锁，请勿同时启动两份。只有训练已产生检查点才需要 --resume。

在仓库根目录运行。确保本机 Ollama 标注服务可用。首卡在采集时加载 π0.5，开始双卡训练时默认要求两张卡分别仍有 40960 MiB 可用。闭环验证及工具采集期间释放训练进程，第二张卡用于视觉服务，默认检查 60000 MiB 空闲显存。目录为 artifacts/libero-pro-stage1-v3。按每个完整检查点约 20 GiB 预估磁盘，每段保留一个最终检查点，另留一个滚动检查点和轨迹日志空间。避免同时下载 RoboTwin 数据。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 2 3 --pro-v3
```

### 正式训练的执行顺序

1. 固定训练、开发和测试场景清单。先采集 400 条训练轨迹，再采集 160 条开发轨迹。教师逐条读取写完的训练轨迹，按整局完成冲突过滤、失败轨迹采样和局内打乱，随后追加到 train.sqlite。重启后按首次保存的 online-order.json 恢复顺序。
2. 至少 4 条训练轨迹标注完成后，检查是否够一个全局批次、是否有开局执行标签、开局无需恢复的数量是否多于需要恢复的数量。通过时生成 ready.json，开始双卡训练。若样本不足，训练在当前队列末端等待新数据。
3. 第 100 步做闭环检查，通过后从第 11 号训练状态采集真实的定位和验证转移。复用正在运行的策略服务。工具标注追加到训练集后封存训练流，按最终有效决策数计算三遍的总步数。
4. 已经采集的开发轨迹最多取 8 条用于早期验证。没有缓存时，先等待开发轨迹。updates.jsonl 中的 validation_status 取 pending、preview 或 full，分别表示等待标签、使用预览数据、使用完整开发集生成的固定验证子集。每次最多取 120 条决策。不同阶段的指标应分开比较。第 100 步的仿真闭环独立执行。
5. dataset-complete.json 表示训练和开发数据都准备完成。采集、标注子进程报错时，主程序会报告对应日志路径。

旧版已经创建离线 dataset-binding.json 的目录沿用离线流程。此时如需在线训练，请使用新目录导入旧轨迹，重新标注。只在旧任务退出后执行下列命令，后续工作目录也切换到新路径。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 2 3 --pro-v3 \
  --work-dir artifacts/libero-pro-stage1-v3-online \
  --reuse-traces artifacts/libero-pro-stage1-v3
```

只准备数据可加 --prepare-only。小实验可加 --pilot-subset --pilot-steps 100，结果另存于带 -pilot 后缀的目录，仍使用离线标注及训练。

正式训练第 100 步、之后每 6000 步和末步在第 45 号开发状态验证。覆盖四个任务套件和两种扰动，每项取任务 0。若有基础设施错误、缺失结果、零动作失败或全部未成功，自动停止。该检查用于筛查严重退化，8 局中成功 1 局也不能证明能泛化。训练期间不执行测试集。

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
cat "$D"/training-*/closed-loop/closed-loop.json
```

每 100 步检查验证数据就绪情况并记录已有指标。曲线位于目录下的 curves.svg。切换训练段后重新读取 R。准备阶段如中断可重跑启动命令。训练中断后使用包含 training.pt 的目录，段内中断时将下方 checkpoint 改为实际的 checkpoint-XXXXXX。恢复段末检查点会核对开发验证，若此前因基础设施故障未完成则调用评测恢复。若验证全部未成功，先检查 validation/results.jsonl 和轨迹。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 2 3 --pro-v3 --resume "$R/checkpoint"
```

## 评测

将 MODEL 指向根据开发验证选定的检查点。首条为开发验证，第二条为最终 800 局测试。仅在确定模型后运行第二条。

```bash
bash scripts/run_libero_pro_eval.sh --gpus 2 3 --pro-v3 --checkpoint "$MODEL" --dev-smoke
bash scripts/run_libero_pro_eval.sh --gpus 2 3 --pro-v3 --checkpoint "$MODEL" --work-dir artifacts/libero-pro-v3-test
```
