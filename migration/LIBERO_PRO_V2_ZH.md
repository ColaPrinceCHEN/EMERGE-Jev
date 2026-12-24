# LIBERO-PRO V2 训练与验证

在仓库根目录操作。先按 [PRO 环境说明](LIBERO_PRO_ZH.md) 准备模型、模拟器和本地 Ollama。启动器读取 configs/machine.env，下面以物理卡 6 和 7 为例。新实验单独存放，避免向旧目录写入。端口冲突时给启动命令加上相同的 `--port-base 19560`。

## 先做小实验

训练数据标注依赖 Ollama。单独评测时，--local-vision-cuda 在第二张卡加载本地视觉工具服务，使用 32768 token 上下文并占用从 port-base 开始的五个端口。

```bash
source configs/machine.env
# 若只有独立安装的 Ollama，且下列文件存在，可复用它的 CUDA 运行时。
if [ -x "$EMERGE_MODEL_ROOT/../ollama/lib/ollama/llama-server" ]; then
    export LIBERO_LLAMA_SERVER="$EMERGE_MODEL_ROOT/../ollama/lib/ollama/llama-server"
fi
bash scripts/run_libero_pro_stage1.sh --gpus 6 7 --pro-v2 --check-only
bash scripts/run_libero_pro_stage1.sh --gpus 6 7 --pro-v2 --pilot-subset --pilot-steps 100
```

小实验从 25854 初始化，使用八个训练场景和两个验证场景，全局 batch 为 2，最多三遍。独立目录为 artifacts/libero-pro-stage1-v2-pilot。只想限制完整数据流的更新步数时去掉 `--pilot-subset`。限制步数为绝对步数，若三遍数据不足会在更新前报错。仿真评测请单独启动。

对照实验统一使用相同的参数、视觉教师和验证状态。B 指向本地 9312 权重，C 指向试训 checkpoint。使用不同的输出目录。用 `--dev-smoke` 做开发验证，普通 `--smoke` 会读取测试初始状态。

```bash
bash scripts/run_libero_pro_eval.sh --gpus 6 7 --pro-v2 --local-vision-cuda --pro-recheck --dev-smoke --work-dir artifacts/pro-dev-A
bash scripts/run_libero_pro_eval.sh --gpus 6 7 --pro-v2 --local-vision-cuda --pro-recheck --dev-smoke --checkpoint "$B" --work-dir artifacts/pro-dev-B
bash scripts/run_libero_pro_eval.sh --gpus 6 7 --pro-v2 --local-vision-cuda --pro-recheck --dev-smoke --checkpoint "$C" --work-dir artifacts/pro-dev-C
```

## 确认后正式训练

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 6 7 --pro-v2
```

完整实验使用 Position 和 Task 各 40 个任务，seed 7，训练 11–15，验证 45–46，测试 1–10。训练只更新 Jev。起点为 LIBERO-40 第 25854 步，学习率 2e-6，全局 batch 4，三遍。保留 Stage 1 的二次评分目标，叠加 0.05 倍交叉熵，为错误且接近饱和的预测提供梯度。学习率和系数是试验设置。首遍也会打乱样本。训练和推理均使用可观测机器人字段、套件、任务号和最近四次动作的结果摘要。

已有轨迹时加 `--reuse-traces artifacts/libero-pro-stage1-v2-pilot` 或指向旧采集目录。只导入协议、场景身份及指令匹配的训练和验证轨迹，缺失的重新采集。V2 用双视角重新标注，剔除弃权后的不完整决策对以及恢复与执行冲突的决策对。完成标签保留官方判定。加 `--prepare-only` 可先检查 audit.json 的原始和保留分布。阶段 after_action 仅代表上一次有动作，不能用来推断抓取是否成功。不要从测试日志生成训练标签。

训练入口不再运行工具采集。单独评测时，`--pro-recheck` 只在置信度不足时选择尚未使用的合法定位或验证工具，每个状态每种最多一次，运动仍需 Jev 放行。

## 监控与恢复

```bash
D=artifacts/libero-pro-stage1-v2
R=$(cat "$D/latest-training-path.txt")
tail -f "$R/updates.jsonl"
python scripts/plot_pro_training.py "$D"
PYTHONPATH=src "$EMERGE_AGENT_PYTHON" scripts/pro_audit.py "$D"
```

每 100 步记录验证 NLL、强制补答题标记的比例、平均推理长度、分类指标、分布和初始误触发率。固定验证子集轮流抽取三类节点，并优先覆盖各节点的不同标签和开局恢复样本，比例不能当作完整验证集的自然频率。曲线写入 curves.svg。每 500 步滚动保存一个中间检查点，最后保存完整检查点。

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 6 7 --pro-v2 --resume "$R/checkpoint-000500"
```

中断后请将示例中的 checkpoint-000500 替换成实际含有 training.pt 的中间检查点。

## 正式评测

以验证集官方成功率、实际动作比例、零动作失败及延迟共同选择检查点。将 MODEL 设为所选路径，只在选定后运行 800 局测试。保持同一输出目录可续测。

```bash
bash scripts/run_libero_pro_eval.sh --gpus 6 7 --pro-v2 --local-vision-cuda --pro-recheck --checkpoint "$MODEL" --work-dir artifacts/libero-pro-v2-test
```

统一入口也支持这两个独立开关。用单独的输出根目录区分消融实验。比较 A、B、C 时请统一视觉服务、阈值、并发数和验证场景。

```bash
bash scripts/run_jev_eval.sh full --model pro --gpus 6 7 --checkpoint "$MODEL" --pro-v2 --pro-recheck --output-root artifacts/jev-eval-pro-v2
```

## 复核教师差异

保留原始轨迹、教师注释和导出标签时，可以用下列命令对照两个目录。脚本只比较双方都已完成标注的训练和验证文件，要求轨迹文件内容和教师权重摘要相同。报告中 eventual_success 按整局最终是否有官方完成标签分组，不代表之前的每个动作都正确。unmatched 统计仅一侧有标注的决策数。

```bash
PYTHONPATH=src "$EMERGE_AGENT_PYTHON" scripts/pro_compare_labels.py "$OLD" "$NEW" artifacts/pro-teacher-comparison.json
```
