# TraceGRPO | 全错组里的执行轨迹有用吗？

这是一个面向实习面试的独立小实验，借鉴 ExecVerify 的思路。范围限于合成 Python 循环的执行预测，未复现原论文的两阶段训练，不能据此声称代码生成能力、通用推理能力或多轮 Agent 能力提升。

**验证状态**  数据和奖励模块通过标准库测试。未在 GPU 上验证依赖组合、显存、训练或模型效果。请先跑 pilot 和 2 步联调。所有步数、阈值和配置均为起点。

## 今天先做什么

在有 BF16 支持的 Linux 单机上进入解压后的目录。用干净的 Python 3.11 环境，先准备与驱动匹配的 CUDA 版 PyTorch 2.6 或以上，再执行以下命令。每个进程只看一张 GPU。输出目录必须是新目录，保留旧结果。

```bash
python -m unittest -v
python task.py
python -m pip install -r requirements.txt
python -m pip check
python -m pip freeze > environment.txt
export MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
CUDA_VISIBLE_DEVICES=0 python run.py pilot --model "$MODEL" --out runs/pilot
cat runs/pilot/dev.json
```

可将 MODEL 改成同一份本地模型目录。先读 dev.jsonl 的原始回答。pilot 在 64 道独立开发题上各采样 4 次，两种奖励用同一批回答离线重算。pilot 不代表训练后效果。

- valid 是格式正确率。若低于约 80%，先看是否有代码围栏、解释文字或截断，再改统一提示词并重做 pilot。不要只对某组放宽规则。
- all_wrong 是末值全错的组数，包含无效格式。recovered 是其中按中间状态评分后组内分数有差异的组数。recovered_all_valid 进一步要求四条格式全对。对比后二者，判断格式因素。
- recovered / groups 是本批新增可区分组的比例，等于 active_fallback 减 active_binary。recovered / all_wrong 是全错组中可区分的比例。分母为零时报告 N/A。
- 若只有零到两组恢复，先扩大开发集复核。若几乎全对，增加训练和开发的循环长度或试 1.5B，长循环测试需保持更长。若全错且中间分也相同，检查格式，缩短任务。固定方案后再看测试集。切换模型时重新启动全部对照。
- 若有信号，开始训练联调。检查 groups.jsonl、history.json、梯度范数和 adapter 文件。联调耗时含预热，请再用 10 步估计正式预算。显存不足时先把 --prompts 8 调成 4，各组保持一致，评测单独调 --batch。

```bash
CUDA_VISIBLE_DEVICES=0 python run.py fallback --model "$MODEL" --steps 2 --out runs/smoke
CUDA_VISIBLE_DEVICES=0 python run.py pilot --model "$MODEL" --adapter runs/smoke/adapter --out runs/smoke-dev
```

## 实验设计

每道题要求输出所有 print 值组成的 JSON 整数数组。格式非法整条记零。F 是末值正确与否，P 是除末值外各位置正确率。P 不包含最后一个位置。每个回答最终得到一个序列奖励，各 token 共享序列优势。标准答案来自模板的独立状态更新函数，单元测试用实际 Python 输出逐条校验。模型只返回文本，绝不执行其输出。

| 参数 | 每组 4 条回答的奖励 | 用途 |
|---|---|---|
| binary | F | 结果奖励基线 |
| fallback | 若全组 F 均为 0 则用 P，否则用 F | 只改变全错组 |
| shuffle | 将 fallback 全错组的 P 在组内随机重排 | 在同一批样本上保留分布，破坏分数与回答的对应关系 |
| dense | 所有组均用 0.75 F + 0.25 P | 可选，检验始终混合的效果 |

shuffle 可能保留部分原配对，也会改变格式奖励。不同训练运行的采样会逐渐分化，不能说跨运行的非零组率完全一样。可优先追加随机种子验证。若未做 dense 对照，不能主张门控优于普通稠密奖励。

训练集 2,048 题，开发集 64 题。常规测试 256 对，每题 3–5 轮循环，长循环测试 128 对，每题 7–8 轮循环。单对仅把 < 改为 <=，阈值必出现一次且在最后一次循环之前。每对的末值必变。按程序参数去重，测试与训练共享模板。常规测试是成对合成诊断，不代表自然代码分布。长循环测试只检验长度外推。

## 第二天跑对照

每组均从同一初始权重开始。默认每卡 8 道题 × 4 次采样 × 120 步，共 3,840 条生成。短回答上限 64 token。LoRA 秩 16，仅注意力投影。TRL 使用 grpo 损失、组内标准化、beta 为 0，每批采样更新一次。下列第三张卡可延后顺序跑。只有两卡时先跑前两组，待其结束再跑 shuffle。arm.sh 自动完成最终评测，正式实验前锁定配置与测试协议。

```bash
CUDA_VISIBLE_DEVICES=0 python run.py eval --model "$MODEL" --out runs/base
bash arm.sh 0 binary 42 120 &
a=$!
bash arm.sh 1 fallback 42 120 &
b=$!
wait "$a"
wait "$b"
bash arm.sh 0 shuffle 42 120
# 可选
# bash arm.sh 1 dense 42 120
```

每个目录记录参数、模型版本（本地路径可能为空）、训练日志或原始评测结果。额外记录 GPU 型号、生成长度、总耗时与峰值显存。相同步数和采样条数不保证 token 或墙钟时间相同。若重跑其他种子，统一更改 arm.sh 的第三个位置参数。

## 第三天判读

```bash
python compare.py runs/binary-s42-n120-eval runs/fallback-s42-n120-eval
python compare.py runs/shuffle-s42-n120-eval runs/fallback-s42-n120-eval
```

输出为后者减前者，单位是百分点。以程序对为单位进行配对 bootstrap，区间反映题目抽样波动，未涵盖训练随机性。锁定主指标为常规测试 pair_acc，要求同一对的两题末值都正确。另报 greedy 末值准确率 final、全轨迹正确率 exact、格式正确率 valid、长循环成绩。这里没有估算采样 pass@k。不要比较两组训练 reward 的绝对值来判断效果。

| 模型 | 有差异的组占比 | 格式 | 末值 | 两题均对 | 全轨迹 | 长循环两题均对 | 时间 |
|---|---|---|---|---|---|---|---|
| 初始模型 | — | | | | | | |
| binary | | | | | | | |
| fallback | | | | | | | |
| shuffle | | | | | | | |

若新增可区分组但测试没有改善，报告这种分离现象。检查正确前缀连着错误末值被整体强化、格式变化和长度变化。若 fallback 仅超过 shuffle，仍需对比 binary 才能谈净收益。若结果接近，优先换种子和扩充独立测试，保留所有尝试记录。

## 面试前自己完成的三个检查

1. 手算 task.py 最后那组四个奖励的相对优势。为何把全错组中所有 P 乘 0.1 并不能可靠地把梯度缩至十分之一？组内标准差也会跟着缩小，除数中的小常数除外。
2. 解释为何错误末值也可能收到正向更新。看 run.py 中 group_rewards，指出哪个步骤根本没有把优势按位置切开。下一步可做按已验证前缀划分损失的消融，需单独实现。
3. 解释为何只有一次更新时 clipping 常常不活跃。采样策略和更新前策略一致时比值近 1，仍可通过当前 log-prob 求梯度。这里没有单独的 reference KL 惩罚。不要声称验证了多轮更新或训推分离优化。

## 阅读入口

- [ExecVerify 论文](https://arxiv.org/abs/2603.11226) 与 [代码](https://github.com/tlx000000001/ExecVerify)，优先看执行监督和训练阶段。
- [Advantage Collapse in GRPO](https://arxiv.org/abs/2605.21125)，比较同质奖励问题与虚拟样本方案。
- [Spurious Rewards](https://arxiv.org/abs/2506.10947)，思考随机奖励对照。
- [TRL 0.25 GRPO Trainer](https://huggingface.co/docs/trl/v0.25.0/grpo_trainer) 与 [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)。
