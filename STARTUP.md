# Fail2Learn 启动验证 · 2026-12-20

> 历史记录。以下为正式实验开始前的状态，最终结果见 [报告](REPORT.md) 和 [结项记录](STATUS.md)。

**单卡端到端验证已完成。** 原型在本地 Git 的 `14d47eb`。主实验尚未开始，未在 test 或 long 上推理。远程目录为 `/root/autodl-tmp/Fail2Learn`，包含独立环境、底模和全部启动记录。6 份 LoRA 适配器也已复制回本地，未将权重加入 Git。

## 已实现与实测

| 项目 | 证据 |
|---|---|
| 原型数据和奖励回归、E1–E5、梯度、配对比较 | [13 项测试](results/tests-final.log) 和 [手算样例](results/gold.json) |
| 真实分词器、负号、多位数、EOS、左右补齐与重载 | [Token 表和小模型检查](results/token-alignment-gpu.log) |
| 单卡环境、权重校验 | [软件清单](results/environment.txt) 和 [14 个文件的 SHA-256](results/verified.sha256) |
| 两轮开发采样、五种模式各两步、E4 独立十步、三次贪心开发评测 | [11 次运行汇总](results/summary.csv) 和 [分析](PILOT.md) |
| 适配器 | [本地与服务器校验值](results/adapters.sha256)，十步结果在 `runs/timing-01/adapter` |
| 可复核性 | 两端运行 `python audit.py` 得到相同的 CSV。训练首步 32 条回答的题目与动作 ID 完全相同。 |

每个运行的 `args.json` 存有参数和代码摘要，`summary.json` 为当次结果。开发回答见 `dev.jsonl`，训练回答和指标见 `rollouts.jsonl`、`steps.jsonl`。全部采样、训练、评测均已结束，没有安排后台正式训练。实例没有关机。

## 时间与费用

十步 E4 共生成 4,533 个 Token，10 次梯度非零，平均 1.713 秒/步，初始化 5.03 秒，训练含保存 17.21 秒，峰值分配显存 18.39 GiB。下表按计划里举例的 6 元/卡时换算。实际单价、计费起点、优惠和账单未核实。

| 范围 | 时长 | 按示例单价估算 |
|---|---:|---:|
| 11 次运行记录的初始化和运行合计，未计下载、空闲与部分进程启动 | 120.60 秒 | 0.20 元 |
| 从首次远端检查至 13:57 复核，含上述运行、下载和等待 | 约 38 分钟 | 约 3.80 元 |
| 预计单个 120 步训练，未计初始化、评测与空闲 | 约 206 秒 | 约 0.34 元 |
| 预计 E1、E2、E4 各 120 步，未计初始化、评测与空闲 | 约 617 秒 | 约 1.03 元 |

两项已用时间互有包含，不能相加。实际生成长度和机器状态会影响后续时间。

## 继续运行

登录后可重算日志或复评已有十步适配器。输出目录需未使用。

```bash
cd /root/autodl-tmp/Fail2Learn
source .venv/bin/activate
export MODEL="$PWD/Qwen2.5-Coder-7B-Instruct" CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
python audit.py
python -u experiment.py dev --adapter runs/timing-01/adapter --out runs/dev-recheck
```

以下是预算和配置确认后的候选命令，本轮未执行。使用同一种子、提示和更新预算。原型 TRL 训练路径尚未实测。正式训练、冻结后配对评测、长循环、CRUXEval-O、跨种子稳定性均未验证。

```bash
for mode in binary trace_scalar first_error; do
    bash arm.sh 0 "$mode" 42 120 || break
done
```
