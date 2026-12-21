# Fail2Learn

## 第二阶段 · 模型学会了哪一步？

[阶段二报告](stage2/REPORT.md) · [方法](stage2/METHODS.md) · [逐题复核](stage2/review.html) · [复现与换机](stage2/README.md) · [口述稿](stage2/INTERVIEW.md)

五步程序的独立封存测试共 1,200 对。三个种子上，从同一监督微调起点继续训练，首错屏蔽强化学习 R4 的成对末值准确率为 10.50%，高于普通强化学习的 6.50%，低于继续监督微调的 13.64%。局部转移奖励 R6 达到 13.67%，等价改写后降至 6.67%。

模型权重按实验分开放在 [第一阶段 Release](https://github.com/Onetkn/Fail2Learn/releases/tag/h800-study-v1) 和 [第二阶段 Release](https://github.com/Onetkn/Fail2Learn/releases/tag/phase2-h800-v1)。只做数据复核无需下载底模或权重。下载本仓库后，可在本地浏览器直接打开 `stage2/review.html` 查看同一程序的不同预测。

## 第一阶段 · 全错组还能学习吗？

给模型一段循环程序，要求它只返回每次打印的整数。每道题采样四条回答。当四条回答的末值都错时，中间步骤的对错能否提供有效的梯度？

**正式实验已完成。** 三个种子上，按首错屏蔽的逐步奖励 E4 将常规成对末值准确率从 E1 的 1.69% 提高到 4.30%。80% 的净增量集中在阈值为最小值的题目。当前证据不足以把收益归因于首错屏蔽本身。

| 入口 | 内容 |
|---|---|
| [研究报告](REPORT.md) · [逐题查看](results/final/explorer.html) | 主要结论、配对区间、机制对照、失败样例与适用范围 |
| [实验方法](METHODS.md) · [固定协议](formal/protocol.json) | 设计、实现、统计和复核方法 |
| [运行与费用记录](STATUS.md) · [讲稿](INTERVIEW.md) | 算力、备份与 90 秒项目说明 |
| [常规及长循环](results/final/summary.csv) · [对比](results/final/comparisons.csv) · [公开题](results/final/external.csv) | 逐组结果及配对差异 |
| [原始记录](formal/records.zip) · [校验清单](formal/manifest.sha256) | 训练采样、目标、评测回答与配置，权重单独保留 |

## 不使用 GPU 复算正式实验

在项目目录运行以下命令。分析环境使用 Python 3.14.2、PyTorch 2.9.1+cpu 和 NumPy 2.3.5。在本机 PowerShell 中，建议用 `& "$HOME\anaconda3\envs\torch\python.exe"` 代替下方的 `python`。原始记录约 133 MB，恢复命令会保留已有且哈希相同的文件，遇到不一致的文件停止。浏览器直接打开 `results/final/explorer.html` 即可离线查看。

```bash
python bundle.py restore
python -m unittest -v
python research.py all
python mechanism.py
python strata.py
python costs.py
python render_results.py
python plot_results.py
```

在包含 13 份正式适配器的原始工作区还可执行 `python bundle.py verify`。只含记录的副本使用 `python bundle.py verify --records-only`。归档里附带的模型配置不含模型权重。重新训练请使用干净的输出目录，具体步骤见 [实验方法](METHODS.md)。

## 运行环境

本轮在 AutoDL 单张 H800 PCIe 上使用 Python 3.12.3、PyTorch 2.8.0+cu128 和 BF16。环境清单见 [results/environment.txt](results/environment.txt)。新路径使用 Transformers + PEFT，原型的 TRL 路径单独保留。

已有实例每次登录后先执行以下命令。

```bash
cd /root/autodl-tmp/Fail2Learn
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MODEL="$PWD/Qwen2.5-Coder-7B-Instruct"
```

换新机器时先准备支持 BF16 的 CUDA 版 PyTorch。在项目目录执行以下命令，通过 ModelScope 下载约 15.24 GB 的 Qwen 官方权重和配置。脚本会验证每个文件与本次清单中的 SHA-256 一致，已有快照可省去 `--fetch`。若上游 master 发生变化，校验会失败，此时应对照清单找回各文件原版本。

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python -m pip check
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MODEL="$PWD/Qwen2.5-Coder-7B-Instruct"
python snapshot.py --fetch
```

## 验证与开发

```bash
python -m unittest -v
python verify_gpu.py
python audit.py
python -u experiment.py pilot --out runs/pilot-new
python diagnose.py runs/pilot-new/dev.jsonl
python -u experiment.py first_error --steps 2 --out runs/smoke-new
python -u experiment.py dev --adapter runs/smoke-new/adapter --out runs/reload-new
python -u experiment.py first_error --steps 10 --out runs/timing-new
```

每次运行需新输出目录，避免覆盖。单元测试使用 PyTorch 和 NumPy。在 H800 上，`verify_gpu.py` 用真实分词器、随机初始化的小型 Qwen 和固定样例检查两步更新及独立重载。该检查不计入模型效果。`audit.py` 只针对启动阶段的 11 份日志，重算采样统计和训练优势，并校验本地存在的适配器，再生成 [开发汇总](results/summary.csv)。开发阶段记录见 [PILOT.md](PILOT.md)。

首次采样 `pilot-01` 使用原型提示，对应 `--prompt-style original`。其余运行默认 `--prompt-style plain`，统一要求只输出整数列表，禁用反引号。两个版本的程序、真值、评分、生成参数相同。新版本只从程序文本构建输入。所有正式对比须使用同一提示。

- `pilot` 对开发集 64 题各采样 4 次并在同一批回答上重算全部模式。`dev` 对同一开发集贪心解码。训练仅从 2,048 道训练题取样。
- `args.json` 记录代码摘要、模型指纹、配置、输入数据摘要、初始化和运行耗时、显存峰值。模型指纹由元数据与权重文件大小计算，完整权重真实性另用 `snapshot.py` 核对。
- `dev.jsonl` 和 `rollouts.jsonl` 记录原始 ID、解码文本、截断、严格解析结果和字符区间。采样遇第一个 EOS 就停止，EOS 属于动作，padding 不属于动作。未见 EOS 视为截断。比较符和题目在程序中可见，标签和采样分组信息不会拼进 prompt。
- `diagnose.py` 也支持原型的连续四条一组的开发日志。缺失采样 ID 时只计算对齐前的信号，Token 指标为 null。首次错误从 1 开始，`token_steps` 数字从 0 开始，纯格式与 EOS 记 −1。
- `steps.jsonl` 记录梯度、非零位置、累计生成量、耗时、有效率与恢复率。恢复率分子为实际至少有一个非零 Token 优势的全错组，分母为所有全错组。无全错组时为 null。

## 同步单次更新

数据种子 20261220，训练种子默认 42。每步抽取 P=8 题，每题 G=4 条，每条最多 64 个新 Token。温度 1、top-p 1、top-k 0，无重复惩罚。LoRA 作用于 q/k/v/o 投影，r=16、alpha=32、dropout=0。AdamW 固定学习率 5e-6，权重衰减 0，梯度范数上限 1，无参考模型 KL。

| 模式 | 全错且整组合法、未截断、能精确对齐时的动作 |
|---|---|
| E1 `binary` | 末值正确性组内标准化，整组为零 |
| E2 `trace_scalar` | 末值以外各步正确率组内标准化，广播至每个动作 |
| E3 `step` | 对每列正确性独立标准化，数字 Token 继承该步优势 |
| E4 `first_error` | 只保留首次出错及更早的位置，按保留的样本逐列标准化 |
| E5 `step_shuffle` | 用独立随机源打乱 E4 每列有效位置内的优势 |
| 数字版 E2 `trace_numeric` | 限制 E2 的回退标量只作用于数字 Token，入口为 `extra.py` |

其他组共享 E1 的末值奖励与广播规则。标准化在有效集合上用 float32 总体标准差加 1e-8，零方差和单样本返回零。每题张量为 [G,T]，题间允许不同 T。负号、多位数字的每个相交 Token 都复制该步优势。纯格式和特殊符号在逐步分支权重为零。全错组最后一列必然没有相对信号，所有回答在同一步首次出错时 E4 也没有信号。

先按组和抽样编号绑定优势，然后打乱并切为微批。微批内按真实动作补齐至 [B,L]，开发默认 B=4，正式 RL 统一 B=32。最后一个 prompt 位置预测第一个动作。损失为每条回答的负裁剪目标之和除以真实动作数，再对整批 32 条取平均。裁剪区间 [0.8,1.2]。每批采样后只更新一次，旧 logp 取当前 logp 的 detach 副本，因此 ratio 等于 1 是设计结果，不能单独证明模型更新。检查梯度和参数差值。E1/E2 与逐步方法在格式 Token 权重和梯度尺度上也有差异。

## 冻结后的独立评测

配置冻结后，才对常规的 256 对题和长循环的 128 对题分别执行以下命令。每对仅比较符不同，两个版本均合法且末值正确才计该对成功。省略 `--adapter` 即为 E0。以下是命令示例，须替换为实际训练目录。

```bash
python -u experiment.py eval --split test --adapter runs/e1/adapter --out runs/e1-test
python -u experiment.py eval --split test --adapter runs/e4/adapter --out runs/e4-test
python paired.py runs/e1-test runs/e4-test
```

长循环将 `--split test` 改为 `--split long` 并另设目录。此处的快速比较脚本输出第二组减第一组的百分点差，按程序对做 2,000 次 bootstrap。正式评测统一使用 `endpoints.py`，主分析用 `research.py` 做 10,000 次配对重采样。区间只反映题目波动。开发集恢复率衡量可分配信号，不能代替上述主指标。

## 原型

初始版本见 git 提交 `14d47eb` 和 [原文档](README-prototype.md)。`task.py`、`test_task.py`、`run.py`、`compare.py` 保留原接口。`requirements.txt` 属于旧 TRL 路径。旧 fallback 允许部分无效回答参与，旧 shuffle 打乱序列分数。新 `arm.sh` 只训练，例如 `bash arm.sh 0 first_error 42 2`。模型回答只当 JSON 数据处理。
