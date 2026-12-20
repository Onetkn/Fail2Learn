# Fail2Learn

给模型一段循环程序，要求它只返回每次打印的整数。每道题采样四条回答。当四条回答的末值都错时，中间步骤的对错能否提供有效的梯度？主对比为同等采样预算下 E4 与 E1 的常规测试成对准确率差。当前实测见 [STATUS.md](STATUS.md)。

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

每次运行需新输出目录，避免覆盖。单元测试只需要 PyTorch。Windows 本机使用 `& "$HOME\anaconda3\envs\torch\python.exe" -m unittest -v`。在 H800 上，`verify_gpu.py` 用真实分词器、随机初始化的小型 Qwen 和固定样例检查两步更新及独立重载。该检查不计入模型效果。`audit.py` 在已有本轮 11 份日志的目录执行，重算采样统计和训练优势，并校验本地存在的适配器，再生成 [summary.csv](results/summary.csv)。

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

其他组共享 E1 的末值奖励与广播规则。标准化在有效集合上用 float32 总体标准差加 1e-8，零方差和单样本返回零。每题张量为 [G,T]，题间允许不同 T。负号、多位数字的每个相交 Token 都复制该步优势。纯格式和特殊符号在逐步分支权重为零。全错组最后一列必然没有相对信号，所有回答在同一步首次出错时 E4 也没有信号。

先按组和抽样编号绑定优势，然后打乱并切为微批。微批内按真实动作补齐至 [B,L]，默认 B=4。最后一个 prompt 位置预测第一个动作。损失为每条回答的负裁剪目标之和除以真实动作数，再对整批 32 条取平均。裁剪区间 [0.8,1.2]。每批采样后只更新一次，旧 logp 取当前 logp 的 detach 副本，因此 ratio 等于 1 是设计结果，不能单独证明模型更新。检查梯度和参数差值。E1/E2 与逐步方法在格式 Token 权重和梯度尺度上也有差异。

## 冻结后的独立评测

配置冻结后，才对常规的 256 对题和长循环的 128 对题分别执行以下命令。每对仅比较符不同，两个版本均合法且末值正确才计该对成功。省略 `--adapter` 即为 E0。以下是命令示例，须替换为实际训练目录。

```bash
python -u experiment.py eval --split test --adapter runs/e1/adapter --out runs/e1-test
python -u experiment.py eval --split test --adapter runs/e4/adapter --out runs/e4-test
python paired.py runs/e1-test runs/e4-test
```

长循环将 `--split test` 改为 `--split long` 并另设目录。配对比较输出第二组减第一组的百分点差，按程序对做 2,000 次 bootstrap。区间只反映题目波动。开发集恢复率衡量可分配信号，不能代替上述主指标。

## 原型

初始版本见 git 提交 `14d47eb` 和 [原文档](README-prototype.md)。`task.py`、`test_task.py`、`run.py`、`compare.py` 保留原接口。`requirements.txt` 属于旧 TRL 路径。旧 fallback 允许部分无效回答参与，旧 shuffle 打乱序列分数。新 `arm.sh` 只训练，例如 `bash arm.sh 0 first_error 42 2`。模型回答只当 JSON 数据处理。
