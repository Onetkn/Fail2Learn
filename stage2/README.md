# Fail2Learn 第二阶段 · 复核与迁移

[研究结论](REPORT.md) · [逐题复核](review.html) · [实验方法](METHODS.md) · [时间与备份](STATUS.md) · [口述稿](INTERVIEW.md)

[研究方案](plan.json) · [代码与参数锁定](lock.json) · [旧题诊断](diagnostics.md) · [数据摘要](data/manifest.json) · [GitHub 仓库](https://github.com/Onetkn/Fail2Learn)

## 在其他机器上恢复

仓库保留源码、评测协议、程序数据、统计表及各次实验的 SHA-256。GitHub Release 按训练和评测任务拆包，下载任意一组即可单独核验。恢复命令会拒绝覆盖哈希不符的已有文件。请使用有此仓库读取权限的工作站和已登录的 GitHub CLI。只运行统计复核时无需 GPU 或底模。

```bash
gh repo clone Onetkn/Fail2Learn
cd Fail2Learn
python bundle.py restore
python -m stage2.records restore
python -m unittest -q
python -m stage2.offline
python -m stage2.normalize
python -m stage2.figures
python -m stage2.audit_jobs --records-only
python -m stage2.analyze
python -m stage2.supplement
python -m stage2.examples
python -m stage2.exploratory
python -m stage2.viewer
```

上述命令只从仓库中的 [observations.zip](observations.zip) 和第一阶段记录恢复逐题数据，复核权重标识时读取清单。需要完整检查权重和 AdamW 状态时，再运行以下命令。

```bash
python -m stage2.archive restore --tag h800-study-v1
python bundle.py verify
python -m stage2.archive restore --tag phase2-h800-v1
python -m stage2.audit_jobs
```

仅恢复指定模型时使用 `python -m stage2.archive restore --tag phase2-h800-v1 --match 'jobs-R4-42[.]zip'`。常用路径为 `stage2/jobs/R4-42/adapter`。仅看评测可下载对应的 dev 与 sealed 文件。完整审计要求全部 77 份二阶段归档。复核使用 Python 3.12 以上、PyTorch 2.8 以上、NumPy 和 Matplotlib。命令从仓库根目录执行，文件使用 LF 换行。

## 底模和权重的边界

公共 Qwen2.5-Coder-7B-Instruct 需要单独恢复。通过原始文件清单校验全部 14 个文件，下载源内容改变时会报错。使用 `python snapshot.py --model Qwen2.5-Coder-7B-Instruct --fetch`。若租到另一台机器，保留模型路径或显式传入新的底模路径，再用 `PeftModel.from_pretrained(base, adapter_path)` 加载适配器即可。使用单张兼容 BF16 的 GPU，显存需覆盖相同批大小下的峰值。无需相同 GPU 序列号。

S0-42 为第一阶段原 SFT，旧训练仅留下终点 LoRA。新训练的每个 jobs 包包含最终权重、配置、逐步日志、采样或监督目标，以及终点 AdamW 状态与随机数状态 state.pt。训练分支都从 S0 的权重出发，按协议重新创建优化器。终点文件支持后续继续训练，没有每一步的快照。重新运行一组未完成的训练时，保留失败目录后用新的输出位置重跑这一组。只从经过可信清单校验的来源读取状态，审计使用 `torch.load(..., weights_only=True)`。

## 在新卡重做同一协议

使用单独的干净工作副本，保留原始结果目录。在本地恢复第一阶段权重后执行 `python -m stage2.prepare`，只将代码、数据、锁定清单和 stage2/input 传到 GPU。避免把 GitHub 登录信息传给租用的机器。底模由上面的命令恢复。实验采用 Python 3.12.3、PyTorch 2.8.0+cu128，其他依赖见根目录 requirements-core.txt。

```bash
python -m pip install -r requirements-core.txt
python -m stage2.data
export MODEL="$PWD/Qwen2.5-Coder-7B-Instruct"
bash stage2/run.sh
```

程序验证冻结文件、运行测试、跳过已完整保存的训练终点，依次评测开发集和封存集。每组结束后自动在 stage2/exports 生成独立压缩包和文件级清单。只有完整写入的包才有 JSON 清单。固定样本量在查看开发结果之前确定，开发集只用于复核。若提供的原 SFT 有传输延迟，调度允许先完成种子 43、44 的独立分支。模型选择和统计规则不受顺序影响。

## 每次训练后的异机备份

工作站用 Paramiko 和已核实的 SSH 主机公钥运行 `python -m stage2.pull --host HOST --port PORT`，按提示输入密码。缺省远端路径为 /root/autodl-tmp/Fail2Learn。脚本断点续传、逐包核验、解包并按文件核验，保留已有内容。默认保持实例运行。专用实例取得明确授权后加 `--shutdown` 才会在整体清单与本地完全一致且 GPU 空闲时执行关机。

本轮工作站同时运行 `python -m stage2.publish`。它先确认目标仓库为私有，再将核验完成的每个新包同步到对应的 Release 草稿，核对 GitHub 返回的 SHA-256，再生成汇总索引。两进程各自独立，GPU 关机无需等待 GitHub 传输。仓库名和版本号在 archive.py 中固定，重复上传不会覆盖不同内容。新的研究轮次需使用新目录、标签与独立清单，先推送该轮代码和方案，并在私有仓库建立对应的 Release 草稿。
