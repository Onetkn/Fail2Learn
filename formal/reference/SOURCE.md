# CRUXEval-O

本目录使用 [Meta 的 CRUXEval 仓库](https://github.com/facebookresearch/cruxeval/tree/190faf16d175b5847b0af05d937872b1fb395942) 的 MIT 许可版本，保留原始 [LICENSE](LICENSE)。

- [cruxeval.jsonl](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl) 为原始 800 条数据，文件 SHA-256 为 `8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96`。
- [direct.txt](direct.txt) 保留 [make_direct_output_prompt](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/prompts.py) 的直接输出模板、换行及两个占位符。使用数据中的 code 和 input 填充，无对话模板。
- [官方后处理](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/inference/tasks/output_prediction.py) 在回答结束标记处截断，提取等式右侧。[官方判分](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/evaluation/utils_general.py) 可运行带有模型文本的断言。本项目只比较 Python 字面量与参考值，拒绝调用和表达式，不运行模型文本或数据中的函数。答案取一次贪心解码，最多 128 个新 Token。结果应注明为全量字面量准确率，不能与公开榜单直接比较。
