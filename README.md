# 英文垃圾短信识别

用 PyTorch 实现多窗口 TextCNN，对比普通损失、正类加权损失和 TF-IDF 逻辑回归。输入是英文短信，输出 ham（正常）或 spam（垃圾）及模型分数。分数未经概率校准。

## 复现

实验使用 Python 3.12.9、PyTorch 2.6.0+cu124、NumPy 2.4.6、scikit-learn 1.7.2、Matplotlib 3.10.6。建议在 Python 3.12 虚拟环境中执行。默认自动选择 CUDA 或 CPU。如需特定 CUDA 版本，请先按 PyTorch 安装指引安装相应的 2.6.0 版本。

```bash
python -m pip install -r requirements.txt
python sms.py
python verify.py
python plots.py
python sms.py --predict "Are we still meeting at the library after lunch?"
python sms.py --predict "Congratulations! Claim your free prize now. Call 08001234567"
```

在仓库根目录运行。首次训练自动下载并核验 [UCI 官方压缩包](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip)。也可手动保存到 data/sms.zip。再次训练会更新 results 目录内的实验结果。

- sms.py 负责预处理、分层划分、建模、训练、验证集选模、测试及单条推理。
- results/metrics.json 保存参数、类别计数、训练历史、阈值曲线和评估指标。混淆矩阵的行是真实类别，列是预测类别，顺序为 ham、spam。
- results/predictions.csv 保存 UCI 文件行号（从 1 开始）、标签和三组测试分数。results/model.pt 包含验证集选出的神经网络权重、词表及阈值。
- verify.py 重新划分并核对测试行号、标签、指标和模型推理。CPU 与 GPU 的浮点分数可能略有差异，脚本还会检查分类是否相同。
- plots.py 从 metrics.json 绘制 training.png 和 confusion.png。有微软雅黑、思源黑体 Noto Sans CJK SC 或黑体时使用中文，否则使用英文。

## 设计与结果

统一小写，提取英语单词、数字及标点，数字串统一为 NUM。按完整标记序列去重后有 5,133 条记录。固定种子 42，按类别分层划分训练、验证、测试集（4,106 / 513 / 514）。词表及 TF-IDF 仅由训练集拟合。

两组 CNN 各训练 18 轮，在阈值 0.50 下按验证集垃圾类 F1 选轮次，平局取较早轮次。对每种模型在验证集从 0.05 到 0.95 以 0.01 为步长选阈值，平局优先接近 0.50。按调整后验证 F1 选择保存的 CNN。测试集仅用于最后评估。

| 方法 | 阈值 | 验证 F1 | 测试准确率 | 测试 F1 | 误报 / 漏报 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + 逻辑回归 | 0.50 | 95.00% | 99.42% | 97.56% | 1 / 2 |
| TextCNN | 0.50 | 94.12% | 98.83% | 95.00% | 1 / 5 |
| 加权 TextCNN | 0.80 | 94.83% | 98.25% | 92.31% | 1 / 8 |

以上为 RTX 4060 Laptop GPU 单次运行结果，环境差异可能影响重新训练的结果。加权模型在验证集两组 CNN 中胜出，但测试集上普通 CNN 更好。垃圾样本少，建议结合误报与漏报解读。

## 数据和方法来源

- Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目对原数据分词、替换数字并去重。
- Kim, Y. (2014). [Convolutional Neural Networks for Sentence Classification](https://aclanthology.org/D14-1181/). EMNLP. 参考并行卷积与全局最大池化思路。代码由本项目使用 PyTorch 和 scikit-learn 编写，使用了 AI 编程辅助，未复制论文配套代码。
