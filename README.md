# 基于 BiLSTM 的电商评论情感分析系统

使用 PyTorch 双向 LSTM 对中文电商评论进行正负二分类。Streamlit 页面支持输入单条评论、上传 CSV 批量预测和导出结果。

## 快速体验

建议使用 Python 3.10 或 3.11。在项目根目录执行以下命令。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Windows PowerShell 用户可用 `.\.venv\Scripts\Activate.ps1` 替换上面的激活命令。

打开终端显示的本地地址，输入「手机运行流畅，电池耐用」或上传 [示例文件](sample_reviews.csv)。批量输入使用 UTF-8 编码，必须包含 `review` 列，`cat` 列可选。示例评论为人工编写。

预测时，程序从 `weights/best_model.pth` 读取模型参数、词表和最大序列长度。使用已有权重即可预测，无须下载训练数据。也可执行 `python predict.py` 运行命令行示例。

## 测试结果

训练共 20 轮，第 4 轮验证准确率最高（92.39%）。以下结果来自该模型在 6,271 条测试评论上的评估，其中负面 3,102 条，正面 3,169 条。

| 准确率 | 宏平均精确率 | 宏平均召回率 | 宏平均 F1 |
| ---: | ---: | ---: | ---: |
| 92.58% | 92.58% | 92.59% | 92.58% |

[分类报告](results/report.txt) · [评估指标](results/metrics.json) · [逐轮训练记录](results/history.csv)

| 训练与验证准确率 | 训练与验证损失 |
| --- | --- |
| ![准确率曲线](results/acc.png) | ![损失曲线](results/loss.png) |

| 测试集混淆矩阵 | 测试集指标 |
| --- | --- |
| ![混淆矩阵](results/confusion_matrix.png) | ![指标对比](results/metrics.png) |

## 重新训练与评估

从 [ChineseNlpCorpus 下载 online_shopping_10_cats](https://github.com/SophonPlus/ChineseNlpCorpus/raw/master/datasets/online_shopping_10_cats/online_shopping_10_cats.zip)，解压后将 CSV 放到 `data/raw/online_shopping_10_cats.csv`。数据包含商品类别 `cat`、情感标签 `label` 和评论 `review`。0 表示负面，1 表示正面。仓库不分发原始评论，使用数据前请核实授权范围。

如需保留原模型和评估文件，请先备份 `weights/` 和 `results/`。按顺序运行以下命令。

```bash
python split_data.py
python build_vocab.py
python train.py
python test.py
```

1. 清洗、去重后按 8∶1∶1 分层划分训练集、验证集和测试集。
2. 仅用训练集构建词表，默认保留出现至少 2 次的词。
3. 使用交叉熵损失训练，保存验证准确率最高的模型。
4. 在独立测试集上评估。精确率、召回率和 F1 使用宏平均。包含评论原文的预测明细与错误样本仅保存在本地。

## 模型与配置

[模型](model.py) 将最多 100 个词映射为 128 维词向量，用双向 LSTM 编码有效序列。两个方向的最终隐藏状态拼接成 256 维向量，经过 Dropout 和线性层得到两类分数。预测时使用 Softmax 转换为概率。

[配置文件](config.py) 默认设置批大小为 64，学习率为 0.001，训练 20 轮，随机种子为 42。设备依次优先选择 CUDA、MPS 和 CPU。修改词表或模型结构后应重新训练和评估。

模型仅输出正面或负面，对中立、反讽和褒贬混合的评论可能判断不准。
