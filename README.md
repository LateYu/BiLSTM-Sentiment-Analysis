![测试准确率与两条样例预测](assets/sentiment.svg)

# 基于 BiLSTM 的电商评论情感分析系统

[![自动测试](https://github.com/LateYu/BiLSTM-Sentiment-Analysis/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/LateYu/BiLSTM-Sentiment-Analysis/actions/workflows/test.yml)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-C53940)

使用 PyTorch 双向 LSTM 对中文电商评论进行正负二分类。Streamlit 页面支持输入单条评论、上传 CSV 批量预测和导出结果。

**仓库附带[训练好的模型](weights/best_model.pth)，可直接试用。**

[三图读懂模型](#三图读懂模型) · [预测案例](#预测案例) · [快速体验](#快速体验) · [九课学习路线](#九课学习路线) · [测试结果](#测试结果) · [重新训练](#重新训练与评估) · [常见问题](docs/09-常见问题.md)

## 预测案例

**把「不好」换成「不差」，模型能读懂吗？** 以下是使用随附权重在 CPU 上得到的结果。分数为模型对所选类别的 Softmax 输出。

| 人工编写的评论 | 模型判断 | 分数 |
| --- | --- | ---: |
| 一点也不好 | 负面 | 99.09% |
| 一点也不差 | 负面 | 67.41% |
| 物流很快，质量却很差 | 负面 | 94.58% |
| 物流很慢，质量却很好 | 负面 | 51.13% |

「一点也不差」通常带有肯定意味，模型却依然给出了负面判断。最后一句对物流和质量的评价相反，两个类别的分数接近。遇到这类评论，建议分开分析不同方面。

## 快速体验

建议使用 Python 3.10 或 3.11。在项目根目录执行以下命令。

```bash
git clone https://github.com/LateYu/BiLSTM-Sentiment-Analysis.git
cd BiLSTM-Sentiment-Analysis
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_project.py
python -m streamlit run app.py
```

Windows PowerShell 用户可用 `.\.venv\Scripts\Activate.ps1` 替换上面的激活命令。

打开终端显示的本地地址，输入「手机运行流畅，电池耐用」或上传 [示例文件](sample_reviews.csv)。批量输入使用 UTF-8 编码，必须包含 `review` 列，`cat` 列可选。示例评论为人工编写。

预测时，程序从 `weights/best_model.pth` 读取模型参数、词表和最大序列长度。使用已有权重即可预测，无须下载训练数据。也可执行 `python predict.py` 运行命令行示例。

## 三图读懂模型

试着把「手机运行流畅电池耐用」输入模型。下面三张图使用仓库随附的词表和权重，展示它怎样得出判断。

![手机、运行、流畅、电池、耐用分别编码为 89、490、461、280、1376](assets/tokens.png)

**编号只用来查表。** 「耐用」的编号比「流畅」大，不代表它更积极。模型通过编号取出训练时学到的词向量。图中色块只表示数值的正负，与评价的好坏无关。 [第 3 课](docs/03-分词与词表.md)

![读到流畅时，正向已经读过手机和运行，反向已经读过耐用和电池](assets/directions.png)

**沿着箭头读到「流畅」就停一下。** 两个方向已经读过的词不同，灰色部分还没读到。继续读到各自的终点，模型才会把两个方向的最终状态拼起来。 [第 5 课](docs/05-双向循环网络.md)

![分类层给出两个原始分数，Softmax 换算后负面为 4.97%，正面为 95.03%](assets/scores.png)

**95.03% 和首页的 92.58% 有什么区别？** 前者是模型对这句话给出的正面分数。后者来自 6,271 条有标签的测试评论，其中 5,806 条判断正确。 [第 1 课](docs/01-运行第一次预测.md)

## 九课学习路线

以下实验均在项目根目录执行。只使用随附模型时，可先读第 1、8、9 课。

| 课次 | 讲义 | 动手任务 |
| --- | --- | --- |
| 01 | [运行第一次预测](docs/01-运行第一次预测.md) | 比较两条评论的分数 |
| 02 | [清洗与数据划分](docs/02-清洗与数据划分.md) | 检查重复评论和标签冲突 |
| 03 | [分词与词表](docs/03-分词与词表.md) | 追踪一个词的编号 |
| 04 | [变长序列](docs/04-变长序列.md) | 区分有效长度和补齐长度 |
| 05 | [双向循环网络](docs/05-双向循环网络.md) | 推导分类层的输入维度 |
| 06 | [选择最佳权重](docs/06-选择最佳权重.md) | 找出过拟合的迹象 |
| 07 | [读懂误判](docs/07-读懂误判.md) | 用混淆矩阵复算召回率 |
| 08 | [批量分析](docs/08-批量分析.md) | 导出并复核预测结果 |
| 09 | [常见问题](docs/09-常见问题.md) | 定位环境和权重问题 |

## 测试结果

训练共 20 轮，第 4 轮验证准确率最高（92.39%）。以下结果来自该模型在 6,271 条测试评论上的评估，其中负面 3,102 条，正面 3,169 条。

| 准确率 | 宏平均精确率 | 宏平均召回率 | 宏平均 F1 |
| ---: | ---: | ---: | ---: |
| 92.58% | 92.58% | 92.59% | 92.58% |

| 真实类别 | 预测负面 | 预测正面 |
| --- | ---: | ---: |
| 负面 | 2,886 | 216 |
| 正面 | 249 | 2,920 |

**高分也会出错。** 测试集中有 4,801 条评论的预测分数达到 95%，其中 138 条判断错误。若用于筛选投诉，尤其要注意被判成正面的 216 条负面评论。[第 7 课](docs/07-读懂误判.md)给出了复算方法。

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

```mermaid
flowchart LR
    A[中文评论] --> B[jieba 分词与编码] --> C[128 维词向量]
    C --> D[正向 LSTM]
    C --> E[反向 LSTM]
    D --> F[拼接为 256 维]
    E --> F
    F --> G[Dropout 与全连接层] --> H[负面 / 正面]
```


[模型](model.py) 将最多 100 个词映射为 128 维词向量，用双向 LSTM 编码有效序列。两个方向的最终隐藏状态拼接成 256 维向量，经过 Dropout 和线性层得到两类分数。预测时使用 Softmax 转换为概率。

[配置文件](config.py) 默认设置批大小为 64，学习率为 0.001，训练 20 轮，随机种子为 42。设备依次优先选择 CUDA、MPS 和 CPU。修改词表或模型结构后应重新训练和评估。

模型仅输出正面或负面，对中立、反讽和褒贬混合的评论可能判断不准。
