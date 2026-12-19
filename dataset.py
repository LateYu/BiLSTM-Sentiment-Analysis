"""分词、数字编码及PyTorch数据集。训练和预测共用同一套预处理。"""
import jieba
import torch
import pandas as pd
from torch.utils.data import Dataset
from config import MAX_LENGTH


# 输入一条评论，返回分词后的字符串列表。例如“手机很好用”可能切分为多个词。
def tokenize(text):
    # 不删除“不”“没”等词，也保留标点；过滤纯空白词
    # jieba.lcut返回列表；列表推导式只保留strip后非空的词。
    return [word for word in jieba.lcut(str(text)) if word.strip()]


# 输入文本、词表和最大长度；返回LongTensor及补零前的有效词数。
def encode(text, vocab, max_length=MAX_LENGTH):
    # 将词转换为编号，未登录词用1表示，截断过长评论
    # 先截取最多100个词，再查词表；get(word,1)表示找不到时使用UNK编号1。
    ids = [vocab.get(word, 1) for word in tokenize(text)[:max_length]]
    if not ids:
        ids = [1]  # LSTM要求有效序列长度至少为1
    # 记录有效长度必须在补零之前，否则LSTM会把填充位置当作真实词语。
    length = len(ids)
    # 在末尾补0，使每条评论具有相同长度，便于组成批次
    # 例如最大长度5，原编号[8,9]，补齐后为[8,9,0,0,0]，有效长度仍为2。
    ids += [0] * (max_length - length)
    # Embedding需要整数索引，因此dtype使用torch.long，而不是float。
    return torch.tensor(ids, dtype=torch.long), length


# 继承PyTorch Dataset，DataLoader会调用下面的长度和索引方法。
class ReviewDataset(Dataset):
    # path是CSV路径，vocab是词语到编号的字典；初始化时把所有样本编码到内存。
    def __init__(self, path, vocab):
        df = pd.read_csv(path, keep_default_na=False)
        # 提前分词编码一次，避免每轮训练重复分词
        self.samples = []
        # zip将每条评论与对应标签配对，保证输入与监督目标一一对应。
        for review, label in zip(df['review'], df['label']):
            ids, length = encode(review, vocab)
            # 每个样本是三元组：固定长度词编号张量、有效长度、整数标签。
            self.samples.append((ids, length, int(label)))

    # 返回样本总数，DataLoader据此计算批次数。
    def __len__(self):
        return len(self.samples)

    # 根据索引取出一个样本，DataLoader自动把多个样本堆叠成批次。
    def __getitem__(self, index):
        return self.samples[index]
