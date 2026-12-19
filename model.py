"""Embedding + 双向LSTM + 全连接分类层。"""
import torch
from torch import nn
from config import EMBEDDING_DIM, HIDDEN_SIZE, DROPOUT


# 继承nn.Module，PyTorch据此管理网络参数、设备迁移和训练模式。
class BiLSTM(nn.Module):
    # vocab_size是词表大小；embedding_dim是词向量维度；hidden_size是单方向隐藏维度；dropout是失活概率。
    def __init__(self, vocab_size, embedding_dim=EMBEDDING_DIM, hidden_size=HIDDEN_SIZE, dropout=DROPOUT):
        # 初始化父类，必须先调用它才能注册后面的网络层。
        super().__init__()
        # 输入[B,T] -> 词向量[B,T,128]，0号填充词不参与更新
        # Embedding相当于可训练的查找表，形状为[词表大小,128]；输入必须是整数编号。
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        # 两个方向各输出128维隐藏特征
        # batch_first=True使输入排列为[批大小,序列长度,特征维度]；bidirectional=True启用两个方向。
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        # Dropout只在训练模式随机置零特征，降低对少数特征的依赖。
        self.dropout = nn.Dropout(dropout)
        # 双向各128维，拼接成256维；Linear将256维映射为两个类别的原始分数。
        self.fc = nn.Linear(hidden_size * 2, 2)

    # forward定义前向传播；x形状[B,T]，lengths形状[B]，返回[B,2]。B是批大小，T是最大词数。
    def forward(self, x, lengths):
        # 例如64条评论、每条100个词，输出从[64,100]变为[64,100,128]。
        x = self.embedding(x)
        # 打包有效词序列，避免补零影响双向隐藏状态；长度必须在CPU上
        # pack将补零部分排除；enforce_sorted=False允许输入长度未排序；lengths必须位于CPU。
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        # LSTM返回序列输出以及(h_n,c_n)。这里不使用序列输出和细胞状态，只取最终隐藏状态。
        _, (hidden, cell) = self.lstm(packed)
        # hidden形状为[2,B,H]，拼接两个方向的最终隐藏状态
        # hidden[-2]为最后一层正向状态，hidden[-1]为反向状态，各[B,128]；dim=1沿特征维拼接。
        features = torch.cat([hidden[-2], hidden[-1]], dim=1)
        # 输出[B,2]原始分数，交叉熵内部会处理归一化
        # 先Dropout再Linear得到[B,2]；训练不提前Softmax，因为CrossEntropyLoss内部处理。
        return self.fc(self.dropout(features))
