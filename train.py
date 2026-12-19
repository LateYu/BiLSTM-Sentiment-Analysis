"""训练、验证、保存最佳权重和绘制学习曲线。"""
import json
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # 保存图片，不弹出窗口
import matplotlib.pyplot as plt
# 导入config中的路径、设备及超参数，方便集中调整实验。
from config import *
from dataset import ReviewDataset
from model import BiLSTM


# 执行一轮训练或验证。model是网络，loader提供批数据，criterion计算损失，optimizer可选；返回平均损失和准确率。
def run_epoch(model, loader, criterion, optimizer=None):
    # 有优化器就是训练，否则就是验证；验证关闭Dropout及梯度计算
    # 通过是否传入优化器区分模式：训练更新参数，验证仅评估。
    training = optimizer is not None
    # train(True)开启Dropout，train(False)等价于eval()，关闭Dropout。
    model.train(training)
    # 分别累计样本损失之和、预测正确数和已处理样本数。
    total_loss, correct, total = 0.0, 0, 0
    # 训练开启自动求导，验证关闭梯度以节省内存和计算。
    with torch.set_grad_enabled(training):
        # DataLoader每次返回词编号[B,100]、有效长度[B]、标签[B]。
        for x, lengths, labels in loader:
            # 输入和标签移动到模型所在设备；lengths留在CPU供打包序列使用。
            x, labels = x.to(DEVICE), labels.to(DEVICE)
            if training:
                # PyTorch默认累积梯度，因此每个批次反向传播前必须清零。
                optimizer.zero_grad()  # 清空上一批梯度
            # 调用forward得到[B,2]原始分类分数，每行对应一条评论。
            logits = model(x, lengths)
            # 交叉熵比较原始分数与整数标签，返回当前批次平均损失。
            loss = criterion(logits, labels)
            if training:
                # 反向传播根据损失计算每个可训练参数的梯度。
                loss.backward()  # 反向传播计算梯度
                # 将梯度整体范数限制为5，缓解循环神经网络可能出现的梯度爆炸。
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                # Adam根据梯度及历史统计量更新权重，完成一个训练批次。
                optimizer.step()  # 更新模型参数
            # 按样本数累计损失，避免最后一个小批次造成偏差
            # loss.item取Python数值；乘当前批大小恢复损失总和，最后再除总样本数。
            total_loss += loss.item() * labels.size(0)
            # argmax(dim=1)找每行最大分数的类别；与真实标签比较后求和得到正确数。
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    # 准确率=正确样本数/总样本数，返回0到1之间的比例。
    return total_loss / total, correct / total


# 主训练流程：初始化、加载数据、循环训练验证、保存最佳模型、绘制曲线。
def main():
    # 分别固定Python、NumPy、PyTorch随机种子，尽量减少实验随机差异。
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    # 读取训练集构建的词表，训练和验证必须使用同一份编号映射。
    vocab = json.loads(VOCAB.read_text(encoding='utf-8'))
    # shuffle=True每轮打乱训练样本，避免模型过度依赖固定顺序。
    train_loader = DataLoader(ReviewDataset(DATA / 'train.csv', vocab), batch_size=BATCH_SIZE, shuffle=True)
    # 验证不需要打乱，也不参与参数更新。
    val_loader = DataLoader(ReviewDataset(DATA / 'val.csv', vocab), batch_size=BATCH_SIZE)
    # 保存模型构造参数，预测时可按训练时的结构重建模型。
    params = dict(vocab_size=len(vocab), embedding_dim=EMBEDDING_DIM, hidden_size=HIDDEN_SIZE, dropout=DROPOUT)
    # **params将字典展开为关键字参数；to将模型移动到CPU或CUDA。
    model = BiLSTM(**params).to(DEVICE)
    # CrossEntropyLoss适合互斥多分类，此处为正负两个类别。
    criterion = nn.CrossEntropyLoss()
    # Adam接收模型可训练参数和学习率。
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # 初始最佳准确率设为-1，保证首轮正常验证后可以保存模型。
    best_acc = -1.0
    # 列表保存每轮损失和准确率，供后续绘图。
    history = []
    print('训练设备:', DEVICE)
    # range从1到EPOCHS（包含EPOCHS），每轮完整遍历训练集。
    for epoch in range(1, EPOCHS + 1):
        # 传入optimizer，开启梯度和参数更新。
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        # 不传optimizer，只进行验证，不改变模型权重。
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        # 将本轮五项指标保存为字典，最终转成表格。
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, train_acc=train_acc, val_acc=val_acc))
        print(f'Epoch {epoch}/{EPOCHS} | train loss={train_loss:.4f} acc={train_acc:.2%} | val loss={val_loss:.4f} acc={val_acc:.2%}')
        # 只根据验证集准确率选模型，不使用测试集调参
        # 仅当验证准确率严格提高时覆盖旧权重，测试集不参与选择。
        if val_acc > best_acc:
            best_acc = val_acc
            # checkpoint同时保存权重、结构参数、词表和最大长度，避免预测时配置不一致。
            torch.save(dict(state_dict=model.state_dict(), params=params, vocab=vocab, max_length=MAX_LENGTH), MODEL)
            print('已保存最佳模型')
    # 每个字典对应表格一行，每个键对应一列。
    df = pd.DataFrame(history)
    df.to_csv(RESULTS / 'history.csv', index=False)
    # 循环绘制loss和acc两张图，每张包含训练和验证曲线。
    for metric in ['loss', 'acc']:
        plt.figure()
        # 横轴为训练轮次，纵轴为对应指标。
        plt.plot(df['epoch'], df[f'train_{metric}'], label='Train')
        plt.plot(df['epoch'], df[f'val_{metric}'], label='Validation')
        plt.xlabel('Epoch'); plt.ylabel(metric); plt.legend(); plt.tight_layout()
        # dpi控制图片分辨率；close释放图形资源，避免反复绘图占用内存。
        plt.savefig(RESULTS / f'{metric}.png', dpi=160)
        plt.close()


# 仅在直接运行本文件时执行入口；被其他模块导入时不会自动运行。
if __name__ == '__main__':
    main()
