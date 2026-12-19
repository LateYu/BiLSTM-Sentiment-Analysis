"""加载训练好的模型，支持单条及批量评论预测。"""
import torch
from config import MODEL, DEVICE, LABELS, BATCH_SIZE
from dataset import encode
from model import BiLSTM


# 加载自己训练生成的checkpoint，返回模型、词表、最大长度。
def load_model():
    # 仅加载自己训练生成的权重文件；同时恢复对应词表和网络参数
    # map_location允许在CPU加载GPU训练的权重；weights_only限制反序列化类型。
    checkpoint = torch.load(MODEL, map_location=DEVICE, weights_only=True)
    # 根据checkpoint记录的参数重建相同网络结构。
    model = BiLSTM(**checkpoint['params']).to(DEVICE)
    # 将训练得到的参数复制到新建网络。
    model.load_state_dict(checkpoint['state_dict'])
    # 切换评估模式，关闭Dropout，使预测不受随机失活影响。
    model.eval()
    return model, checkpoint['vocab'], checkpoint['max_length']


# inference_mode关闭自动求导及额外跟踪，适用于纯预测。
@torch.inference_mode()
# texts是评论列表；返回与输入顺序一致的结果字典列表。
def predict_batch(texts, model, vocab, max_length):
    results = []
    # 每次最多处理BATCH_SIZE条，避免一次性预测大量文本占用过多内存。
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        # 复用训练时的分词、编号、截断和填充规则。
        encoded = [encode(text, vocab, max_length) for text in batch]
        # stack把多个[T]张量堆叠为[B,T]，并移动到模型设备。
        x = torch.stack([item[0] for item in encoded]).to(DEVICE)
        # 收集每条评论有效长度，保留CPU张量。
        lengths = torch.tensor([item[1] for item in encoded])
        # Softmax将两个类别分数转换为概率
        # dim=1表示对每条评论的两个分数做Softmax，两类概率之和约为1。
        probabilities = torch.softmax(model(x, lengths), dim=1).cpu()
        for p in probabilities:
            # argmax返回概率最大的类别编号，int将标量张量转为Python整数。
            label = int(p.argmax())
            # 结果包含编号、中文类别、最大概率以及两个类别各自的概率；概率并非校准后的正确率。
            results.append(dict(label=label, sentiment=LABELS[label], confidence=float(p[label]), negative=float(p[0]), positive=float(p[1])))
    return results


# 单条预测复用批量函数，将字符串包装成只有一个元素的列表，再取第一项。
def predict(text, model, vocab, max_length):
    return predict_batch([text], model, vocab, max_length)[0]


# 仅在直接运行本文件时执行入口；被其他模块导入时不会自动运行。
if __name__ == '__main__':
    # 直接运行本文件时加载模型，用两条示例评论演示预测。
    model, vocab, max_length = load_model()
    for text in ['商品质量很好，下次还会购买！', '物流太慢，质量也很差。']:
        print(text, predict(text, model, vocab, max_length))
