"""只从训练集统计词频并建立词语到整数编号的映射。"""
import json
from collections import Counter
import pandas as pd
from config import DATA, VOCAB, MIN_FREQ
from dataset import tokenize


# 入口函数：仅使用训练集构建词表，避免提前利用验证集和测试集的信息。
def main():
    # keep_default_na=False 防止某些正常文本被Pandas自动识别为缺失值。
    df = pd.read_csv(DATA / 'train.csv', keep_default_na=False)
    # Counter 是计数器，例如出现两次“好用”就记录为2。
    counter = Counter()
    for review in df['review']:
        # tokenize返回词语列表，update将每个词的出现次数累加。
        counter.update(tokenize(review))
    # PAD用于补齐长度，编号0；UNK用于词表中不存在的词，编号1。
    vocab = {'<PAD>': 0, '<UNK>': 1}
    # 按词频从高到低分配编号，过滤低频词
    # most_common按词频降序返回(词语, 次数)，依次遍历。
    for word, count in counter.most_common():
        if count >= MIN_FREQ and word not in vocab:
            # 当前词表长度就是下一个可用编号，保证编号连续。
            vocab[word] = len(vocab)
    # JSON保存词语与编号的对应关系；ensure_ascii=False保留中文，indent=2便于阅读。
    VOCAB.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding='utf-8')
    print('词表大小:', len(vocab))


# 仅在直接运行本文件时执行入口；被其他模块导入时不会自动运行。
if __name__ == '__main__':
    main()
