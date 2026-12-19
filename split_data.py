"""清洗原始评论，并按8:1:1分层划分。"""
import pandas as pd
from sklearn.model_selection import train_test_split
from config import RAW, DATA, SEED


# 入口函数：读取原始CSV，清洗后保存三个独立的数据集，不返回数据。
def main():
    # utf-8-sig 可兼容带BOM的UTF-8文件；原始表应包含cat、label、review三列。
    df = pd.read_csv(RAW, encoding='utf-8-sig')
    # 只保留需要的字段，删除缺失值和非法标签
    # cat为商品类别，label为情感标签，review为评论；dropna删除任一字段缺失的行。
    df = df[['cat', 'label', 'review']].dropna().copy()
    # 无法转成数字的标签变成NaN，下一行将它们与其他非法标签一起过滤。
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df[df['label'].isin([0, 1])].copy()
    # 交叉熵要求类别编号为整数，因此统一标签类型。
    df['label'] = df['label'].astype(int)
    # 统一空白字符，保留否定词、标点等情感线索
    # 正则表达式将连续空白替换成一个空格，strip去掉首尾空白，不删除否定词。
    df['review'] = df['review'].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    df = df[df['review'] != '']
    # 删除标签冲突的重复评论，再去重，防止同一文本跨集合泄漏
    # 按评论文本分组，nunique统计不同标签数；transform将统计结果对应回每一行。
    counts = df.groupby('review')['label'].transform('nunique')
    # 同一文本若有两个不同标签则全部删除；剩余相同文本只保留第一条，防止数据泄漏。
    df = df[counts == 1].drop_duplicates('review')
    # stratify保证各集合的正负样本比例接近
    # 先取80%训练数据，剩余20%暂存rest；stratify按标签分层抽样。
    train, rest = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df['label'])
    # 将剩余20%平分，所以验证集和测试集各约占总量10%。
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=rest['label'])
    for name, part in [('train', train), ('val', val), ('test', test)]:
        # index=False 不把DataFrame行号写入CSV；utf-8-sig方便Excel打开中文。
        part.to_csv(DATA / f'{name}.csv', index=False, encoding='utf-8-sig')
        # value_counts统计每个标签的样本数量，用于检查划分是否均衡。
        print(name, len(part), part['label'].value_counts().to_dict())


# 仅在直接运行本文件时执行入口；被其他模块导入时不会自动运行。
if __name__ == '__main__':
    main()
