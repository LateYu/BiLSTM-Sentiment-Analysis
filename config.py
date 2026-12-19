"""集中管理路径和超参数，修改这里即可调整实验。"""
# Path 用于拼接跨平台路径，不需要手动区分 Windows 和 macOS 的斜杠。
from pathlib import Path
import torch

# __file__ 是当前脚本路径，resolve 转为绝对路径，parent 取所在目录；因此从 PyCharm 运行也能找到数据。
ROOT = Path(__file__).resolve().parent
# 以下路径均以项目根目录为基准，/ 是 Path 提供的路径拼接运算符。
DATA = ROOT / 'data'
RAW = DATA / 'raw' / 'online_shopping_10_cats.csv'
WEIGHTS = ROOT / 'weights'
RESULTS = ROOT / 'results'
VOCAB = WEIGHTS / 'vocab.json'
MODEL = WEIGHTS / 'best_model.pth'
# 固定随机种子，让数据划分及初始化尽可能可复现，但不同设备不保证完全一致。
SEED = 42
MAX_LENGTH = 100  # 每条评论最多保留100个词
MIN_FREQ = 2     # 低频词统一映射为未知词
# 每次送入网络的评论数量；最后一批可能不足64条。
BATCH_SIZE = 64
# 完整遍历训练集20次；初次调试可以改成1。
EPOCHS = 20
# Adam 每次更新参数的学习率，过大可能震荡，过小可能收敛缓慢。
LR = 0.001
# 每个词用128个可学习的浮点数表示，并非预训练词向量。
EMBEDDING_DIM = 128
# 每个方向的LSTM隐藏状态维度为128，双向拼接后为256。
HIDDEN_SIZE = 128
# 训练时随机将50%的分类特征置零，验证和预测时关闭。
DROPOUT = 0.5
# 默认CPU，避免部分版本MPS不支持打包序列；有NVIDIA显卡优先使用CUDA。
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
# DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# 列表下标就是类别编号：0为负面，1为正面。
LABELS = ['负面评价', '正面评价']
for folder in [DATA / 'raw', WEIGHTS, RESULTS]:
    # parents=True 自动创建上级目录；exist_ok=True 表示已存在也不报错。
    folder.mkdir(parents=True, exist_ok=True)
