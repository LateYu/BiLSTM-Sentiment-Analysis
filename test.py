"""在独立测试集评估最佳模型，保存指标、混淆矩阵和错误样本。"""
import json
import pandas as pd
import matplotlib
# Agg为非交互绘图后端，只保存图片而不弹窗，必须在导入pyplot前设置。
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from config import DATA, RESULTS
from predict import load_model, predict_batch


# 独立测试入口：加载最佳模型，预测测试集，保存指标和错误样本。
def main():
    # 读取从未参与训练及模型选择的测试集。
    df = pd.read_csv(DATA / 'test.csv', keep_default_na=False)
    model, vocab, max_length = load_model()
    # 批量预测所有评论，保持与CSV原始行顺序一致。
    predictions = predict_batch(df['review'].tolist(), model, vocab, max_length)
    # y_true是真实标签，y_pred是模型预测标签，二者必须一一对应。
    y_true = df['label'].astype(int).tolist()
    y_pred = [p['label'] for p in predictions]
    # Precision/Recall/F1采用宏平均，两个类别具有相同权重
    # Accuracy为正确比例；Precision为预测为某类时正确的比例；Recall为真实某类被找出的比例；F1为精确率和召回率的调和平均。macro对两类等权平均，zero_division=0避免分母为零时警告。
    metrics = dict(Accuracy=accuracy_score(y_true, y_pred), Precision=precision_score(y_true, y_pred, average='macro', zero_division=0), Recall=recall_score(y_true, y_pred, average='macro', zero_division=0), F1=f1_score(y_true, y_pred, average='macro', zero_division=0))
    print(metrics)
    # 将指标写为JSON，Streamlit可直接读取。
    (RESULTS / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    # 分类报告包含每类precision、recall、F1及support（样本数）。
    report = classification_report(y_true, y_pred, labels=[0,1], target_names=['Negative','Positive'], zero_division=0)
    print(report)
    (RESULTS / 'report.txt').write_text(report, encoding='utf-8')
    # 混淆矩阵行是真实类别，列是预测类别；对角线为正确预测，非对角线为误判。
    matrix = confusion_matrix(y_true, y_pred, labels=[0,1])
    plt.figure(figsize=(5,4))
    # annot显示格内计数，fmt=d显示整数，cmap设置配色。
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative','Positive'], yticklabels=['Negative','Positive'])
    # 设置横纵轴名称并调整布局，避免文字被裁切。
    plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.tight_layout()
    plt.savefig(RESULTS / 'confusion_matrix.png', dpi=160); plt.close()
    # 绘制四个指标的柱状图，纵轴固定0到1便于比较。
    plt.figure(); plt.bar(list(metrics), list(metrics.values())); plt.ylim(0,1); plt.tight_layout()
    plt.savefig(RESULTS / 'metrics.png', dpi=160); plt.close()
    # 在原测试表中新增预测类别和置信度，保留原评论便于分析。
    df['predicted_label'] = y_pred
    df['confidence'] = [p['confidence'] for p in predictions]
    df.to_csv(RESULTS / 'test_predictions.csv', index=False, encoding='utf-8-sig')
    # 筛选真实标签与预测标签不同的行，单独保存错误案例。
    df[df['label'] != df['predicted_label']].to_csv(RESULTS / 'errors.csv', index=False, encoding='utf-8-sig')


# 仅在直接运行本文件时执行入口；被其他模块导入时不会自动运行。
if __name__ == '__main__':
    main()
