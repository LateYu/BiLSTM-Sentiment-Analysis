"""Streamlit交互界面：streamlit run app.py。"""
import json
import pandas as pd
import streamlit as st
from config import MODEL, RESULTS
from predict import load_model, predict, predict_batch

# 设置浏览器标题和宽屏布局；Streamlit每次交互通常重新执行脚本。
st.set_page_config(page_title='电商评论情感分析', layout='wide')
st.title('基于 BiLSTM 的电商评论情感分析系统')

# 缓存模型，避免每次点击按钮都重新读取权重
# cache_resource缓存模型对象，避免每次交互重复加载；version变化时重新加载。
@st.cache_resource
def get_model(version):
    return load_model()

# 模型文件不存在时提示用户先训练，st.stop终止本次脚本执行。
if not MODEL.exists():
    st.warning('请先运行 split_data.py、build_vocab.py 和 train.py。')
    st.stop()
# 将模型文件修改时间作为缓存参数，重新训练后可自动刷新缓存。
model, vocab, max_length = get_model(MODEL.stat().st_mtime_ns)

# 创建三个标签页，分别负责单条预测、批量分析和评估展示。
single, batch, evaluation = st.tabs(['单条预测', '批量分析', '模型评估'])
with single:
    # 文本框返回用户输入的字符串，第二个参数是默认示例。
    text = st.text_area('请输入评论', '商品质量很好，下次还会购买！')
    # 按钮被点击时返回True；只有此时才执行预测逻辑。
    if st.button('开始分析'):
        # strip去掉首尾空白，防止空评论进入模型。
        if not text.strip():
            st.warning('请输入有效评论。')
        else:
            # 调用predict.py的单条预测函数，返回类别和概率字典。
            result = predict(text, model, vocab, max_length)
            st.metric('预测结果', result['sentiment'])
            st.metric('模型置信度', f"{result['confidence']:.2%}")
            # 将两个类别概率构造成Series并绘制柱状图。
            st.bar_chart(pd.Series({'负面': result['negative'], '正面': result['positive']}))
            st.caption('置信度是模型输出概率，不代表实际正确率。')
with batch:
    # 限制上传文件类型为CSV，返回上传文件对象或None。
    uploaded = st.file_uploader('上传包含 review 列的 UTF-8 CSV 文件', type='csv')
    if uploaded is not None:
        try:
            # Pandas直接读取上传文件，utf-8-sig兼容Excel导出的UTF-8 CSV。
            df = pd.read_csv(uploaded, encoding='utf-8-sig')
            if 'review' not in df.columns:
                st.error('CSV必须包含 review 列。')
            else:
                # 删除缺失评论并复制表格，下一行进一步过滤纯空白评论。
                df = df.dropna(subset=['review']).copy()
                df = df[df['review'].astype(str).str.strip() != '']
                if df.empty:
                    st.warning('没有有效评论。')
                # 只有存在有效评论且点击按钮时才开始批量预测。
                elif st.button('批量预测'):
                    with st.spinner('正在分析评论……'):
                        # 将评论列转成字符串列表，调用批量预测函数。
                        predictions = predict_batch(df['review'].astype(str).tolist(), model, vocab, max_length)
                    # 把每条预测结果写入对应行，保持输入输出顺序一致。
                    df['predicted_sentiment'] = [p['sentiment'] for p in predictions]
                    df['confidence'] = [p['confidence'] for p in predictions]
                    # session_state在脚本重新执行时保留预测结果，避免点击下载后结果消失。
                    st.session_state['batch_result'] = df
                    # 保存原始上传文件字节，用于确认缓存结果属于当前文件。
                    st.session_state['batch_source'] = uploaded.getvalue()
                # 只有缓存存在且当前文件内容一致时才展示旧结果。
                if 'batch_result' in st.session_state and st.session_state.get('batch_source') == uploaded.getvalue():
                    result_df = st.session_state['batch_result']
                    st.dataframe(result_df)
                    # 布尔序列求平均即正面预测比例；这是模型预测好评率，不是真实标签统计。
                    st.metric('预测好评率', f"{(result_df['predicted_sentiment'] == '正面评价').mean():.2%}")
                    st.bar_chart(result_df['predicted_sentiment'].value_counts())
                    if 'cat' in result_df.columns:
                        # crosstab统计各商品类别与预测情感的交叉频数。
                        st.bar_chart(pd.crosstab(result_df['cat'], result_df['predicted_sentiment']))
                    # 将结果编码为带BOM的UTF-8 CSV，便于Excel显示中文。
                    st.download_button('导出预测结果', result_df.to_csv(index=False).encode('utf-8-sig'), 'predictions.csv', 'text/csv')
        # 捕获常见数据格式和编码错误，并在页面显示原因。
        except (ValueError, UnicodeError) as exc:
            st.error(f'读取失败：{exc}')
with evaluation:
    # 测试完成后才存在metrics.json，读取其中的实际评估指标。
    if (RESULTS / 'metrics.json').exists():
        metrics = json.loads((RESULTS / 'metrics.json').read_text())
        # 按指标数量创建并排显示区域。
        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, f'{value:.2%}')
    # 依次检查训练和测试图表是否存在，存在才展示。
    for name in ['loss.png', 'acc.png', 'confusion_matrix.png', 'metrics.png']:
        if (RESULTS / name).exists():
            st.image(str(RESULTS / name), caption=name)
    if not (RESULTS / 'metrics.json').exists():
        st.info('运行 test.py 后查看完整测试指标。')
