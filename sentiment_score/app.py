import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# 页面设置
st.set_page_config(page_title="情感模型可视化", layout="wide")
st.title("特色指标预测")

# 文件路径
predictions_path = "data/processed/all_predictions.csv"
feature_importance_path = "data/processed/feature_importance.csv"

# 读取 CSV 文件
try:
    predictions_df = pd.read_csv(predictions_path, parse_dates=["Date"])
except Exception as e:
    st.error(f"加载预测结果CSV文件时出错: {e}")
    predictions_df = None

try:
    feature_df = pd.read_csv(feature_importance_path)
except Exception as e:
    st.error(f"加载特征重要性CSV文件时出错: {e}")
    feature_df = None

# ---------------------------
# 选择模型和数据集（Train/Test）绘制 True vs Predicted 曲线
if predictions_df is not None:
    # ---------------------------
    # 选择模型和数据集（Train/Test）绘制 True vs Predicted 曲线
    st.subheader(" 真实值 vs 预测值")
    model_list = predictions_df["Model"].unique().tolist()
    selected_model = st.selectbox("选择模型", model_list)
    split_list = predictions_df["Split"].unique().tolist()
    selected_split = st.radio("选择数据集", split_list, horizontal=True)

    filtered = predictions_df[(predictions_df["Model"] == selected_model) &
                                (predictions_df["Split"] == selected_split)]
    filtered = filtered.sort_values("Date")

    if not filtered.empty:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(filtered["Date"], filtered["True"], marker="o", label="真实值")
        ax.plot(filtered["Date"], filtered["Predicted"], marker="x", label="预测值")
        ax.set_title(f"{selected_model}")
        ax.set_xlabel("日期")
        ax.set_ylabel("情感分数")
        ax.legend()
        st.pyplot(fig)
    else:
        st.warning("所选选项没有可用数据。")

# ---------------------------
# 展示特征重要性 / 系数
if feature_df is not None:
    st.subheader(" 特征重要性")
    
    model_options = feature_df["Model"].unique().tolist()
    selected_model_feat = st.selectbox("选择模型进行特征可视化", model_options)

    model_feat_df = feature_df[feature_df["Model"] == selected_model_feat].sort_values(by="Value", ascending=False)

    if not model_feat_df.empty:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.barh(model_feat_df["Feature"], model_feat_df["Value"], color="skyblue")
        ax2.set_title(f"{selected_model_feat} 特征重要性 / 系数")
        ax2.set_xlabel("数值")
        ax2.invert_yaxis()  # 大的在上面
        st.pyplot(fig2)
    else:
        st.warning("所选模型没有可用的特征重要性数据。")
