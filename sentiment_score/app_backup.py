import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# 页面设置
st.set_page_config(page_title="Sentiment Model Visualization", layout="wide")
st.title("Sentiment Model Predictions and Feature Importance")

# 文件路径
predictions_path = "data/processed/all_predictions.csv"
feature_importance_path = "data/processed/feature_importance.csv"

# 读取 CSV 文件
try:
    predictions_df = pd.read_csv(predictions_path, parse_dates=["Date"])
except Exception as e:
    st.error(f"Error loading predictions CSV: {e}")
    predictions_df = None

try:
    feature_df = pd.read_csv(feature_importance_path)
except Exception as e:
    st.error(f"Error loading feature importance CSV: {e}")
    feature_df = None

# ---------------------------
# 选择模型和数据集（Train/Test）绘制 True vs Predicted 曲线
if predictions_df is not None:
    # ---------------------------
    # 选择模型和数据集（Train/Test）绘制 True vs Predicted 曲线
    st.subheader("📈 True vs Predicted Over Time")
    model_list = predictions_df["Model"].unique().tolist()
    selected_model = st.selectbox("Select Model", model_list)
    split_list = predictions_df["Split"].unique().tolist()
    selected_split = st.radio("Select Data Split", split_list, horizontal=True)

    filtered = predictions_df[(predictions_df["Model"] == selected_model) &
                                (predictions_df["Split"] == selected_split)]
    filtered = filtered.sort_values("Date")

    if not filtered.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(filtered["Date"], filtered["True"], marker="o", label="True")
        ax.plot(filtered["Date"], filtered["Predicted"], marker="x", label="Predicted")
        ax.set_title(f"{selected_model} - {selected_split} Set")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sentiment Score")
        ax.legend()
        st.pyplot(fig)
    else:
        st.warning("No data available for the selected options.")

# ---------------------------
# 展示特征重要性 / 系数
if feature_df is not None:
    st.subheader("🧠 Feature Importance / Coefficients")
    
    model_options = feature_df["Model"].unique().tolist()
    selected_model_feat = st.selectbox("Select Model for Feature Visualization", model_options)

    model_feat_df = feature_df[feature_df["Model"] == selected_model_feat].sort_values(by="Value", ascending=False)

    if not model_feat_df.empty:
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.barh(model_feat_df["Feature"], model_feat_df["Value"], color="skyblue")
        ax2.set_title(f"{selected_model_feat} Feature Importance / Coefficients")
        ax2.set_xlabel("Value")
        ax2.invert_yaxis()  # 大的在上面
        st.pyplot(fig2)
    else:
        st.warning("No feature importance data available for the selected model.")
