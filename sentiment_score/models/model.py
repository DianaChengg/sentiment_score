import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# -----------------------
# 创建特征
def create_features(df):
    df = df.copy()
    df['Up_Down_Ratio'] = df['Up_Volume'] / (df['Up_Volume'] + df['Down_Volume'])
    df['LimitUp_Down_Ratio'] = df['Limit_Up_Count'] / (df['Limit_Up_Count'] + df['Limit_Down_Count'])
    df['Board_Total'] = df[['First_Board_Count', 'Second_Board_Count', 'Third_Board_Count', 'Fourth_Board_Count']].sum(axis=1)
    df['Board_Weighted'] = (
        1*df['First_Board_Count'] + 
        2*df['Second_Board_Count'] + 
        3*df['Third_Board_Count'] + 
        4*df['Fourth_Board_Count']
    )
    df['Log_Total_Vol_Diff'] = np.log1p(np.abs(df['Total_Vol_Diff']))
    return df

# -----------------------
# 多重共线性分析
def analyze_multicollinearity(df, threshold=0.9, verbose=True):
    corr_matrix = df.corr().abs()
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = set()
    for col in upper_triangle.columns:
        high_corr = upper_triangle[col][upper_triangle[col] > threshold]
        if not high_corr.empty:
            drop_cols = list(high_corr.index)
            if verbose:
                print(f"\n🚨 High correlation with {col}: {drop_cols}")
            to_drop.update(drop_cols)

    selected_features = [col for col in df.columns if col not in to_drop]

    if verbose:
        print("\n✅ Recommended features to keep:")
        for feat in selected_features:
            print(f"  • {feat}")

    return selected_features

# -----------------------
# 模型训练 + 输出预测值和特征重要性
def run_all_models_with_predictions(X, y):
    X = X.copy()
    y = y.copy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    dates_train = X_train.index
    dates_test = X_test.index

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    }

    all_predictions = []
    feature_rows = []

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)

        y_pred_train = np.clip(model.predict(X_train_scaled), 0, 100)
        y_pred_test = np.clip(model.predict(X_test_scaled), 0, 100)

        train_df = pd.DataFrame({
            "Date": dates_train,
            "Model": name,
            "Split": "Train",
            "True": y_train.values.ravel(),
            "Predicted": y_pred_train
        })

        test_df = pd.DataFrame({
            "Date": dates_test,
            "Model": name,
            "Split": "Test",
            "True": y_test.values.ravel(),
            "Predicted": y_pred_test
        })

        all_predictions += [train_df, test_df]

        if hasattr(model, "coef_"):
            for feat, coef in zip(X.columns, model.coef_):
                feature_rows.append({"Model": name, "Feature": feat, "Value": coef})
        elif hasattr(model, "feature_importances_"):
            for feat, imp in zip(X.columns, model.feature_importances_):
                feature_rows.append({"Model": name, "Feature": feat, "Value": imp})

    all_predictions_df = pd.concat(all_predictions, ignore_index=True)
    feature_df = pd.DataFrame(feature_rows)

    return all_predictions_df, feature_df

# -----------------------
def main():
    # 读取数据
    X_RAW_PATH = "data/processed/x_raw.csv"
    Y_RAW_PATH = "data/processed/sentiment analysis.xlsx"
    X_raw = pd.read_csv(X_RAW_PATH)
    y_raw = pd.read_excel(Y_RAW_PATH)

    X_raw['日期'] = pd.to_datetime(X_raw['日期'])
    y_raw['日期'] = pd.to_datetime(y_raw['日期'])
    X_raw.set_index('日期', inplace=True)
    y_raw.set_index('日期', inplace=True)

    X_raw = X_raw.rename(columns={
        '涨停家数': 'Limit_Up_Count',
        '跌停家数': 'Limit_Down_Count',
        '上涨数量': 'Up_Volume',
        '下跌数量': 'Down_Volume',
        'total_vol_diff': 'Total_Vol_Diff',
        '一板数量': 'First_Board_Count',
        '二板数量': 'Second_Board_Count',
        '三板数量': 'Third_Board_Count',
        '四板数量': 'Fourth_Board_Count'
    })

    # 特征工程
    X_new = create_features(X_raw)
    select_features = analyze_multicollinearity(X_new, threshold=0.9, verbose=True)
    X_selected = X_new[select_features]

    # 模型运行
    results_df, feature_df = run_all_models_with_predictions(X_selected, y_raw)

    # 保存文件
    os.makedirs("data/processed", exist_ok=True)
    results_df.to_csv("data/processed/all_predictions.csv", index=False)
    feature_df.to_csv("data/processed/feature_importance.csv", index=False)
    print("✅ Data saved to data/processed/all_predictions.csv & feature_importance.csv")

if __name__ == "__main__":
    main()
