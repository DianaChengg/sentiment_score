# scripts/sentiment_model.py
class SentimentRegressor:
    def __init__(self, models=None):
        if models is None:
            self.models = {
                "LinearRegression": LinearRegression(),
                "Ridge": Ridge(alpha=1.0),
                "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
                "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
            }
        else:
            self.models = models
        self.scaler = StandardScaler()
        self.results = []

    def create_features(self, df):
        
        df = df.copy()
        df['Up_Down_Ratio'] = df['Up_Volume'] / (df['Up_Volume'] + df['Down_Volume'])
    #     df['LimitUp_Down_Ratio'] = df['Limit_Up_Count'] / (df['Limit_Up_Count'] + df['Limit_Down_Count'] + 1e-6)
    #     df['Up_Down_Ratio'] =  (df['Up_Volume'] + df['Down_Volume'])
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

    def evaluate_model(self, y_true, y_pred, name="Model"):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

        print(f"\n📊 {name}")
        print(f"MAE: {mae:.3f}, MSE: {mse:.3f}, RMSE: {rmse:.3f}, R²: {r2:.3f}, MAPE: {mape:.2f}%")
        return {'Model': name, 'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2, 'MAPE': mape}

    def visualize_predictions(self, y_true, y_pred, model_name="Model"):
        plt.figure(figsize=(6, 6))
        plt.scatter(y_true, y_pred, alpha=0.7)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
        plt.xlabel("True Values")
        plt.ylabel("Predicted (Clipped)")
        plt.title(f"{model_name}: True vs Predicted (Clipped)")
        plt.grid(True)
        plt.show()

        residuals = y_true - y_pred
        plt.figure(figsize=(8, 5))
        plt.scatter(y_pred, residuals, alpha=0.7)
        plt.axhline(0, color='red', linestyle='--')
        plt.xlabel("Predicted Values")
        plt.ylabel("Residuals")
        plt.title(f"{model_name}: Residual Plot")
        plt.grid(True)
        plt.show()
    

    def save_model(self, model_name, path="models/"):
        if model_name in self.models:
            joblib.dump(self.models[model_name], f"{path}{model_name}.pkl")
            print(f"✅ Model '{model_name}' saved to {path}{model_name}.pkl")
        else:
            print(f"❌ Model '{model_name}' not found.")


    def train(self, X_raw, y_raw, test_size=0.3, random_state=42):
        X_feat = self.create_features(X_raw)    
        # X_feat = X_raw.copy()  # 如果你已经外部完成了 feature engineering

        X_train, X_test, y_train, y_test = train_test_split(X_feat, y_raw, test_size=test_size, random_state=random_state)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.X_test = X_test
        self.y_test = y_test
        self.feature_names = X_train.columns

        self.results = []
        for name, model in self.models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = np.clip(model.predict(X_test_scaled), 0, 100)

            # 模型评估
            result = self.evaluate_model(y_test, y_pred, name)
            self.results.append(result)

            # ✅ 打印回归系数（仅线性模型）
            if name in ["LinearRegression", "Ridge"]:
                print(f"\n🔎 Coefficients for {name}:")
                for feat, coef in zip(X_train.columns, model.coef_):
                    print(f"  {feat}: {coef:.4f}")

            # 可视化预测与残差
            self.visualize_predictions(y_test, y_pred, model_name=name)

            # ✅ 可视化 feature importance（树模型）
            if name in ['RandomForest', 'XGBoost'] and hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                feat_df = pd.DataFrame({
                    'Feature': X_train.columns,
                    'Importance': importances
                }).sort_values(by='Importance', ascending=False)

                plt.figure(figsize=(10, 5))
                plt.barh(feat_df['Feature'], feat_df['Importance'])
                plt.title(f'{name} Feature Importances')
                plt.gca().invert_yaxis()
                plt.tight_layout()
                plt.show()
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.scaler, "models/scaler.pkl")
        print("✅ Scaler saved to models/scaler.pkl")
        return pd.DataFrame(self.results)

