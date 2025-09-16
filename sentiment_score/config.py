# config.py

# ========== 基本库导入（可选） ==========
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========== 模型库 ==========
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor



# ========== 路径配置 ==========
# X_RAW_PATH = "../data/processed/x_raw.csv"
# Y_RAW_PATH = "../data/processed/sentiment analysis.xlsx"



