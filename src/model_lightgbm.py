"""
================================================================================
LIGHTGBM & XGBOOST TRAFFIC FORECASTING MODULE (src/model_lightgbm.py)
Project: IT4930 - Data Science (Khoa học dữ liệu) - Sprint 2 (SP2-T2)
Author: Huế
Description:
    Pipeline kỹ nghệ đặc trưng (Feature Engineering), chia tập theo chuỗi thời gian,
    huấn luyện, tinh chỉnh siêu tham số (LightGBM / XGBoost), đánh giá (MAPE <= 15%)
    và trích xuất độ quan trọng đặc trưng (Feature Importance & SHAP).
================================================================================
"""

import os
import logging
from typing import Tuple, Dict, List, Any

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import optuna
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Tắt log dài dòng của Optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("LightGBMPipeline")

DEFAULT_DATA_PATH = "data/processed/clean_traffic_data.csv"
DEFAULT_MODEL_PATH = "models/lgbm_model.pkl"
DEFAULT_FI_PATH = "reports/lightgbm_feature_importance.csv"

WEATHER_KEYWORDS = [
    "clouds", "clear", "rain", "snow", "mist",
    "thunderstorm", "fog", "haze", "drizzle"
]


def load_clean_data(file_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Nạp dữ liệu sạch và sắp xếp tăng dần theo mốc thời gian chuẩn ISO-8601."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu sạch: {file_path}")

    df = pd.read_csv(file_path)
    df["date_time_iso"] = pd.to_datetime(df["date_time_iso"])
    df = df.sort_values("date_time_iso").reset_index(drop=True)
    logger.info(f"Đã nạp {len(df):,} dòng từ {file_path} ({df['date_time_iso'].min()} -> {df['date_time_iso'].max()})")
    return df


def create_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Tạo bộ đặc trưng cho bài toán dự báo lưu lượng giao thông theo giờ:
    1. Mã hóa chu kỳ thời gian (sin/cos) cho giờ, thứ trong tuần, tháng.
    2. Đặc trưng trễ (Lag features): 1h, 2h, 3h, 24h, 48h, 168h (1 tuần).
    3. Thống kê trượt (Rolling stats) trên chuỗi đã shift(1) để chống data leakage.
    4. Đặc trưng ngữ cảnh thời tiết & lịch (giờ cao điểm, cuối tuần, cờ thời tiết).
    """
    data = df.copy()

    # 1. Mã hóa chu kỳ thời gian (Cyclical Encoding: sin/cos)
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24.0)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24.0)
    data["dow_sin"] = np.sin(2 * np.pi * data["day_of_week_num"] / 7.0)
    data["dow_cos"] = np.cos(2 * np.pi * data["day_of_week_num"] / 7.0)
    data["month_sin"] = np.sin(2 * np.pi * (data["month"] - 1) / 12.0)
    data["month_cos"] = np.cos(2 * np.pi * (data["month"] - 1) / 12.0)

    # 2. Đặc trưng trễ (Lag features) của biến mục tiêu traffic_volume
    for lag in [1, 2, 3, 24, 48, 168]:
        data[f"lag_{lag}"] = data["traffic_volume"].shift(lag)

    # 3. Thống kê trượt (Rolling stats) - dùng shift(1) để tuyệt đối không rò rỉ tương lai
    shifted_traffic = data["traffic_volume"].shift(1)
    for window in [3, 24, 168]:
        data[f"rolling_mean_{window}h"] = shifted_traffic.rolling(window=window).mean()
        data[f"rolling_std_{window}h"] = shifted_traffic.rolling(window=window).std()

    # Đặc trưng xu hướng ngắn hạn từ quá khứ
    data["diff_1h"] = data["lag_1"] - data["lag_2"]
    data["diff_24h"] = data["lag_1"] - data["lag_24"]

    # 4. Đặc trưng ngữ cảnh lịch & thời tiết
    data["is_weekend"] = (data["day_of_week_num"] >= 5).astype(int)
    data["is_rush_hour"] = data["hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)

    # Tách nhãn thời tiết đa trị (VD: 'Rain/Mist/Drizzle') thành các cờ nhị phân
    weather_lower = data["weather_main"].fillna("").str.lower()
    for kw in WEATHER_KEYWORDS:
        data[f"weather_has_{kw}"] = weather_lower.str.contains(kw, regex=False).astype(int)

    # Loại bỏ các dòng đầu bị thiếu giá trị do phép dịch lag/rolling
    before_drop = len(data)
    data = data.dropna().reset_index(drop=True)
    logger.info(f"Đã tạo đặc trưng; loại bỏ {before_drop - len(data)} dòng đầu do NaN từ lag/rolling -> còn {len(data):,} dòng.")

    # Chọn danh sách cột đặc trưng đầu vào (loại bỏ cột chuỗi/thời gian thô và target)
    exclude_cols = {
        "date_time_iso", "date_time_utc", "date_time_local", "date",
        "day_of_week", "day_type", "holiday_name",
        "weather_main", "weather_description", "traffic_volume"
    }
    feature_cols = [c for c in data.columns if c not in exclude_cols]
    return data, feature_cols


def time_based_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "traffic_volume",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15
) -> Dict[str, Any]:
    """Chia tập Train / Validation / Test theo đúng thứ tự thời gian (không xáo trộn)."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return {
        "X_train": train_df[feature_cols],
        "y_train": train_df[target_col],
        "X_val": val_df[feature_cols],
        "y_val": val_df[target_col],
        "X_test": test_df[feature_cols],
        "y_test": test_df[target_col],
        "train_dates": train_df["date_time_iso"],
        "val_dates": val_df["date_time_iso"],
        "test_dates": test_df["date_time_iso"],
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Tính các chỉ số hồi quy: MAE, RMSE, R2, MAPE (%) và sMAPE (%)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true_arr, y_pred_arr)
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = r2_score(y_true_arr, y_pred_arr)

    # Tránh chia cho 0 khi tính MAPE
    non_zero_mask = y_true_arr > 0
    mape = float(
        np.mean(np.abs((y_true_arr[non_zero_mask] - y_pred_arr[non_zero_mask]) / y_true_arr[non_zero_mask])) * 100.0
    )
    smape = float(
        np.mean(2.0 * np.abs(y_pred_arr - y_true_arr) / (np.abs(y_true_arr) + np.abs(y_pred_arr) + 1e-8)) * 100.0
    )
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE (%)": mape, "sMAPE (%)": smape}


def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 30,
    random_state: int = 42
) -> Tuple[lgb.LGBMRegressor, Dict[str, Any]]:
    """Tinh chỉnh siêu tham số LightGBM bằng Optuna trên tập Validation."""
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "regression",
            "metric": "rmse",
            "n_estimators": 1500,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 120),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": random_state,
            "n_jobs": 1,
            "verbose": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        preds = model.predict(X_val)
        return float(np.sqrt(mean_squared_error(y_val, preds)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        "objective": "regression",
        "metric": "rmse",
        "n_estimators": 1500,
        "subsample_freq": 1,
        "random_state": random_state,
        "n_jobs": 1,
        "verbose": -1,
        **study.best_params
    }
    best_model = lgb.LGBMRegressor(**best_params)
    best_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    logger.info(f"Optuna hoàn tất ({n_trials} trials). Best Val RMSE: {study.best_value:.2f}")
    return best_model, best_params


def extract_feature_importance(model: lgb.LGBMRegressor, feature_names: List[str]) -> pd.DataFrame:
    """Trích xuất bảng độ quan trọng đặc trưng theo Gain và Split."""
    booster = model.booster_
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")

    fi_df = pd.DataFrame({
        "feature": feature_names,
        "importance_gain": gain,
        "importance_split": split,
    })
    fi_df["gain_pct"] = fi_df["importance_gain"] / fi_df["importance_gain"].sum() * 100.0
    fi_df = fi_df.sort_values("importance_gain", ascending=False).reset_index(drop=True)
    return fi_df


def save_model(model: Any, output_path: str = DEFAULT_MODEL_PATH) -> None:
    """Lưu mô hình đã huấn luyện ra file .pkl."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    logger.info(f"Đã lưu mô hình tại: {output_path}")
