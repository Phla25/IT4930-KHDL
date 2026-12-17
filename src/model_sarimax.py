"""
================================================================================
SARIMAX TIME-SERIES FORECASTING MODULE (src/model_sarimax.py)
Project: IT4930 - Nhập môn Khoa học Dữ liệu (IT4930-KHDL)
Author: Quỳnh Anh - Task ID: SP2-T1 (US-08, US-03, US-04)
Description:
    Mô hình thống kê chuỗi thời gian SARIMAX dự báo lưu lượng giao thông I-94:
    1. Chuẩn bị chuỗi thời gian đều theo giờ (freq='h'), giữ mask quan sát thực.
    2. Bóc tách đa mùa vụ ngày/tuần (MSTL: 24h & 168h) và kiểm định dừng (ADF/KPSS).
    3. Xây dựng biến ngoại sinh (không rò rỉ dữ liệu):
       - Thời tiết: temp_c, rain_1h, snow_1h, clouds_all, wind_speed_ms, fog_mm.
       - Ngày lễ: is_holiday + tương tác giờ ngày lễ (hol_sin_h_1, hol_cos_h_1).
       - Mùa vụ tuần & cuối tuần: is_weekend, wknd_sin/cos_h_1..3, sin/cos_w_1.
    4. Tinh chỉnh tham số (p,d,q)(P,D,Q)_24 trên Train -> Validation.
    5. Đánh giá độc lập trên tập Test (1-step, 24h-ahead rolling, full-horizon)
       với MAE, RMSE, MAPE, R2 và lưu mô hình models/sarimax_model.pkl.
================================================================================
"""

from __future__ import annotations

import gc
import json
import os
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults
from statsmodels.tsa.stattools import adfuller, kpss

WEATHER_CONT_COLS: List[str] = [
    "temp_c",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "wind_speed_ms",
    "fog_mm",
]


def load_and_prepare_series(
    csv_path: str = "data/processed/clean_traffic_data.csv",
    start_date: str = "2016-01-01",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Nạp dữ liệu sạch SP1-T3, xác định mốc chia Train/Val/Test chuẩn 70/15/15
    và chuẩn hóa chỉ mục thời gian đều theo giờ (freq='h').

    Lưu ý: Chỉ đánh giá mô hình trên các bước thời gian có quan sát thực
    (`is_observed == True`), không tính điểm trên giờ nội suy khe hở.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy dữ liệu sạch tại: {csv_path}")

    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["date_time_iso"])
    df = df.set_index("dt").sort_index()

    n_total = len(df)
    val_start = df.index[int(n_total * 0.70)]
    test_start = df.index[int(n_total * 0.85)]

    # Cắt từ 2016-01-01 để tránh khoảng đứt gãy 307 ngày năm 2014-2015,
    # nhưng vẫn giữ nguyên 100% tập Validation và tập Test 15% cuối cùng.
    sub = df.loc[start_date:].copy()
    full_idx = pd.date_range(sub.index.min(), sub.index.max(), freq="h")
    sub_reg = sub.reindex(full_idx)
    sub_reg.index.name = "date_time_iso"

    sub_reg["is_observed"] = sub_reg["traffic_volume"].notna()
    sub_reg["y"] = (
        sub_reg["traffic_volume"].interpolate(method="time").ffill().bfill()
    )
    sub_reg["hour"] = sub_reg.index.hour
    sub_reg["dow"] = sub_reg.index.dayofweek
    sub_reg["is_weekend"] = (sub_reg["dow"] >= 5).astype(float)
    sub_reg["is_holiday"] = sub_reg["is_holiday"].ffill().fillna(0.0).astype(float)
    sub_reg["holiday_name"] = sub_reg["holiday_name"].ffill().fillna("Not Holiday")
    sub_reg["day_type"] = np.where(
        sub_reg["is_holiday"] == 1.0,
        "Holiday",
        np.where(sub_reg["is_weekend"] == 1.0, "Weekend", "Weekday"),
    )

    # Biến thời tiết liên tục
    sub_reg["temp_c"] = (
        (sub_reg["temp"] - 273.15).interpolate(method="time").ffill().bfill()
    )
    sub_reg["rain_1h"] = sub_reg["rain_1h"].fillna(0.0)
    sub_reg["snow_1h"] = sub_reg["snow_1h"].fillna(0.0)
    sub_reg["clouds_all"] = (
        sub_reg["clouds_all"].interpolate(method="time").ffill().bfill()
    )
    sub_reg["wind_speed_ms"] = (
        sub_reg["wind_speed_ms"].interpolate(method="time").ffill().bfill()
    )
    sub_reg["fog_mm"] = sub_reg["fog_mm"].fillna(0.0)

    split_info = {
        "total_clean_rows": int(n_total),
        "series_start": str(sub_reg.index.min()),
        "val_start": str(val_start),
        "test_start": str(test_start),
        "series_end": str(sub_reg.index.max()),
        "train_hours": int((sub_reg.index < val_start).sum()),
        "val_hours": int(
            ((sub_reg.index >= val_start) & (sub_reg.index < test_start)).sum()
        ),
        "test_hours": int((sub_reg.index >= test_start).sum()),
        "test_observed_rows": int(
            sub_reg.loc[sub_reg.index >= test_start, "is_observed"].sum()
        ),
    }
    return sub_reg, split_info


def build_exogenous_features(
    df_reg: pd.DataFrame,
    scaler_fit_end: pd.Timestamp,
    include_calendar: bool = True,
    include_weather: bool = True,
    include_holiday: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """
    Xây dựng ma trận biến ngoại sinh X_t:
    - Calendar & Weekly Seasonality (s=168h + tương tác cuối tuần).
    - Weather (chuẩn hóa Z-score chỉ dùng thống kê <= scaler_fit_end).
    - Holiday (cờ ngày lễ + tương tác điều hòa giờ ngày lễ).
    """
    exog = pd.DataFrame(index=df_reg.index)
    scaler_stats: Dict[str, Dict[str, float]] = {}

    if include_calendar:
        exog["is_weekend"] = df_reg["is_weekend"]
        for k in (1, 2, 3):
            ang = 2.0 * np.pi * k * df_reg["hour"] / 24.0
            exog[f"wknd_sin_h_{k}"] = df_reg["is_weekend"] * np.sin(ang)
            exog[f"wknd_cos_h_{k}"] = df_reg["is_weekend"] * np.cos(ang)

        hour_of_week = df_reg["dow"] * 24 + df_reg["hour"]
        exog["sin_w_1"] = np.sin(2.0 * np.pi * hour_of_week / 168.0)
        exog["cos_w_1"] = np.cos(2.0 * np.pi * hour_of_week / 168.0)

    if include_holiday:
        exog["is_holiday"] = df_reg["is_holiday"]
        ang1 = 2.0 * np.pi * df_reg["hour"] / 24.0
        exog["hol_sin_h_1"] = df_reg["is_holiday"] * np.sin(ang1)
        exog["hol_cos_h_1"] = df_reg["is_holiday"] * np.cos(ang1)

    if include_weather:
        fit_mask = df_reg.index < scaler_fit_end
        for col in WEATHER_CONT_COLS:
            mu = float(df_reg.loc[fit_mask, col].mean())
            sd = float(df_reg.loc[fit_mask, col].std())
            if sd < 1e-8:
                sd = 1.0
            exog[col] = (df_reg[col] - mu) / sd
            scaler_stats[col] = {"mean": mu, "std": sd}

    return exog, scaler_stats


def run_mstl_decomposition(
    series: pd.Series, periods: Tuple[int, int] = (24, 168)
) -> Tuple[Any, Dict[str, float]]:
    """Bóc tách đa mùa vụ (ngày 24h & tuần 168h) bằng MSTL."""
    res = MSTL(series, periods=periods).fit()
    total_var = float(np.var(series))
    s24_col = f"seasonal_{periods[0]}"
    s168_col = f"seasonal_{periods[1]}"
    var_shares = {
        "trend_var_pct": float(np.var(res.trend) / total_var * 100.0),
        "daily_24h_var_pct": float(np.var(res.seasonal[s24_col]) / total_var * 100.0),
        "weekly_168h_var_pct": float(
            np.var(res.seasonal[s168_col]) / total_var * 100.0
        ),
        "residual_var_pct": float(np.var(res.resid) / total_var * 100.0),
    }
    return res, var_shares


def run_stationarity_tests(series: pd.Series) -> pd.DataFrame:
    """Kiểm định tính dừng bằng ADF và KPSS trên chuỗi gốc và chuỗi sai phân mùa 24h."""
    rows = []
    variants = [
        ("Chuỗi gốc (y_t)", series),
        ("Sai phân mùa 24h (Δ_24 y_t)", series.diff(24).dropna()),
        ("Sai phân bậc 1 + mùa 24h (Δ Δ_24 y_t)", series.diff(24).diff(1).dropna()),
    ]
    for label, s in variants:
        adf_stat, adf_p, _, _, _, _ = adfuller(s.values, maxlag=48, autolag="AIC")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_stat, kpss_p, _, _ = kpss(s.values, regression="c", nlags="auto")
        rows.append(
            {
                "Biến đổi chuỗi": label,
                "ADF Statistic": round(float(adf_stat), 4),
                "ADF p-value": float(adf_p),
                "KPSS Statistic": round(float(kpss_stat), 4),
                "KPSS p-value": float(kpss_p),
                "Kết luận dừng": "Dừng (Stationary)"
                if (adf_p < 0.05 and kpss_p >= 0.05)
                else ("Trend/Difference Stationary" if adf_p < 0.05 else "Không dừng"),
            }
        )
    return pd.DataFrame(rows)


def compute_metrics(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> Dict[str, float]:
    """Tính MAE, RMSE, MAPE (%) và R2 trên các giá trị thực tế."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    nonzero = yt > 0
    mape = float(np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])) * 100.0)
    r2 = float(r2_score(yt, yp))
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def fit_sarimax_candidate(
    y_train: pd.Series,
    exog_train: Optional[pd.DataFrame],
    order: Tuple[int, int, int],
    seasonal_order: Tuple[int, int, int, int],
    maxiter: int = 50,
) -> Tuple[SARIMAXResults, float, bool]:
    """
    Huấn luyện nhanh ứng viên SARIMAX cho lưới tinh chỉnh / ablation:
    - Tối ưu MLE trên phiên bản `simple_differencing=True, concentrate_scale=True`.
    - Chuyển tham số sang mô hình đầy đủ (`simple_differencing=False`) bằng `.filter(..., cov_type='none')`
      để đánh giá AIC/BIC và dự báo trực tiếp trên thang đo gốc chỉ trong <1s.
    """
    t0 = time.time()
    use_sd = seasonal_order[1] > 0 or order[1] > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_opt = SARIMAX(
            y_train,
            exog=exog_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
            concentrate_scale=True,
            simple_differencing=use_sd,
        )
        res_opt = mod_opt.fit(disp=False, maxiter=maxiter, low_memory=True)
        converged = bool(res_opt.mle_retvals.get("converged", False))

        if use_sd:
            mod_full = SARIMAX(
                y_train,
                exog=exog_train,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
                concentrate_scale=True,
                simple_differencing=False,
            )
            res_full = mod_full.filter(
                res_opt.params, cov_type="none", low_memory=True
            )
            del mod_opt, res_opt
            gc.collect()
        else:
            res_full = res_opt

    elapsed = time.time() - t0
    return res_full, elapsed, converged


def fit_final_sarimax(
    y_train: pd.Series,
    exog_train: Optional[pd.DataFrame],
    order: Tuple[int, int, int],
    seasonal_order: Tuple[int, int, int, int],
    maxiter_sd: int = 60,
    maxiter_polish: int = 20,
) -> Tuple[SARIMAXResults, float]:
    """
    Huấn luyện mô hình SARIMAX tối ưu cuối cùng:
    1. Khởi tạo nhanh bằng `simple_differencing=True`.
    2. Tinh chỉnh trên mô hình đầy đủ `simple_differencing=False` với `low_memory=True`
       để có đầy đủ sai số chuẩn, p-value và kích thước file .pkl gọn (~11-18 MB).
    """
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_sd = SARIMAX(
            y_train,
            exog=exog_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
            concentrate_scale=True,
            simple_differencing=True,
        )
        res_sd = mod_sd.fit(disp=False, maxiter=maxiter_sd, low_memory=True)

        mod_full = SARIMAX(
            y_train,
            exog=exog_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
            concentrate_scale=True,
            simple_differencing=False,
        )
        res_final = mod_full.fit(
            start_params=res_sd.params,
            disp=False,
            maxiter=maxiter_polish,
            low_memory=True,
        )
    elapsed = time.time() - t0
    return res_final, elapsed


def evaluate_forecasts(
    res: SARIMAXResults,
    y_eval: pd.Series,
    exog_eval: Optional[pd.DataFrame],
    obs_mask: pd.Series,
    include_24h_rolling: bool = True,
) -> Tuple[Dict[str, Dict[str, float]], pd.DataFrame]:
    """
    Đánh giá mô hình SARIMAX trên tập Validation hoặc Test độc lập (chỉ chấm điểm trên `obs_mask`):
    1. `one_step`: Dự báo cuốn chiếu 1 giờ tới (Kalman filter cập nhật trạng thái liên tục).
    2. `rolling_24h`: Dự báo cuốn chiếu 24 giờ tới (cập nhật trạng thái mỗi ngày).
    3. `full_horizon`: Dự báo động toàn dải từ đầu tới cuối tập đánh giá chỉ dùng ngoại sinh.
    """
    y_true = y_eval[obs_mask]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 1. One-step ahead rolling (Kalman filter state update, fixed parameters)
        res_1step = res.apply(y_eval, exog=exog_eval)
        pred_1step = pd.Series(
            np.clip(res_1step.fittedvalues.values, 0.0, None), index=y_eval.index
        )

        # 2. Full-horizon dynamic forecast
        fc_dyn = res.get_forecast(steps=len(y_eval), exog=exog_eval)
        pred_dyn = pd.Series(
            np.clip(fc_dyn.predicted_mean.values, 0.0, None), index=y_eval.index
        )
        ci_dyn = fc_dyn.conf_int(alpha=0.05)
        ci_low = pd.Series(np.clip(ci_dyn.iloc[:, 0].values, 0.0, None), index=y_eval.index)
        ci_high = pd.Series(np.clip(ci_dyn.iloc[:, 1].values, 0.0, None), index=y_eval.index)

        metrics: Dict[str, Dict[str, float]] = {
            "one_step": compute_metrics(y_true, pred_1step[obs_mask]),
            "full_horizon": compute_metrics(y_true, pred_dyn[obs_mask]),
        }

        pred_df = pd.DataFrame(
            {
                "y_true": y_eval,
                "is_observed": obs_mask,
                "pred_1step": pred_1step,
                "pred_full_horizon": pred_dyn,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
            },
            index=y_eval.index,
        )

        # 3. Rolling 24h-ahead forecast
        if include_24h_rolling:
            res_appended = res.append(y_eval, exog=exog_eval, refit=False)
            start_pos = len(res.model.endog)
            total_eval = len(y_eval)
            roll24_vals = np.zeros(total_eval, dtype=float)
            for offset in range(0, total_eval, 24):
                end_offset = min(offset + 24, total_eval) - 1
                pr = res_appended.get_prediction(
                    start=start_pos + offset,
                    end=start_pos + end_offset,
                    dynamic=0,
                )
                roll24_vals[offset : end_offset + 1] = np.clip(
                    pr.predicted_mean.values, 0.0, None
                )
            pred_24h = pd.Series(roll24_vals, index=y_eval.index)
            pred_df["pred_rolling_24h"] = pred_24h
            metrics["rolling_24h"] = compute_metrics(y_true, pred_24h[obs_mask])

    return metrics, pred_df


def save_sarimax_artifacts(
    res: SARIMAXResults,
    model_path: str = "models/sarimax_model.pkl",
    metadata: Optional[Dict[str, Any]] = None,
    metadata_path: str = "models/sarimax_metadata.json",
) -> float:
    """Lưu file mô hình SARIMAX (.pkl) và metadata đi kèm, trả về dung lượng MB."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    res.save(model_path)
    size_mb = os.path.getsize(model_path) / (1024.0 * 1024.0)

    if metadata is not None:
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    return size_mb
