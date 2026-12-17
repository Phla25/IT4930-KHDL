# Tài liệu Kỹ thuật & Giải thích Mã nguồn: Mô hình LightGBM / XGBoost (SP2-T2)

**Môn học:** IT4930 - Nhập môn Khoa học Dữ liệu  
**Task ID:** SP2-T2 (User Stories: US-08, US-03, US-04)  
**Người thực hiện:** Huế  
**Mã nguồn & Notebook liên quan:**
- Module Python: [`src/model_lightgbm.py`](../../src/model_lightgbm.py)
- Notebook thực nghiệm (đã chạy & lưu output): [`notebooks/05_model_lightgbm.ipynb`](../../notebooks/05_model_lightgbm.ipynb)
- Mô hình đã lưu: `models/lgbm_model.pkl`
- Bảng Feature Importance: [`reports/lightgbm_feature_importance.csv`](../lightgbm_feature_importance.csv)
- Biểu đồ trực quan:
  - `reports/figures/lightgbm_actual_vs_pred.png`
  - `reports/figures/lightgbm_feature_importance.png`
  - `reports/figures/lightgbm_shap_summary.png`

---

## 1. Tổng quan Kiến trúc Pipeline

Pipeline dự báo lưu lượng giao thông (`traffic_volume`) theo giờ được tổ chức thành 6 bước rõ ràng trong `src/model_lightgbm.py` và gọi thực thi tuần tự trong `notebooks/05_model_lightgbm.ipynb`:

1. **Nạp dữ liệu sạch (`load_clean_data`)**: Đọc `data/processed/clean_traffic_data.csv` (40,575 dòng, 22 cột, 0 `NaN`), ép kiểu `date_time_iso` sang `datetime` và sắp xếp tăng dần theo thời gian.
2. **Kỹ nghệ đặc trưng (`create_features`)**: Tạo 43 đặc trưng đầu vào từ chuỗi thời gian, lịch và thời tiết.
3. **Chia tập theo thời gian (`time_based_split`)**: Chia theo tỷ lệ 70% Train / 15% Validation / 15% Test, tuyệt đối không xáo trộn (*no shuffle*).
4. **Huấn luyện & Tinh chỉnh siêu tham số (`tune_lightgbm`)**: So sánh Baseline LightGBM, Baseline XGBoost và tối ưu LightGBM bằng **Optuna** (30 trials, early stopping 50 vòng).
5. **Đánh giá & Lưu mô hình (`compute_metrics`, `save_model`)**: Kiểm tra $\text{MAPE} \le 15\%$ trên tập Test và xuất mô hình tốt nhất ra `models/lgbm_model.pkl`.
6. **Giải thích mô hình (`extract_feature_importance`, SHAP)**: Trích xuất bảng độ quan trọng theo Gain/Split và vẽ biểu đồ SHAP Summary.

---

## 2. Giải thích Chi tiết Mã nguồn Từng Phần

### 2.1. Nạp & Sắp xếp Dữ liệu (`load_clean_data`)
```python
df = pd.read_csv(file_path)
df["date_time_iso"] = pd.to_datetime(df["date_time_iso"])
df = df.sort_values("date_time_iso").reset_index(drop=True)
```
- **Mục đích:** Với dữ liệu chuỗi thời gian (*time-series*), các phép tính `shift()` (lag) và `rolling()` chỉ đúng khi các dòng được sắp xếp liên tục theo thứ tự thời gian tăng dần.

### 2.2. Kỹ nghệ Đặc trưng (`create_features`)
Hàm `create_features(df)` sinh tổng cộng **43 đặc trưng** (sau khi loại bỏ 168 dòng đầu bị `NaN` do cửa sổ trễ 168 giờ, còn lại **40,407 dòng**):

1. **Mã hóa chu kỳ thời gian ($\sin / \cos$):**
   ```python
   data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24.0)
   data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24.0)
   data["dow_sin"] = np.sin(2 * np.pi * data["day_of_week_num"] / 7.0)
   data["dow_cos"] = np.cos(2 * np.pi * data["day_of_week_num"] / 7.0)
   data["month_sin"] = np.sin(2 * np.pi * (data["month"] - 1) / 12.0)
   data["month_cos"] = np.cos(2 * np.pi * (data["month"] - 1) / 12.0)
   ```
   - **Tại sao cần:** Nếu chỉ giữ `hour` dạng số nguyên `0..23`, mô hình sẽ hiểu `23` và `0` cách nhau rất xa dù thực tế chúng liền kề nhau (cách 1 giờ). Phép chiếu lên vòng tròn lượng giác $(\sin, \cos)$ bảo toàn tính liên tục chu kỳ của giờ, thứ trong tuần và tháng.

2. **Đặc trưng trễ (*Lag features*):**
   ```python
   for lag in [1, 2, 3, 24, 48, 168]:
       data[f"lag_{lag}"] = data["traffic_volume"].shift(lag)
   ```
   - **Ý nghĩa:**
     - `lag_1, lag_2, lag_3`: Lưu lượng ở 1, 2, 3 giờ liền trước (nắm bắt quán tính giao thông ngắn hạn).
     - `lag_24, lag_48`: Lưu lượng cùng giờ 1 ngày và 2 ngày trước.
     - `lag_168`: Lưu lượng cùng giờ **1 tuần trước** ($24 \times 7 = 168$ giờ), phản ánh chu kỳ làm việc/cuối tuần.

3. **Thống kê trượt (*Rolling stats*) — Chống rò rỉ dữ liệu (*Data Leakage*):**
   ```python
   shifted_traffic = data["traffic_volume"].shift(1)
   for window in [3, 24, 168]:
       data[f"rolling_mean_{window}h"] = shifted_traffic.rolling(window=window).mean()
       data[f"rolling_std_{window}h"] = shifted_traffic.rolling(window=window).std()
   ```
   - **Điểm quan trọng:** Bắt buộc phải gọi `.shift(1)` **trước** `.rolling(...)`. Nếu tính `rolling` trực tiếp trên `traffic_volume`, giá trị trung bình trượt sẽ chứa luôn nhãn thực tế của giờ hiện tại $t$, gây rò rỉ dữ liệu (*data leakage*) khiến kết quả đánh giá ảo.
   - Bên cạnh đó, `diff_1h = lag_1 - lag_2` và `diff_24h = lag_1 - lag_24` giúp mô hình nhận biết lưu lượng đang có xu hướng tăng hay giảm ngay trước giờ dự báo.

4. **Đặc trưng ngữ cảnh lịch & thời tiết:**
   - `is_weekend`: 1 nếu thứ Bảy hoặc Chủ nhật (`day_of_week_num >= 5`).
   - `is_rush_hour`: 1 nếu thuộc khung giờ cao điểm sáng (`7–9h`) hoặc chiều (`16–18h`).
   - `weather_has_*`: Trong dữ liệu đã tích hợp từ Sprint 1, cột `weather_main` có thể chứa nhiều hiện tượng gộp bằng dấu `/` (ví dụ `Rain/Mist/Drizzle`). Thay vì one-hot hơn 200 tổ hợp rời rạc, mã nguồn tách thành 9 cờ nhị phân (`clouds`, `clear`, `rain`, `snow`, `mist`, `thunderstorm`, `fog`, `haze`, `drizzle`).

### 2.3. Chia tập theo Thời gian (`time_based_split`)
```python
train_end = int(n * 0.70)
val_end = int(n * 0.85)
```
- **Train:** 28,284 dòng (`2012-10-09 19:00:00` $\rightarrow$ `2017-05-12 06:00:00`)
- **Validation:** 6,061 dòng (`2017-05-12 07:00:00` $\rightarrow$ `2018-01-20 15:00:00`)
- **Test:** 6,062 dòng (`2018-01-20 16:00:00` $\rightarrow$ `2018-09-30 23:00:00`)
- Việc chia nối tiếp theo thời gian mô phỏng đúng bài toán thực tế: dùng dữ liệu quá khứ để dự báo tương lai.

### 2.4. Tinh chỉnh Siêu tham số bằng Optuna (`tune_lightgbm`)
- Sử dụng thuật toán **TPE (Tree-structured Parzen Estimator)** của Optuna chạy 30 trials, tối ưu RMSE trên tập Validation với `early_stopping(stopping_rounds=50)` để tự động dừng khi cây không còn cải thiện.
- Không gian tìm kiếm gồm: `learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`.
- *Lưu ý kỹ thuật trên macOS:* Cấu hình `n_jobs=1` trong LightGBM/XGBoost giúp tránh xung đột luồng OpenMP (`libomp`) khi chạy trong Jupyter kernel mà vẫn giữ tốc độ huấn luyện dưới 1 giây/lần fit.

---

## 3. Kết quả Thực nghiệm & Nghiệm thu (DoD)

### 3.1. Bảng So sánh Hiệu năng trên tập Test (6,062 mẫu)

| Mô hình | MAE | RMSE | $R^2$ | MAPE (%) | sMAPE (%) |
|---|---:|---:|---:|---:|---:|
| Baseline LightGBM | 157.38 | 238.11 | 0.9854 | 6.88% | 6.64% |
| Baseline XGBoost | 156.72 | 235.12 | 0.9858 | 6.96% | 6.70% |
| **Tuned LightGBM (Optuna)** | **151.34** | **228.56** | **0.9866** | **6.76%** | **6.49%** |

- **Đánh giá Tiêu chí Nghiệm thu:** Mô hình **Tuned LightGBM** đạt **$\text{MAPE} = 6.76\%$** trên tập Test, vượt xa ngưỡng yêu cầu $\text{MAPE} \le 15\%$, đồng thời giảm được cả MAE và RMSE so với hai mô hình baseline.

### 3.2. Phân tích Độ quan trọng Đặc trưng (Feature Importance & SHAP)

Top các đặc trưng đóng góp lớn nhất theo **Gain** (`reports/lightgbm_feature_importance.csv`):

| Hạng | Đặc trưng | Tỷ trọng Gain (%) | Số lần Split | Ý nghĩa |
|---:|---|---:|---:|---|
| 1 | `hour_cos` | 38.01% | 1,897 | Biến đổi chu kỳ ngày/đêm (khung giờ cao điểm vs ban đêm) |
| 2 | `lag_1` | 28.89% | 4,851 | Quán tính lưu lượng từ 1 giờ trước |
| 3 | `hour` | 16.40% | 3,865 | Mốc giờ cụ thể trong ngày |
| 4 | `rolling_mean_3h` | 5.29% | 2,859 | Mức nền lưu lượng trung bình 3 giờ gần nhất |
| 5 | `diff_1h` | 3.86% | 4,293 | Độ dốc tăng/giảm lưu lượng ngay trước giờ dự báo |
| 6 | `day_of_week_num` | 1.33% | 1,868 | Sự khác biệt giữa các ngày trong tuần |
| 7 | `hour_sin` | 1.21% | 2,057 | Thành phần $\sin$ hoàn thiện chu kỳ 24 giờ |

**Nhận xét từ Feature Importance & SHAP Summary Plot:**
- **Nhóm thời gian trong ngày (`hour_cos`, `hour`, `hour_sin`) và quán tính ngắn hạn (`lag_1`, `rolling_mean_3h`, `diff_1h`)** chiếm hơn **93%** tổng mức độ đóng góp theo Gain. Điều này phù hợp với đặc thù giao thông đường cao tốc I-94 có tính chu kỳ ngày rất mạnh.
- **Nhóm lịch tuần & ngày lễ (`day_of_week_num`, `dow_sin`, `is_weekend`, `is_holiday`)** giúp phân biệt rõ mô hình lưu lượng ngày đi làm (2 đỉnh sáng/chiều) so với cuối tuần và ngày lễ (1 đỉnh thoai thoải buổi trưa).
- **Nhóm thời tiết (`temp`, `wind_speed_ms`, các cờ `weather_has_*`)** đóng vai trò tinh chỉnh cục bộ khi có thời tiết bất lợi.
