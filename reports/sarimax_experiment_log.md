# 📓 NHẬT KÝ THỰC NGHIỆM MÔ HÌNH SARIMAX (SP2-T1)

**Học phần:** IT4930 - Nhập môn Khoa học Dữ liệu (IT4930-KHDL)  
**Đơn vị:** Viện Công nghệ Thông tin và Truyền thông - Đại học Bách khoa Hà Nội (HUST)  
**Đề tài:** Dự báo lưu lượng giao thông liên bang I-94 (*Metro Interstate Traffic Volume Forecasting*)  
**Thành viên thực hiện:** Quỳnh Anh — **Mã công việc (Task ID):** `SP2-T1` (**User Stories:** `US-08`, `US-03`, `US-04`)  
**Dữ liệu đầu vào:** [`data/processed/clean_traffic_data.csv`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/data/processed/clean_traffic_data.csv)  
**Mã nguồn & Notebook thực thi:** [`src/model_sarimax.py`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/src/model_sarimax.py) | [`notebooks/04_model_sarimax.ipynb`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/notebooks/04_model_sarimax.ipynb)  
**Sản phẩm mô hình & Chỉ số:** [`models/sarimax_model.pkl`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/models/sarimax_model.pkl) (`17.41 MB`) | [`models/sarimax_metadata.json`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/models/sarimax_metadata.json) | [`reports/sarimax_metrics.json`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/reports/sarimax_metrics.json)  

---

## 1. Tóm tắt Mục tiêu & Chiến lược Thiết kế Thực nghiệm

Nhiệm vụ **SP2-T1** xây dựng mô hình thống kê chuỗi thời gian **SARIMAX** (*Seasonal AutoRegressive Integrated Moving Average with eXogenous variables*) nhằm:
1. **Bóc tách tính mùa vụ ngày & tuần (`US-08`, `US-04`):** Phân rã đa mùa vụ (MSTL) theo chu kỳ $24\text{h}$ và $168\text{h}$, kết hợp thành phần mùa vụ SARIMA ($s = 24$) và các điều hòa Fourier tuần + tương tác cuối tuần.
2. **Tích hợp biến ngoại sinh thời tiết & ngày lễ (`US-03`):** Đưa $6$ biến khí tượng (`temp_c`, `rain_1h`, `snow_1h`, `clouds_all`, `wind_speed_ms`, `fog_mm`) và $3$ đặc trưng ngày lễ (`is_holiday`, `hol_sin_h_1`, `hol_cos_h_1`) vào mô hình với quy trình chuẩn hóa Z-score **chỉ học trên tập huấn luyện** (không rò rỉ dữ liệu).
3. **Tinh chỉnh tham số $(p,d,q)(P,D,Q)_s$ & Đánh giá độc lập:** Khảo sát $8$ bộ tham số ứng viên trên tập Validation, huấn luyện lại mô hình thắng cuộc trên tập **Train + Validation** và đánh giá hoàn toàn ngoài mẫu trên tập **Test độc lập** (`6,087` quan sát thực).

---

## 2. Thiết lập Dữ liệu & Phân chia Chuỗi thời gian (Time-based Split)

| Tập dữ liệu | Khoảng thời gian | Tổng số giờ lưới (`freq='h'`) | Số giờ quan sát thực (`is_observed`) | Vai trò |
| :--- | :--- | :---: | :---: | :--- |
| **Train** | `2016-01-01 00:00:00` → `2017-05-10 04:00:00` | `11,885` | `10,911` | Phân rã mùa vụ, kiểm định dừng, tinh chỉnh tham số |
| **Validation** | `2017-05-10 05:00:00` → `2018-01-19 14:00:00` | `6,106` | `6,086` | So sánh cấu hình & chọn $(p,d,q)(P,D,Q)_{24}$ tối ưu |
| **Test (Độc lập)** | `2018-01-19 15:00:00` → `2018-09-30 23:00:00` | `6,105` | `6,087` | Đánh giá cuối cùng **MAE, RMSE, MAPE, $R^2$** |

> [!NOTE]
> - Chuỗi dữ liệu được cắt từ `2016-01-01` để loại bỏ khoảng trống $307$ ngày mất tín hiệu (`08/2014 – 06/2015`) của bộ dữ liệu UCI gốc, nhưng vẫn **giữ nguyên tuyệt đối mốc 15% Validation và 15% Test** của toàn tập `clean_traffic_data.csv` (`40,575` dòng).
> - Khi đánh giá trên Validation và Test, mọi chỉ số **MAE, RMSE, MAPE, $R^2$** chỉ được tính trên các bước thời gian có quan sát thực (`is_observed == True`), không tính điểm trên các giờ khe hở nội suy.

---

## 3. Nhật ký Phân rã Đa mùa vụ (MSTL) & Kiểm định Tính dừng

### 3.1. Kết quả Bóc tách MSTL (`periods=(24, 168)`) trên tập Train

![Bóc tách đa mùa vụ MSTL](figures/07_sarimax_mstl_decomposition.png)

| Thành phần cấu trúc | Chu kỳ | Tỷ lệ phương sai giải thích (%) | Diễn giải nghiệp vụ |
| :--- | :---: | :---: | :--- |
| **Mùa vụ Ngày (`seasonal_24`)** | $24$ giờ | **78.94%** | Chi phối mạnh nhất: đỉnh cao điểm sáng ($7\text{–}8\text{h}$), chiều ($16\text{–}17\text{h}$) và đáy đêm khuya ($0\text{–}4\text{h}$). |
| **Mùa vụ Tuần (`seasonal_168`)** | $168$ giờ | **15.31%** | Phân hóa rõ rệt cấu trúc 2 đỉnh ngày thường vs 1 đỉnh trưa thoải vào Thứ 7, Chủ Nhật. |
| **Xu hướng (`trend`)** | Dài hạn | **1.38%** | Biến thiên chậm theo mùa khí hậu Minnesota (giảm mùa đông, tăng mùa hè). |
| **Phần dư (`residual`)** | — | **3.09%** | Phản ánh nhiễu ngẫu nhiên, thời tiết bất lợi và sự kiện ngày lễ đột biến. |

### 3.2. Kiểm định Tính dừng (ADF & KPSS) & ACF/PACF

![ACF và PACF trên chuỗi sai phân mùa 24h](figures/08_sarimax_acf_pacf.png)

| Biến đổi chuỗi | ADF Statistic | ADF p-value | KPSS Statistic | KPSS p-value | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Chuỗi gốc ($y_t$) | `-14.7883` | `2.19e-27` | `0.9005` | `0.01` | Trend/Difference Stationary (cần sai phân mùa) |
| **Sai phân mùa 24h ($\Delta_{24} y_t$)** | `-18.8534` | `0.0000` | `0.0055` | `0.10` | **Dừng hoàn toàn (Stationary)** |
| Sai phân bậc 1 + mùa 24h ($\Delta\Delta_{24} y_t$) | `-21.5841` | `0.0000` | `0.0125` | `0.10` | Dừng (nguy cơ over-differencing) |

- **Kết luận lựa chọn bậc sai phân:** Sai phân mùa $\Delta_{24} y_t$ ($d=0, D=1, s=24$) đã đạt trạng thái dừng theo cả ADF ($p < 0.001$) và KPSS ($p = 0.10 \ge 0.05$), không cần lấy thêm sai phân bậc 1 ($d=1$) gây khuếch đại nhiễu.

---

## 4. Nhật ký Thực nghiệm Đóng góp Biến Ngoại sinh (Ablation Study trên Validation)

Dữ liệu chi tiết được lưu tại [`reports/sarimax_ablation_results.csv`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/reports/sarimax_ablation_results.csv). Các cấu hình SARIMA/SARIMAX dùng chung bậc $(1,0,1)(1,1,1)_{24}$ trên cửa sổ huấn luyện $4,380$ giờ gần nhất của Train:

| Cấu hình mô hình | Số biến ngoại sinh | AIC | Val 1-step MAE | Val 1-step RMSE | Val 1-step MAPE (%) | Val Full-Horizon MAE | Val Full-Horizon RMSE | Val Full-Horizon MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Naive ($y_{t-24}$) | 0 | — | 559.68 | 1,005.22 | 25.08% | 559.68 | 1,005.22 | 25.08% |
| Baseline Naive ($y_{t-168}$) | 0 | — | 342.51 | 644.34 | 14.23% | 342.51 | 644.34 | 14.23% |
| Pure SARIMA (Không ngoại sinh) | 0 | 65,338.0 | 290.72 | 427.42 | 15.67% | 607.10 | 904.65 | 29.50% |
| SARIMAX (+ Mùa vụ Tuần/Cuối tuần) | 9 | 63,700.4 | 247.34 | 376.56 | 13.43% | 357.08 | 568.19 | 19.75% |
| SARIMAX (+ Tuần + Ngày lễ) | 12 | 63,605.0 | **245.11** | **375.58** | **13.21%** | 345.63 | **526.07** | 18.67% |
| **SARIMAX Full (+ Tuần + Ngày lễ + Thời tiết)** | **18** | **63,599.4** | 246.12 | 377.77 | 13.28% | **345.10** | 526.81 | **18.60%** |

**Phát hiện quan trọng từ Ablation Study:**
- Khi thêm **Mùa vụ Tuần & Tương tác Cuối tuần**, AIC giảm **1,637.6 điểm** ($65,338 \to 63,700$), sai số dự báo Full-Horizon MAE giảm mạnh **41.2%** ($607.10 \to 357.08$).
- Khi thêm **Biến Ngày lễ & Tương tác Giờ Ngày lễ** (`is_holiday`, `hol_sin_h_1`, `hol_cos_h_1`), AIC giảm thêm **95.4 điểm**, Full-Horizon RMSE giảm từ `568.19` xuống `526.07`.
- Khi tích hợp đầy đủ **6 biến Thời tiết**, mô hình đạt **AIC thấp nhất (`63,599.4`)** và **Full-Horizon MAE/MAPE tốt nhất (`345.10`, `18.60%`)**.

---

## 5. Nhật ký Tinh chỉnh Tham số $(p,d,q)(P,D,Q)_{24}$ (Hyperparameter Tuning)

Dữ liệu đầy đủ được lưu tại [`reports/sarimax_tuning_results.csv`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/reports/sarimax_tuning_results.csv). Tất cả $8$ ứng viên đều hội tụ (`converged = True`):

| STT | $(p,d,q)(P,D,Q)_{24}$ | Thời gian fit (s) | Converged | AIC | BIC | Val 1-step MAE | Val 1-step RMSE | Val 1-step MAPE (%) | Val Dyn MAE | Val Dyn RMSE | Val Dyn MAPE (%) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`(1, 0, 1)(1, 1, 1, 24)`** | 49.04 | True | 63,599.41 | **63,746.00** | **246.12** | 377.77 | **13.28%** | 345.10 | 526.81 | **18.60%** |
| 2 | `(2, 0, 1)(1, 1, 1, 24)` | 53.01 | True | **63,598.02** | 63,750.98 | 246.17 | 377.95 | 13.28% | **345.09** | **526.80** | 18.60% |
| 3 | `(1, 1, 1)(0, 1, 1, 24)` | 36.40 | True | 63,963.76 | 64,103.97 | 248.13 | **349.32** | 14.07% | 370.48 | 531.86 | 20.68% |
| 4 | `(2, 0, 1)(0, 1, 1, 24)` | 46.29 | True | 63,684.51 | 63,831.10 | 248.15 | 379.17 | 13.48% | 347.81 | 530.83 | 18.71% |
| 5 | `(1, 0, 1)(0, 1, 1, 24)` | 32.43 | True | 63,692.98 | 63,833.20 | 249.27 | 380.88 | 13.60% | 349.21 | 532.44 | 18.86% |
| 6 | `(0, 0, 1)(0, 1, 1, 24)` | 27.39 | True | 64,357.11 | 64,490.95 | 272.23 | 454.17 | 15.00% | 351.88 | 537.29 | 18.94% |
| 7 | `(1, 0, 0)(1, 1, 0, 24)` | 36.67 | True | 65,442.91 | 65,576.75 | 290.95 | 427.88 | 15.46% | 379.42 | 619.91 | 19.60% |
| 8 | `(1, 0, 1)(1, 1, 0, 24)` | 33.63 | True | 65,130.25 | 65,270.47 | 292.88 | 439.26 | 15.77% | 380.78 | 621.06 | 19.88% |

**Quyết định chọn mô hình:**  
Chọn **`SARIMAX(1, 0, 1)(1, 1, 1, 24)`** vì đạt **BIC thấp nhất (`63,746.00`)**, **Val 1-step MAE thấp nhất (`246.12`)**, **Val MAPE thấp nhất (`13.28%` / `18.60%`)** và tinh gọn hơn `(2, 0, 1)(1, 1, 1, 24)` 1 tham số AR.

---

## 6. Huấn luyện Mô hình Cuối cùng (Train + Validation) & Ý nghĩa Biến Ngoại sinh

Mô hình **`SARIMAX(1, 0, 1)(1, 1, 1, 24)`** được huấn luyện lại trên toàn bộ **17,991 giờ** (`2016-01-01 00:00:00` → `2018-01-19 14:00:00`), thời gian fit `1,776.2s`, hội tụ hoàn toàn (`converged = True`), **AIC = `260,089.94`**, **BIC = `260,269.23`**.

![Tác động của các biến ngoại sinh chính](figures/11_sarimax_exog_impact.png)

### Các hệ số nổi bật & Kiểm định ý nghĩa thống kê (`z-test`)

| Nhóm / Biến | Hệ số (Coef) | Std Err | z-statistic | p-value | Diễn giải định lượng |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `is_weekend` | `-876.0265` | `21.5397` | `-40.6704` | `< 0.0001` | Lưu lượng nền cuối tuần giảm mạnh ~876 xe/giờ so với ngày thường. |
| `wknd_cos_h_2` / `wknd_sin_h_1` | `+1,066.44` / `-897.56` | `16.29` / `21.65` | `+65.49` / `-41.46` | `< 0.0001` | Điều chỉnh hình dạng đường cong 24h (xóa đỉnh sáng/chiều, dồn về trưa). |
| `sin_w_1` / `cos_w_1` | `-84.84` / `-135.93` | `14.07` / `13.15` | `-6.03` / `-10.34` | `< 0.0001` | Bắt chu kỳ biến thiên liên tục 168 giờ trong tuần. |
| `is_holiday` | `-678.3363` | `37.8205` | `-17.9357` | `< 0.0001` | Ngày lễ làm giảm trung bình ~678 xe/giờ. |
| `hol_sin_h_1` / `hol_cos_h_1` | `-404.56` / `+618.00` | `54.37` / `43.44` | `-7.44` / `+14.23` | `< 0.0001` | Tương tác làm phẳng đỉnh cao điểm sáng vào các ngày nghỉ lễ. |
| `temp_c` (chuẩn hóa) | `+42.5221` | `13.1387` | `+3.2364` | `0.0012` | Thời tiết ấm áp thúc đẩy lưu lượng phương tiện tăng có ý nghĩa thống kê. |
| `clouds_all` (chuẩn hóa) | `-24.7476` | `3.9722` | `-6.2301` | `< 0.0001` | Độ che phủ mây tăng làm giảm nhẹ lưu lượng. |
| `rain_1h` (chuẩn hóa) | `-3.8027` | `2.3040` | `-1.6505` | `0.0988` | Mưa theo giờ có xu hướng làm giảm nhẹ lưu lượng. |
| `ar.L1` / `ma.L1` | `0.5497` / `0.3140` | `0.0086` / `0.0095` | `63.86` / `33.07` | `< 0.0001` | Tự tương quan ngắn hạn mạnh giữa các giờ liên tiếp. |
| `ar.S.L24` / `ma.S.L24` | `0.1657` / `-1.0304` | `0.0078` / `0.0023` | `21.17` / `-442.15` | `< 0.0001` | Cấu trúc động mùa vụ 24h ổn định cao. |

---

## 7. Kết quả Dự báo & Đánh giá trên Tập Test Độc lập (`2018-01-19` → `2018-09-30`)

Toàn bộ kết quả được lưu chuẩn hóa trong [`reports/sarimax_metrics.json`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/reports/sarimax_metrics.json).

### 7.1. Bảng chỉ số tổng thể trên 6,087 quan sát thực của tập Test

| Chế độ dự báo (Test Set) | MAE (xe/h) | RMSE (xe/h) | MAPE (%) | $R^2$ | Ý nghĩa vận hành |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1-step-ahead Rolling (1 giờ)** | **230.78** | **350.54** | **12.73%** | **0.9684** | Điều phối giao thông thời gian thực theo từng giờ (Kalman filter cập nhật liên tục). |
| **Rolling 24h-ahead (Theo ngày)** | **305.36** | **447.69** | **16.55%** | **0.9485** | Lập kế hoạch điều tiết/bảo trì cho trọn 24 giờ ngày kế tiếp. |
| **Full-horizon Dynamic (8.5 tháng)** | **357.84** | **506.03** | **17.59%** | **0.9341** | Dự báo dài hạn toàn tập Test chỉ dùng thông tin lịch & thời tiết (không dùng lưu lượng quá khứ trong suốt 8.5 tháng). |

![Đối sánh dự báo SARIMAX trên tập Test](figures/09_sarimax_test_forecast.png)

### 7.2. Phân tích sai số theo phân khúc ngày & khung giờ (Test Set)

| Phân nhóm | Số giờ thực | 1-step MAE | 1-step RMSE | 1-step MAPE (%) | 24h-ahead MAE | 24h-ahead MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `day_type: Weekday` | `4,202` | **205.45** | **311.47** | **9.73%** | 257.69 | 12.25% |
| `day_type: Weekend` | `1,766` | 281.18 | 415.93 | 18.72% | 383.19 | 24.15% |
| `day_type: Holiday` | `119` | 377.30 | 540.83 | 29.76% | 833.52 | 55.53% |
| `time_segment: Giờ cao điểm (7-8h, 16-17h)` | `700` | 299.44 | 430.55 | **5.30%** | 427.31 | **7.83%** |
| `time_segment: Giờ bình thường (ban ngày)` | `3,876` | 243.22 | 372.34 | 8.70% | 335.02 | 13.10% |
| `time_segment: Đêm khuya (0-5h)` | `1,511` | **167.07** | **231.34** | 26.52% | 172.77 | 29.44% |

---

## 8. Chẩn đoán Phần dư (Residual Diagnostics) & Hạn chế phát hiện

![Chẩn đoán phần dư SARIMAX trên tập Test](figures/10_sarimax_residual_diagnostics.png)

- **Kiểm định Ljung-Box trên phần dư Test:** `lb_stat = 1,232.47` (lag 12), `1,804.37` (lag 24), `2,021.37` (lag 48), đều có $p < 0.001$.
- **Phân tích chuyên môn & Định hướng cho các Sprint tiếp theo:**
  1. Phần dư phân phối tập trung đối xứng quanh $0$ với độ chính xác cực cao vào giờ cao điểm ngày thường (**MAPE = 5.30%**), nhưng vẫn còn tự tương quan có ý nghĩa và đuôi dài (heavy tails) trên Q-Q plot.
  2. Nguyên nhân chính đến từ bản chất **tuyến tính cộng tính** của SARIMAX:
     - **Ngày lễ dị biệt (`Holiday` MAPE = 29.76%):** Các ngày lễ mang tính chất trái ngược nhau (lễ gia đình giảm sâu vs `State Fair` / `Labor Day` có luồng du lịch cục bộ) nhưng đang được gộp chung qua biến nhị phân `is_holiday`.
     - **Tương tác phi tuyến thời tiết–khung giờ:** Mưa lớn hoặc rét sâu dưới $-10^\circ\text{C}$ vào giờ cao điểm tác động phi tuyến khác hẳn ban đêm.
  3. Đây là động lực trực tiếp để nhóm triển khai các mô hình phi tuyến (**LightGBM / XGBoost** và **GRU Deep Learning**) ở các nhiệm vụ tiếp theo nhằm so sánh công bằng trên cùng tập Test `6,087` quan sát này!
