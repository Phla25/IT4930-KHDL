# TÀI LIỆU LÝ THUYẾT THỐNG KÊ CHUỖI THỜI GIAN & MÔ HÌNH SARIMAX

**Học phần:** IT4930 - Nhập môn Khoa học Dữ liệu (IT4930-KHDL)  
**Đơn vị:** Viện Công nghệ Thông tin và Truyền thông - Đại học Bách khoa Hà Nội (HUST)  
**Đề tài:** Dự báo lưu lượng giao thông liên bang I-94 (*Metro Interstate Traffic Volume Forecasting*)  
**Phạm vi tài liệu:** Nền tảng lý thuyết thống kê chuỗi thời gian cho nhiệm vụ **SP2-T1 (`US-08`, `US-03`, `US-04`)** — từ phân rã đa mùa vụ **MSTL**, kiểm định tính dừng **ADF/KPSS**, nhận diện **ACF/PACF**, mô hình hóa **SARIMAX** dạng State-Space & Kalman Filter, đến hồi quy điều hòa động (Dynamic Harmonic Regression) cho hai chu kỳ ngày/tuần.  
**Tài liệu thực nghiệm liên kết:** [`notebooks/04_model_sarimax.ipynb`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/notebooks/04_model_sarimax.ipynb) | [`src/model_sarimax.py`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/src/model_sarimax.py) | [`reports/sarimax_experiment_log.md`](file:///c:/Users/Admin/Documents/KHDL/IT4930-KHDL/reports/sarimax_experiment_log.md)

---

## MỤC LỤC
1. [Phần I: Nền tảng Chuỗi thời gian & Phân rã Đa mùa vụ (MSTL)](#phần-i-nền-tảng-chuỗi-thời-gian--phân-rã-đa-mùa-vụ-mstl)
   - [1.1. Bản chất Chuỗi thời gian & Nguyên tắc Chia tập Không rò rỉ](#11-bản-chất-chuỗi-thời-gian--nguyên-tắc-chia-tập-không-rò-rỉ)
   - [1.2. Mô hình Phân rã Cấu trúc (Trend, Seasonality, Residual)](#12-mô-hình-phân-rã-cấu-trúc-trend-seasonality-residual)
   - [1.3. Phân rã Đa mùa vụ MSTL ($s_1 = 24\text{h}$, $s_2 = 168\text{h}$)](#13-phân-rã-đa-mùa-vụ-mstl-s_1--24texth-s_2--168texth)
2. [Phần II: Tính dừng, Phép Sai phân & Chẩn đoán ACF / PACF](#phần-ii-tính-dừng-phép-sai-phân--chẩn-đoán-acf--pacf)
   - [2.1. Tính dừng yếu (Weak Stationarity)](#21-tính-dừng-yếu-weak-stationarity)
   - [2.2. Toán tử Trễ $L$ & Sai phân Thường / Sai phân Mùa](#22-toán-tử-trễ-l--sai-phân-thường--sai-phân-mùa)
   - [2.3. Cặp Kiểm định Bổ trợ ADF và KPSS](#23-cặp-kiểm-định-bổ-trợ-adf-và-kpss)
   - [2.4. Tự tương quan (ACF) & Tự tương quan Riêng phần (PACF)](#24-tự-tương-quan-acf--tự-tương-quan-riêng-phần-pacf)
3. [Phần III: Từ ARMA, ARIMA đến Mô hình Tổng quát SARIMAX](#phần-iii-từ-arma-arima-đến-mô-hình-tổng-quát-sarimax)
   - [3.1. Mô hình AR(p), MA(q) và ARMA(p, q)](#31-mô-hình-arp-maq-và-armap-q)
   - [3.2. Mô hình Tích hợp ARIMA(p, d, q) & SARIMA$(p,d,q)(P,D,Q)_s$](#32-mô-hình-tích-hợp-arimap-d-q--sarimapdqpdq_s)
   - [3.3. Tích hợp Biến ngoại sinh: Hồi quy với Sai số SARIMA (SARIMAX)](#33-tích-hợp-biến-ngoại-sinh-hồi-quy-với-sai-số-sarima-sarimax)
   - [3.4. Bóc tách Đa mùa vụ Ngày/Tuần bằng Hồi quy Điều hòa Động (Fourier)](#34-bóc-tách-đa-mùa-vụ-ngàytuần-bằng-hồi-quy-điều-hòa-động-fourier)
4. [Phần IV: Không gian Trạng thái, Bộ lọc Kalman & Chọn Tham số](#phần-iv-không-gian-trạng-thái-bộ-lọc-kalman--chọn-tham-số)
   - [4.1. Biểu diễn State-Space & Bộ lọc Kalman](#41-biểu-diễn-state-space--bộ-lọc-kalman)
   - [4.2. Ước lượng Hợp lý Cực đại (MLE) & Tiêu chuẩn AIC / BIC](#42-ước-lượng-hợp-lý-cực-đại-mle--tiêu-chuẩn-aic--bic)
5. [Phần V: Chiến lược Dự báo, Chỉ số Đánh giá & Kiểm định Phần dư](#phần-v-chiến-lược-dự-báo-chỉ-số-đánh-giá--kiểm-định-phần-dư)
   - [5.1. Ba Chế độ Dự báo Thực nghiệm](#51-ba-chế-độ-dự-báo-thực-nghiệm)
   - [5.2. Hệ chỉ số MAE, RMSE, MAPE và $R^2$](#52-hệ-chỉ-số-mae-rmse-mape-và-r2)
   - [5.3. Chẩn đoán Phần dư: Kiểm định Ljung-Box & Giới hạn Tuyến tính](#53-chẩn-đoán-phần-dư-kiểm-định-ljung-box--giới-hạn-tuyến-tính)

---

## Phần I: Nền tảng Chuỗi thời gian & Phân rã Đa mùa vụ (MSTL)

### 1.1. Bản chất Chuỗi thời gian & Nguyên tắc Chia tập Không rò rỉ

Trong các bài toán học máy dạng bảng thông thường, các mẫu dữ liệu thường được giả định là **độc lập và phân phối đồng nhất (I.I.D. — Independent and Identically Distributed)**. Trái lại, một **chuỗi thời gian (Time Series)** $\{y_t\}_{t=1}^T$ là tập các quan sát được ghi nhận tuần tự tại các mốc thời gian cách đều nhau ($\Delta t = 1\text{ giờ}$ trên cao tốc I-94), trong đó giá trị tại thời điểm $t$ phụ thuộc chặt chẽ vào quá khứ $y_{t-1}, y_{t-2}, \dots, y_{t-24}, y_{t-168}$.

Hai hệ quả phương pháp luận bắt buộc khi làm việc với chuỗi thời gian:
1. **Lưới thời gian đều (Regular Frequency Grid):** Mô hình trạng thái SARIMAX đánh chỉ số độ trễ theo số bước $k$. Nếu dữ liệu bị khuyết một mốc giờ (ví dụ nhảy từ `06:00` sang `08:00`), phép trễ $y_{t-24}$ sẽ lệch thành $25\text{ giờ}$ trước. Do đó, cần reindex chuỗi về tần suất chuẩn `freq='h'` trước khi huấn luyện, đồng thời giữ mặt nạ `is_observed` để **chỉ chấm điểm đánh giá trên các giờ thực sự đo được**.
2. **Phân chia tuần tự theo thời gian (Time-based Split):** Tuyệt đối **không dùng xáo trộn ngẫu nhiên (Random K-Fold)** vì sẽ gây **rò rỉ tương lai (*Data Leakage*)**. Tương tự, mọi phép chuẩn hóa biến ngoại sinh (như Z-score của nhiệt độ, lượng mưa, tốc độ gió) chỉ được phép tính $\mu, \sigma$ trên tập huấn luyện (`Train`, hoặc `Train + Validation` trước khi kiểm thử trên `Test`).

---

### 1.2. Mô hình Phân rã Cấu trúc (Trend, Seasonality, Residual)

Một chuỗi lưu lượng giao thông theo giờ $y_t$ có thể biểu diễn dưới dạng **mô hình cộng tính (Additive Decomposition)**:

$$y_t = T_t + S_t^{(24)} + S_t^{(168)} + R_t$$

Trong đó:
- **$T_t$ (Trend — Xu hướng dài hạn):** Biến đổi chậm qua nhiều tháng/năm (ví dụ lưu lượng cao tốc I-94 giảm nhẹ vào mùa đông băng tuyết tại Minnesota và tăng vào mùa hè).
- **$S_t^{(24)}$ (Daily Seasonality — Mùa vụ Ngày):** Quy luật lặp lại theo chu kỳ $24\text{ giờ}$ (đêm khuya thưa xe $0\text{–}4\text{h}$, cao điểm sáng $7\text{–}8\text{h}$, cao điểm chiều $16\text{–}17\text{h}$).
- **$S_t^{(168)}$ (Weekly Seasonality — Mùa vụ Tuần):** Quy luật lặp lại theo chu kỳ $7 \times 24 = 168\text{ giờ}$ (phân biệt cấu trúc hai đỉnh của ngày đi làm Thứ 2–Thứ 6 với cấu trúc một đỉnh trưa thoải của Thứ 7–Chủ Nhật).
- **$R_t$ (Residual / Irregular Component — Phần dư):** Biến động ngắn hạn chưa giải thích bởi lịch lặp cố định, chủ yếu do **thời tiết cực đoan** (mưa, tuyết, sương mù), **ngày lễ liên bang**, và nhiễu ngẫu nhiên.

---

### 1.3. Phân rã Đa mùa vụ MSTL ($s_1 = 24\text{h}$, $s_2 = 168\text{h}$)

Thuật toán **STL** (*Seasonal-Trend decomposition using Loess*) truyền thống chỉ bóc tách được **một** chu kỳ mùa vụ tại một thời điểm. Để xử lý đồng thời hai chu kỳ lồng nhau của giao thông đô thị, **MSTL (Multiple Seasonal-Trend decomposition using Loess)** thực hiện quy trình lặp theo thứ tự từ chu kỳ ngắn đến chu kỳ dài:

```mermaid
flowchart LR
    Y["Chuoi goc y_t"] --> S1["1. STL voi s_1 = 24h<br/>Rut trich Mua vu Ngay S_24"]
    S1 --> D1["Chuoi da khu 24h:<br/>y_t - S_24"]
    D1 --> S2["2. STL voi s_2 = 168h<br/>Rut trich Mua vu Tuan S_168"]
    S2 --> TR["3. Uoc luong Xu huong T_t<br/>va Phan du R_t"]
    TR -.->|Lap lai toi khi hoi tu| S1
```

Để định lượng mức độ đóng góp của từng thành phần, ta tính **tỷ lệ phương sai giải thích**:

$$\text{Share}(C) = \frac{\text{Var}(C_t)}{\text{Var}(y_t)} \times 100\%, \quad C \in \{T, S^{(24)}, S^{(168)}, R\}$$

Trên dữ liệu thực tế I-94 (`SP2-T1`), MSTL chứng minh $S_t^{(24)}$ chiếm **78.94%** và $S_t^{(168)}$ chiếm **15.31%** (tổng **94.25%** phương sai), khẳng định mùa vụ ngày và tuần là cấu trúc xương sống của bài toán.

---

## Phần II: Tính dừng, Phép Sai phân & Chẩn đoán ACF / PACF

### 2.1. Tính dừng yếu (Weak Stationarity)

Các mô hình họ ARIMA yêu cầu chuỗi đầu vào (hoặc chuỗi sau khi lấy sai phân) phải thỏa mãn **tính dừng yếu (*Covariance / Weak Stationarity*)**:
1. **Kỳ vọng không đổi theo thời gian:** $\mathbb{E}[y_t] = \mu < \infty, \ \forall t$.
2. **Phương sai hữu hạn và không đổi:** $\text{Var}(y_t) = \sigma^2 < \infty, \ \forall t$.
3. **Hiệp phương sai tự thân chỉ phụ thuộc khoảng cách trễ $k$:**
   $$\gamma(k) = \text{Cov}(y_t, y_{t-k}) = \mathbb{E}[(y_t - \mu)(y_{t-k} - \mu)], \quad \forall t, k$$

Nếu chuỗi không dừng (ví dụ có xu hướng hoặc mùa vụ mạnh làm $\mathbb{E}[y_t]$ biến thiên theo giờ trong ngày), phép hồi quy tuyến tính truyền thống dễ tạo ra **hồi quy giả (Spurious Regression)** và ước lượng tham số AR/MA không ổn định.

---

### 2.2. Toán tử Trễ $L$ & Sai phân Thường / Sai phân Mùa

Ký hiệu **toán tử trễ (Lag / Backshift Operator)** $L$:

$$L\,y_t = y_{t-1}, \qquad L^k\,y_t = y_{t-k}$$

Từ đó định nghĩa hai phép biến đổi đưa chuỗi về trạng thái dừng:
- **Sai phân thường bậc $d$ (Non-seasonal Differencing):** Loại bỏ xu hướng tuyến tính/bước nhảy mức độ:
  $$\Delta y_t = (1 - L) y_t = y_t - y_{t-1}, \qquad \Delta^d y_t = (1 - L)^d y_t$$
- **Sai phân mùa bậc $D$ với chu kỳ $s$ (Seasonal Differencing):** Loại bỏ cấu trúc mùa vụ lặp lại sau mỗi $s$ bước (với dữ liệu giờ là $s = 24$):
  $$\Delta_s y_t = (1 - L^s) y_t = y_t - y_{t-s}, \qquad \Delta_s^D y_t = (1 - L^s)^D y_t$$

> **Lưu ý tránh Over-differencing:** Mỗi lần lấy sai phân đều làm tăng phương sai của nhiễu trắng độc lập (ví dụ $\text{Var}(\varepsilon_t - \varepsilon_{t-1}) = 2\sigma^2$). Vì vậy chỉ tăng $d$ hoặc $D$ khi kiểm định thống kê chứng minh chuỗi thực sự chưa dừng.

---

### 2.3. Cặp Kiểm định Bổ trợ ADF và KPSS

Trong thực hành thống kê chuỗi thời gian hiện đại, không bao giờ chỉ dựa vào một kiểm định đơn lẻ mà cần phối hợp đồng thời **ADF** và **KPSS** vì hai kiểm định có giả thuyết gốc ($H_0$) **ngược chiều nhau**:

| Tiêu chí | **ADF (Augmented Dickey-Fuller)** | **KPSS (Kwiatkowski-Phillips-Schmidt-Shin)** |
| :--- | :--- | :--- |
| **Giả thuyết gốc ($H_0$)** | Chuỗi **không dừng** (tồn tại nghiệm đơn vị — *Unit Root*). | Chuỗi **dừng** (quanh hằng số hoặc quanh xu hướng). |
| **Giả thuyết đối ($H_1$)** | Chuỗi **dừng**. | Chuỗi **không dừng** (có nghiệm đơn vị). |
| **Điều kiện kết luận "Dừng"** | Bác bỏ $H_0$ (**p-value $< 0.05$**). | Không bác bỏ $H_0$ (**p-value $\ge 0.05$**). |

**Ma trận quyết định 4 trường hợp:**
1. **ADF p < 0.05 và KPSS p ≥ 0.05:** Chuỗi **dừng thực sự** — không cần lấy thêm sai phân.
2. **ADF p ≥ 0.05 và KPSS p < 0.05:** Chuỗi **không dừng thực sự** — cần lấy sai phân ($d$ hoặc $D$).
3. **ADF p < 0.05 và KPSS p < 0.05** *(xảy ra trên chuỗi gốc $y_t$ của I-94)*: Chuỗi có **xu hướng/mùa vụ tất định (Trend/Seasonal Stationary)** chứ chưa dừng hoàn toàn quanh mức trung bình hằng — cần sai phân mùa $\Delta_{24}$ hoặc đưa thành phần mùa vụ vào biến ngoại sinh.
4. **ADF p ≥ 0.05 và KPSS p ≥ 0.05:** Thiếu bằng chứng thống kê mạnh (thường do cỡ mẫu quá nhỏ).

---

### 2.4. Tự tương quan (ACF) & Tự tương quan Riêng phần (PACF)

Với chuỗi dừng $z_t$:
- **Hàm Tự tương quan (ACF — Autocorrelation Function)** tại độ trễ $k$:
  $$\rho_k = \frac{\text{Cov}(z_t, z_{t-k})}{\text{Var}(z_t)} = \frac{\gamma(k)}{\gamma(0)} \in [-1, 1]$$
  Đo tổng tương quan trực tiếp và gián tiếp giữa $z_t$ và $z_{t-k}$.
- **Hàm Tự tương quan Riêng phần (PACF — Partial Autocorrelation Function)** tại độ trễ $k$:
  Đo tương quan **trực tiếp** giữa $z_t$ và $z_{t-k}$ sau khi đã loại bỏ ảnh hưởng tuyến tính của toàn bộ các trễ trung gian $z_{t-1}, z_{t-2}, \dots, z_{t-k+1}$ (tương đương hệ số $\phi_{kk}$ trong hồi quy $z_t = \sum_{j=1}^k \phi_{kj} z_{t-j} + e_t$).

**Quy tắc nhận diện bậc mô hình Box–Jenkins trên ACF / PACF:**

| Đặc trưng đồ thị | Quá trình **AR($p$)** | Quá trình **MA($q$)** | Quá trình hỗn hợp **ARMA($p, q$)** |
| :--- | :--- | :--- | :--- |
| **ACF** | Tắt dần theo hàm mũ hoặc hình sin tắt dần | **Cắt cụt về 0 sau trễ $q$** | Tắt dần sau trễ $q$ |
| **PACF** | **Cắt cụt về 0 sau trễ $p$** | Tắt dần theo hàm mũ / dao động | Tắt dần sau trễ $p$ |
| **Thành phần mùa vụ ($s=24$)** | Nhìn tại các bội số $24, 48, 72\dots$ | Nhìn tại các bội số $24, 48, 72\dots$ | Chọn $(P, Q)$ nhỏ rồi tinh chỉnh bằng AIC/BIC |

---

## Phần III: Từ ARMA, ARIMA đến Mô hình Tổng quát SARIMAX

### 3.1. Mô hình AR(p), MA(q) và ARMA(p, q)

1. **Mô hình Tự hồi quy bậc $p$ — AR($p$):** Giá trị hiện tại là tổ hợp tuyến tính của $p$ giá trị quá khứ và nhiễu trắng $\varepsilon_t \sim \mathcal{WN}(0, \sigma^2)$:
   $$y_t = c + \sum_{i=1}^{p} \phi_i y_{t-i} + \varepsilon_t \iff \phi_p(L) y_t = c + \varepsilon_t$$
   trong đó đa thức tự hồi quy $\phi_p(L) = 1 - \phi_1 L - \phi_2 L^2 - \dots - \phi_p L^p$. Điều kiện dừng yêu cầu mọi nghiệm của $\phi_p(z) = 0$ nằm ngoài vòng tròn đơn vị ($|z| > 1$).

2. **Mô hình Trung bình trượt bậc $q$ — MA($q$):** Giá trị hiện tại là tổ hợp tuyến tính của các cú sốc nhiễu ngẫu nhiên trong $q$ bước gần nhất:
   $$y_t = \mu + \varepsilon_t + \sum_{j=1}^{q} \theta_j \varepsilon_{t-j} \iff y_t = \mu + \theta_q(L)\varepsilon_t$$
   trong đó đa thức trung bình trượt $\theta_q(L) = 1 + \theta_1 L + \dots + \theta_q L^q$. Điều kiện khả nghịch (*Invertibility*) yêu cầu mọi nghiệm của $\theta_q(z) = 0$ nằm ngoài vòng tròn đơn vị.

3. **Mô hình Kết hợp — ARMA($p, q$):**
   $$\phi_p(L) y_t = c + \theta_q(L)\varepsilon_t$$

---

### 3.2. Mô hình Tích hợp ARIMA(p, d, q) & SARIMA$(p,d,q)(P,D,Q)_s$

Khi chuỗi gốc $y_t$ chưa dừng mà chỉ dừng sau sai phân bậc $d$, ta áp dụng ARMA trên chuỗi sai phân $\Delta^d y_t = (1-L)^d y_t$, thu được **ARIMA($p, d, q$)**.

Để xử lý dữ liệu có tính chu kỳ lặp lại mỗi $s$ bước (với giao thông theo giờ: $s = 24$), Box & Jenkins mở rộng thành **SARIMA$(p, d, q)(P, D, Q)_s$** bằng cách nhân thêm cặp đa thức mùa vụ $\Phi_P(L^s)$ và $\Theta_Q(L^s)$:

$$\Phi_P(L^s)\,\phi_p(L)\,(1 - L^s)^D (1 - L)^d y_t = \Theta_Q(L^s)\,\theta_q(L)\,\varepsilon_t$$

Trong đó:
- $(p, d, q)$: Bậc tự hồi quy, sai phân, trung bình trượt **ngắn hạn** (liên tiếp từng giờ $t-1, t-2, \dots$).
- $(P, D, Q)_s$: Bậc tự hồi quy mùa, sai phân mùa, trung bình trượt mùa theo **chu kỳ $s$** (liên kết cùng khung giờ giữa các ngày $t-24, t-48, \dots$).
- Cụ thể với cấu hình tối ưu trong dự án **`SARIMA(1,0,1)(1,1,1)_{24}`**:
  $$(1 - \Phi_1 L^{24})(1 - \phi_1 L)(1 - L^{24}) y_t = (1 + \Theta_1 L^{24})(1 + \theta_1 L)\varepsilon_t$$
  Nhờ tích đa thức, mô hình tự động nắm bắt tương tác chéo giữa giờ liền kề và cùng giờ ngày hôm trước (ví dụ hệ số hiệu ứng trễ $L^{25}$ xuất hiện tự nhiên qua $\phi_1 \Phi_1 L^{25}$).

---

### 3.3. Tích hợp Biến ngoại sinh: Hồi quy với Sai số SARIMA (SARIMAX)

Để đưa các yếu tố bên ngoài (thời tiết, ngày lễ, lịch cuối tuần) ký hiệu bằng vector $X_t \in \mathbb{R}^M$ vào mô hình, `statsmodels.tsa.statespace.sarimax.SARIMAX` xây dựng theo dạng **Hồi quy Động với Sai số SARIMA (*Regression with SARIMA Errors*)**:

$$\begin{aligned}
y_t &= X_t^\top \beta + \eta_t \\
\Phi_P(L^s)\,\phi_p(L)\,(1 - L^s)^D (1 - L)^d \eta_t &= \Theta_Q(L^s)\,\theta_q(L)\,\varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2)
\end{aligned}$$

**Tại sao biểu diễn này ưu việt cho phân tích định lượng?**
- Nếu viết $y_t$ ở dạng ARMAX thuần ($\phi(L) y_t = X_t^\top \beta + \theta(L)\varepsilon_t$), hệ số $\beta$ bị trộn lẫn vào mẫu số $\phi(L)^{-1}$, rất khó diễn giải tác động trực tiếp lên lưu lượng xe.
- Với dạng *Regression with SARIMA Errors*, thành phần **$\beta_j$ biểu diễn trực tiếp mức thay đổi kỳ vọng của `traffic_volume` (đơn vị: xe/giờ)** khi biến ngoại sinh $X_{t,j}$ tăng 1 đơn vị (hoặc 1 độ lệch chuẩn nếu đã chuẩn hóa Z-score), trong khi cấu trúc tự tương quan động được cô lập hoàn toàn vào phần dư $\eta_t$.

---

### 3.4. Bóc tách Đa mùa vụ Ngày/Tuần bằng Hồi quy Điều hòa Động (Fourier)

Lưu lượng giao thông có **hai chu kỳ lồng nhau**: ngày ($s_1 = 24$) và tuần ($s_2 = 168$). Trong SARIMAX, ta **không đặt trực tiếp $s = 168$** vào phần tử $(P,D,Q)_s$ vì kích thước vector trạng thái tăng theo $O(s)$ dẫn tới độ phức tạp Kalman Filter tăng theo $O(s^3)$ ($\approx 168^3 \approx 4.74 \times 10^6$ phép toán mỗi bước thời gian).

Giải pháp kinh điển theo Hyndman & Athanasopoulos (*Dynamic Harmonic Regression*) là kết hợp **$s = 24$ trong SARIMA** với **các cặp điều hòa Fourier và biến tương tác trong $X_t$**:

1. **Điều hòa chu kỳ tuần ($P_w = 168\text{ giờ}$):** Gọi $h_w(t) \in \{0, 1, \dots, 167\}$ là giờ trong tuần:
   $$\sin\left(\frac{2\pi \cdot h_w(t)}{168}\right), \qquad \cos\left(\frac{2\pi \cdot h_w(t)}{168}\right)$$
2. **Tương tác hình dạng ngày thường vs cuối tuần (`is_weekend` $\times$ Fourier ngày $24\text{h}$):**
   Sai phân $\Delta_{24} y_t$ hoạt động tốt giữa Thứ 3 với Thứ 4, nhưng bị **lệch pha mạnh** vào Thứ 7 (so với Thứ 6) và Thứ 2 (so với Chủ Nhật). Do đó ta bổ sung:
   $$X_t^{(\text{wknd})} = \text{is\_weekend}_t \cdot \left[1,\ \left\{\sin\left(\frac{2\pi k \cdot \text{hour}_t}{24}\right), \cos\left(\frac{2\pi k \cdot \text{hour}_t}{24}\right)\right\}_{k=1}^{3}\right]$$
   Giúp mô hình thay đổi trơn tru biên độ và vị trí đỉnh từ "2 đỉnh cao điểm ngày thường" sang "1 đỉnh trưa cuối tuần".
3. **Tương tác Ngày lễ (`is_holiday` $\times$ Fourier bậc 1):**
   Ngày lễ không chỉ làm giảm mức nền (`is_holiday`) mà còn **xóa đỉnh cao điểm sáng $7\text{–}8\text{h}$** tương tự cuối tuần. Cặp `hol_sin_h_1`, `hol_cos_h_1` giúp mô hình điều biến chính xác đường cong 24h trong các ngày nghỉ lễ.

---

## Phần IV: Không gian Trạng thái, Bộ lọc Kalman & Chọn Tham số

### 4.1. Biểu diễn State-Space & Bộ lọc Kalman

`statsmodels` biểu diễn phương trình SARIMAX dưới dạng **Mô hình Không gian Trạng thái Tuyến tính (Linear Gaussian State-Space Model)**:

$$\begin{aligned}
\text{Phương trình quan sát (Observation):} \quad y_t &= Z_t \alpha_t + X_t^\top \beta + \epsilon_t \\
\text{Phương trình chuyển trạng thái (Transition):} \quad \alpha_{t+1} &= T_t \alpha_t + R_t \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q_t)
\end{aligned}$$

**Bộ lọc Kalman (Kalman Filter)** đệ quy tại mỗi bước $t = 1, \dots, T$:
1. **Bước Dự báo (Predict):** $\hat{\alpha}_{t|t-1} = T \hat{\alpha}_{t-1|t-1}$, kèm ma trận hiệp phương sai dự báo $P_{t|t-1}$.
2. **Tính sai số đổi mới (Innovation):** $v_t = y_t - Z\hat{\alpha}_{t|t-1} - X_t^\top \beta$ và phương sai $F_t = Z P_{t|t-1} Z^\top$.
3. **Bước Cập nhật (Update):** Khi quan sát thực $y_t$ xuất hiện, trạng thái ẩn được hiệu chỉnh qua **Độ lợi Kalman (Kalman Gain)** $K_t = P_{t|t-1} Z^\top F_t^{-1}$:
   $$\hat{\alpha}_{t|t} = \hat{\alpha}_{t|t-1} + K_t v_t$$

**Hai tối ưu kỹ thuật áp dụng trong `src/model_sarimax.py`:**
- **`simple_differencing=True` khi dò tham số:** Thực hiện sai phân $(1-L)^d (1-L^s)^D$ trực tiếp lên dữ liệu trước khi đưa vào ma trận trạng thái, rút ngắn chiều vector $\alpha_t$ (loại bỏ $D\cdot s = 24$ chiều trạng thái tích phân), tăng tốc hội tụ L-BFGS-B gấp **3–5 lần**, sau đó dùng tham số hội tụ này làm điểm khởi tạo ấm (*warm-start*) cho mô hình đầy đủ `simple_differencing=False` để dự báo trực tiếp trên thang đo gốc.
- **`low_memory=True` khi lưu trữ:** Bỏ qua lưu trữ toàn bộ lịch sử ma trận hiệp phương sai $P_t \in \mathbb{R}^{m \times m}$ tại mọi $T \approx 18,000$ bước thời gian, giúp file `models/sarimax_model.pkl` giảm từ **>1.1 GB** xuống còn **~17.4 MB** mà vẫn giữ nguyên 100% năng lực dự báo và kiểm định.

---

### 4.2. Ước lượng Hợp lý Cực đại (MLE) & Tiêu chuẩn AIC / BIC

Từ chuỗi sai số đổi mới $v_t$ và phương sai $F_t$ do Bộ lọc Kalman trả về, hàm **Log-Likelihood** của toàn chuỗi là:

$$\ell(\theta) = -\frac{T_{\text{eff}}}{2}\ln(2\pi) - \frac{1}{2}\sum_{t=d_{\text{burn}}+1}^{T} \left(\ln |F_t| + \frac{v_t^2}{F_t}\right)$$

Để chọn bậc $(p,d,q)(P,D,Q)_s$ tối ưu mà không bị quá khớp (*overfitting*) khi thêm tham số tự do $k$:
- **AIC (Akaike Information Criterion):** $\text{AIC} = -2\,\ell(\hat{\theta}) + 2k$
- **BIC (Bayesian Information Criterion):** $\text{BIC} = -2\,\ell(\hat{\theta}) + k\ln(T_{\text{eff}})$

Trong chuỗi dữ liệu lớn ($T_{\text{eff}} > 4,000$), $\ln(T_{\text{eff}}) > 8$, do đó **BIC phạt độ phức tạp chặt chẽ hơn AIC** và ưu tiên mô hình tinh gọn có khả năng tổng quát hóa tốt nhất trên tập Validation/Test.

---

## Phần V: Chiến lược Dự báo, Chỉ số Đánh giá & Kiểm định Phần dư

### 5.1. Ba Chế độ Dự báo Thực nghiệm

| Chế độ dự báo | Cơ chế cập nhật trạng thái | Hàm API trong `statsmodels` | Ý nghĩa ứng dụng thực tế |
| :--- | :--- | :--- | :--- |
| **1-step-ahead Rolling** | Tham số $(\beta, \phi, \theta, \Phi, \Theta)$ cố định từ Train+Val; Kalman Filter cập nhật trạng thái mỗi giờ khi có $y_{t-1}$. | `res.apply(y_test, exog=X_test).fittedvalues` | Điều phối giao thông thời gian thực theo từng giờ tiếp theo ($t-1 \to t$). |
| **Rolling 24h-ahead** | Cứ mỗi 24 giờ mới cập nhật trạng thái 1 lần, dự báo động trọn 24 bước tiếp theo không nhìn $y$ trong ngày. | `res.append(..., refit=False)` + `get_prediction(dynamic=0)` theo block 24h | Lập kế hoạch vận hành, phân luồng và bảo trì theo từng ngày (*day-ahead*). |
| **Full-horizon Dynamic** | Không sử dụng bất kỳ giá trị $y$ nào trong suốt 8.5 tháng Test; chỉ dự báo từ cấu trúc mùa vụ và biến ngoại sinh $X_t$. | `res.get_forecast(steps=len(y_test), exog=X_test)` | Đánh giá độ bền cấu trúc dài hạn và kịch bản dự báo quy hoạch (kèm khoảng tin cậy 95%). |

---

### 5.2. Hệ chỉ số MAE, RMSE, MAPE và $R^2$

Với $N$ quan sát thực tế (`is_observed == True`) trên tập Test:

$$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} |y_i - \hat{y}_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$

$$\text{MAPE (\%)} = \frac{100}{N}\sum_{i=1}^{N} \left|\frac{y_i - \hat{y}_i}{y_i}\right|, \qquad R^2 = 1 - \frac{\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}(y_i - \bar{y})^2}$$

- **MAE** phản ánh sai số trung bình trực quan theo đơn vị **xe/giờ**.
- **RMSE** phạt bình phương các sai lệch lớn vào giờ cao điểm hoặc sự kiện bất thường.
- **MAPE** đo sai số tương đối theo phần trăm; cần lưu ý vào **khung giờ đêm khuya ($0\text{–}5\text{h}$)** khi mẫu số $y_i$ nhỏ ($400\text{–}700$ xe/h), một sai số tuyệt đối nhỏ ($\sim 167$ xe/h) vẫn tạo ra MAPE cao hơn hẳn giờ cao điểm ($\sim 5.3\%$ khi $y_i \approx 6,000$ xe/h).

---

### 5.3. Chẩn đoán Phần dư: Kiểm định Ljung-Box & Giới hạn Tuyến tính

Một mô hình chuỗi thời gian lý tưởng phải trích xuất hết thông tin có quy luật, để lại phần dư $e_t = y_t - \hat{y}_{t|t-1}$ tiệm cận **nhiễu trắng (*White Noise*)**: kỳ vọng bằng 0, phân phối gần chuẩn (Q-Q Plot) và không còn tự tương quan ở các độ trễ $k = 1, \dots, h$.

**Kiểm định Ljung-Box ($Q$-statistic):**

$$Q(h) = N(N+2) \sum_{k=1}^{h} \frac{\hat{\rho}_k^2(e)}{N - k} \sim \chi^2_{h - p - q - P - Q}$$

Với giả thuyết gốc $H_0$: các hệ số tự tương quan phần dư $\rho_1 = \dots = \rho_h = 0$.

**Nhận diện giới hạn tuyến tính của SARIMAX (cầu nối sang Sprint tiếp theo):**  
Trên dữ liệu tần suất cao ($N = 6,087$ giờ), ngay cả khi SARIMAX đạt $R^2 = 0.9684$ và MAPE giờ cao điểm $= 5.30\%$, kiểm định Ljung-Box vẫn bác bỏ $H_0$ ($p < 0.001$) và Q-Q Plot còn đuôi dài. Nguyên nhân cốt lõi là SARIMAX giả định **quan hệ tuyến tính – cộng tính**:
1. Chưa tách được tác động **phi tuyến** giữa các nhóm ngày lễ đối lập (Lễ Tạ ơn / Giáng sinh giảm sâu vs `State Fair` / `Labor Day` có lưu lượng du lịch riêng).
2. Chưa nắm bắt tương tác **ngưỡng phi tuyến** của thời tiết cực đoan (nhiệt độ dưới $-10^\circ\text{C}$ hay mưa lớn vào đúng giờ cao điểm).

Đây chính là cơ sở lý thuyết để so sánh đối chứng SARIMAX với các mô hình phi tuyến (**LightGBM / XGBoost** và **GRU Deep Learning**) trên cùng tập Test độc lập.
