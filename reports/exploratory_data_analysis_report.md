# 📈 BÁO CÁO PHÂN TÍCH VÀ KHÁM PHÁ DỮ LIỆU CHUYÊN SÂU (EDA REPORT)

**Học phần:** IT4930 - Nhập môn Khoa học Dữ liệu (IT4930-KHDL)  
**Đơn vị:** Viện Công nghệ Thông tin và Truyền thông - Đại học Bách khoa Hà Nội (HUST)  
**Đề tài:** Dự báo lưu lượng giao thông liên bang I-94 (*Metro Interstate Traffic Volume Forecasting*)  
**Tập dữ liệu phân tích:** `data/processed/clean_traffic_data.csv` (Đã qua tích hợp SP1-T2 và làm sạch SP1-T3)  
**Quy mô dữ liệu:** **40,576 dòng quan sát**, **22 thuộc tính** (Thời gian quan sát từ 10/2012 đến 09/2018)  
**Tác giả thực hiện:** Nhóm nghiên cứu IT4930-KHDL  

---

## MỤC LỤC
1. [Giới thiệu & Mục tiêu Báo cáo](#1-giới-thiệu--mục-tiêu-báo-cáo)
2. [Phân tích Chi tiết Từng Nhóm Biểu đồ & Tri thức Miền Rút ra](#2-phân-tích-chi-tiết-từng-nhóm-biểu-đồ--tri-thức-miền-rút-ra)
   - [2.1. Phân phối của Biến mục tiêu `traffic_volume`](#21-phân-phối-của-biến-mục-tiêu-traffic_volume)
   - [2.2. Chu kỳ 24 Giờ & Sự phân hóa Ngày thường - Cuối tuần - Ngày lễ](#22-chu-kỳ-24-giờ--sự-phân-hóa-ngày-thường---cuối-tuần---ngày-lễ)
   - [2.3. Xu hướng Chuỗi thời gian & Tính Mùa vụ theo Tháng/Năm](#23-xu-hướng-chuỗi-thời-gian--tính-mùa-vụ-theo-thángnăm)
   - [2.4. Tác động của Sự kiện & Lịch Nghỉ lễ Liên bang](#24-tác-động-của-sự-kiện--lịch-nghỉ-lễ-liên-bang)
   - [2.5. Tác động của Điều kiện Khí tượng Thời tiết](#25-tác-động-của-điều-kiện-khí-tượng-thời-tiết)
   - [2.6. Ma trận Tương quan Tuyến tính Đa biến](#26-ma-trận-tương-quan-tuyến-tính-đa-biến)
3. [Tổng kết Tri thức Miền & Ý nghĩa Nghiệp vụ](#3-tổng-kết-tri-thức-miền--ý-nghĩa-nghiệp-vụ)
4. [Định hướng Kỹ thuật cho các Giai đoạn Tiếp theo](#4-định-hướng-kỹ-thuật-cho-các-giai-đoạn-tiếp-theo)
   - [4.1. Kế hoạch Kỹ nghệ Đặc trưng (Feature Engineering - Sprint 2)](#41-kế-hoạch-kỹ-nghệ-đặc-trưng-feature-engineering---sprint-2)
   - [4.2. Chiến lược Phân chia Dữ liệu Huấn luyện & Đánh giá (Data Splitting)](#42-chiến-lược-phân-chia-dữ-liệu-huấn-luyện--đánh-giá-data-splitting)
   - [4.3. Định hướng Lựa chọn Thuật toán Học máy (Model Selection)](#43-định-hướng-lựa-chọn-thuật-toán-học-máy-model-selection)

---

## 1. Giới thiệu & Mục tiêu Báo cáo

Sau khi dữ liệu thô từ 3 nguồn độc lập (Cảm biến giao thông ATR 301, Trạm thời tiết địa phương và Lịch nghỉ lễ liên bang) được hợp nhất ở Task **SP1-T2** và loại bỏ ngoại lai phi vật lý, bù khuyết chuỗi thời gian ở Task **SP1-T3**, tập dữ liệu sạch `clean_traffic_data.csv` đã đạt tính toàn vẹn 100% (không còn giá trị missing `NaN`, không còn nhiệt độ $0\text{ K}$ hay lượng mưa $9,831\text{ mm}$).

Báo cáo này tổng hợp kết quả phân tích khám phá dữ liệu (Exploratory Data Analysis - EDA) nhằm:
1. Khám phá bản chất thống kê, hình dạng phân phối của biến mục tiêu `traffic_volume`.
2. Bóc tách các chu kỳ mang tính quy luật (chu kỳ giờ, ngày trong tuần, tháng, mùa) và phát hiện các đột biến do ngày lễ hoặc thời tiết cực đoan.
3. Cung cấp căn cứ thực nghiệm vững chắc để thiết kế các đặc trưng đầu vào (*Feature Engineering*) và lựa chọn mô hình học máy tối ưu cho bài toán hồi quy dự báo lưu lượng giao thông.

---

## 2. Phân tích Chi tiết Từng Nhóm Biểu đồ & Tri thức Miền Rút ra

### 2.1. Phân phối của Biến mục tiêu `traffic_volume`

![Phân phối Lưu lượng Giao thông](figures/01_traffic_volume_distribution.png)

#### Các chỉ số thống kê định lượng cốt lõi:
- **Số lượng mẫu quan sát:** $40,576$ bản ghi theo giờ.
- **Giá trị nhỏ nhất (Min):** $1$ xe/giờ.
- **Giá trị lớn nhất (Max):** $7,280$ xe/giờ.
- **Trung bình (Mean):** $3,291.16$ xe/giờ.
- **Trung vị (Median):** $3,431.00$ xe/giờ.
- **Độ lệch chuẩn (Std):** $1,976.11$ xe/giờ.
- **Hệ số bất đối xứng (Skewness):** $-0.110$ (phân phối gần đối xứng, hơi lệch nhẹ về bên trái).
- **Độ nhọn (Kurtosis):** $-1.294$ (phân phối dẹt hơn phân phối chuẩn Gauss, đặc trưng của phân phối đa đỉnh).

#### Phát hiện quan trọng & Ý nghĩa rút ra:
1. **Dạng phân phối tam đỉnh (Trimodal Distribution):** Biểu đồ Histogram và đường ước lượng mật độ nhân (KDE) thể hiện chính xác **3 đỉnh (3 modes)** rõ rệt:
   - **Đỉnh 1 (Đêm khuya - $\approx 489$ xe/giờ):** Tương ứng với các khung giờ đêm khuya và rạng sáng ($0\text{h} - 4\text{h}$), khi phần lớn người dân đang ngủ và hoạt động vận tải hàng hóa ở mức tối thiểu.
   - **Đỉnh 2 (Chuyển tiếp & Cuối tuần - $\approx 2,901$ xe/giờ):** Tương ứng với các khung giờ giao thời sáng sớm ($5\text{h} - 6\text{h}$), tối muộn ($20\text{h} - 22\text{h}$) của ngày thường và mức lưu thông ban ngày của Thứ Bảy, Chủ Nhật, Ngày Lễ.
   - **Đỉnh 3 (Giờ làm việc & Cao điểm - $\approx 4,737$ xe/giờ):** Tương ứng với toàn bộ các khung giờ ban ngày chính thức và các đợt cao điểm di chuyển của ngày thường ($7\text{h} - 18\text{h}$).
2. **Khoảng dữ liệu hợp lý:** Biểu đồ hộp (Boxplot) cho thấy toàn bộ dữ liệu nằm trọn vẹn trong khoảng $[1, 7280]$ xe/giờ. Không còn các điểm dị biệt âm hoặc $0$ vào giờ cao điểm, chứng minh quy trình làm sạch (SP1-T3) đã loại bỏ thành công lỗi cảm biến vật lý.
3. **Hàm ý mô hình:** Vì phân phối có tới 3 đỉnh phản ánh 3 trạng thái sinh hoạt khác nhau, các mô hình tuyến tính đơn giản sẽ gặp khó khăn lớn. Ngược lại, các mô hình cây quyết định (LightGBM/XGBoost) kết hợp đặc trưng phân tầng khung giờ (`time_phase`) sẽ học và phân loại cực kỳ chính xác.

---

### 2.2. Chu kỳ 24 Giờ & Sự phân hóa Ngày thường - Cuối tuần - Ngày lễ

![Mẫu hình 24 Giờ và Ngày trong tuần](figures/02_hourly_weekday_weekend_patterns.png)

#### Phân tích mẫu hình đường biểu diễn 24 giờ:
Dữ liệu cho thấy sự khác biệt mang tính bản chất giữa 3 loại ngày:

| Khung giờ | Ngày thường (Weekday) | Cuối tuần (Weekend) | Ngày lễ (Holiday) | Đặc trưng giao thông |
| :---: | :---: | :---: | :---: | :--- |
| **0h - 4h (Đêm)** | $390 - 740$ xe/h | $600 - 1,200$ xe/h | $450 - 800$ xe/h | Thấp điểm toàn diện; cuối tuần cao hơn ngày thường do hoạt động giải trí đêm. |
| **7h - 8h (Sáng)** | **$5,619 - 6,158$ xe/h** | $\approx 1,700$ xe/h | $\approx 1,400$ xe/h | **Đỉnh cao điểm sáng (Morning Rush Hour)** trên ngày thường do đi làm/đi học. Hoàn toàn biến mất vào ngày nghỉ. |
| **12h - 14h (Trưa)** | $\approx 4,900$ xe/h | **$\approx 4,400$ xe/h** | $\approx 3,300$ xe/h | Ngày thường duy trì ổn định; Cuối tuần đạt đỉnh do di chuyển ăn uống, mua sắm. |
| **16h - 17h (Chiều)** | **$5,871 - 6,288$ xe/h** | $\approx 4,370$ xe/h | $\approx 3,200$ xe/h | **Đỉnh cao điểm chiều (Evening Rush Hour)** trên ngày thường khi tan sở về nhà. |
| **20h - 23h (Tối)** | Giảm nhanh về $1,500$ | Giảm chậm hơn | Giảm nhanh | Lưu lượng thu hẹp dần về đêm. |

#### Phân tích phân phối theo 7 ngày trong tuần:
- **Thứ 2 đến Thứ 6 (Thứ 3, 4, 5 cao nhất):** Mức lưu lượng trung bình ngày duy trì ổn định quanh $3,600 - 3,800$ xe/giờ với độ biến thiên tập trung ở dải cao.
- **Thứ 7 & Chủ Nhật:** Lưu lượng trung bình ngày sụt giảm xuống còn $2,400 - 2,700$ xe/giờ. Chủ Nhật có lưu lượng thấp nhất trong toàn bộ 7 ngày.

#### Hàm ý quan trọng rút ra:
- Biến thời gian `hour` và `day_type` là **yếu tố quyết định số 1** chi phối lưu lượng giao thông.
- Một mô hình dự báo không thể chỉ dựa vào `hour` đơn thuần mà phải kết hợp tương tác chéo giữa `hour` và `day_type` (hoặc `is_weekend`). Ví dụ: 7h sáng ngày Thứ Ba có lưu lượng gấp hơn 3.5 lần so với 7h sáng Chủ Nhật.

---

### 2.3. Xu hướng Chuỗi thời gian & Tính Mùa vụ theo Tháng/Năm

![Xu hướng Chuỗi thời gian theo Tháng và Năm](figures/03_monthly_yearly_trends.png)

#### Phân tích tính chu kỳ theo Tháng trong năm (Monthly Seasonality):
- **Tháng có lưu lượng thấp nhất:** Tháng 12 ($3,039$ xe/h) và Tháng 1 ($3,062$ xe/h).
- **Tháng có lưu lượng cao nhất:** Tháng 6 ($3,423$ xe/h) và Tháng 8 ($3,430$ xe/h).
- **Lý do thực tế:** Tiểu bang Minnesota nằm ở cực bắc nước Mỹ, nổi tiếng với mùa đông khắc nghiệt, nhiệt độ thường xuyên dưới $-15^\circ\text{C}$ kèm bão tuyết lớn, khiến người dân hạn chế tối đa việc di chuyển trên cao tốc. Ngược lại, mùa hè và đầu thu (tháng 6 đến tháng 10) thời tiết ấm áp, thuận lợi cho du lịch và giao thương, lưu lượng xe tăng từ $12\% - 15\%$.

#### Phân tích đường xu hướng chuỗi thời gian (Daily Trend & MA-30):
- Đường trung bình trượt 30 ngày (Moving Average 30 days - màu đỏ) cho thấy nhịp dao động hình sin lặp lại có tính chu kỳ niên độ cực kỳ ổn định qua các năm 2013, 2016, 2017 và 2018.
- Không phát hiện thấy xu hướng tăng trưởng bùng nổ theo năm (không có upward trend dài hạn), chứng tỏ tuyến cao tốc I-94 tại khu vực này đã đạt trạng thái giao thông bão hòa theo năng lực thiết kế hạ tầng.

---

### 2.4. Tác động của Sự kiện & Lịch Nghỉ lễ Liên bang

![Tác động của Ngày lễ](figures/04_holiday_impact.png)

#### Phân tích so sánh định lượng:
- **Lưu lượng trung bình Ngày thường (Non-holiday):** $3,313.65$ xe/giờ.
- **Lưu lượng trung bình Ngày lễ (Holiday):** $2,555.19$ xe/giờ.
- **Mức độ sụt giảm:** Trung bình **giảm $22.89\%$** trên toàn tuyến.

#### Bóc tách các ngày lễ cụ thể:
1. **Ngày lễ sụt giảm nghiêm trọng nhất:**
   - **Thanksgiving Day (Lễ Tạ ơn):** Phần lớn cơ quan đóng cửa, người dân đoàn tụ tại gia; các trạm kiểm soát ghi nhận lưu lượng sụt giảm mạnh nhất.
   - **Christmas Day (Lễ Giáng sinh):** Lưu lượng ở mức thấp kỷ lục của năm.
   - **New Year's Day (Tết Dương lịch):** Sáng mùng 1 đường cao tốc gần như vắng bóng phương tiện.
2. **Ngày lễ có lưu lượng duy trì khá cao:**
   - **Labor Day (Lễ Lao động), Independence Day (Quốc khánh 4/7), Memorial Day:** Người dân có kỳ nghỉ cuối tuần kéo dài (Long weekend) và đổ xô đi du lịch, cắm trại, khiến các khung giờ đầu và cuối kỳ nghỉ lưu lượng tăng đột biến.

#### Hàm ý kỹ thuật:
- Biến cờ `is_holiday` đơn thuần là chưa đủ; việc giữ lại tên ngày lễ `holiday_name` hoặc nhóm ngày lễ theo hành vi (Lễ gia đình như Thanksgiving/Christmas vs Lễ du lịch như Memorial/Labor Day) sẽ giúp mô hình bắt được biến động chính xác hơn.

---

### 2.5. Tác động của Điều kiện Khí tượng Thời tiết

![Tác động của Khí tượng Thời tiết](figures/05_weather_impact.png)

#### Phân tích tác động của Nhiệt độ (`temp_c`):
- Khi nhiệt độ xuống dưới $-10^\circ\text{C}$, lưu lượng trung bình giảm đáng kể. Nhiệt độ cực thấp gây đóng băng mặt đường (*Black Ice*), động cơ khó khởi động và tầm nhìn suy giảm.
- Khi nhiệt độ ấm áp ($10^\circ\text{C} - 25^\circ\text{C}$), lưu lượng đạt mức tối ưu cao nhất.

#### Phân tích tác động của Nhóm Thời tiết chính (`weather_main`):
- **Thời tiết thuận lợi (Clear, Clouds):** Chiếm trên $70\%$ dữ liệu, lưu lượng xe duy trì ở mức cao và ổn định ($> 3,300$ xe/h).
- **Thời tiết bất lợi (Rain, Snow, Mist, Drizzle):** Gây giảm lưu lượng trung bình từ $5\% - 12\%$ và làm giảm tốc độ lưu thông dòng xe.
- **Thời tiết nguy hiểm cực đoan (Squall - Gió lốc, Sương mù dày Fog/Mist):** Làm lưu lượng xe sụt giảm nghiêm trọng do các tài xế chủ động hoãn lịch trình hoặc chọn đường tránh đô thị thay vì đi cao tốc.

---

### 2.6. Ma trận Tương quan Tuyến tính Đa biến

![Ma trận Tương quan Pearson](figures/06_correlation_matrix.png)

#### Bảng hệ số tương quan tuyến tính Pearson với `traffic_volume`:

| Thuộc tính đầu vào | Hệ số tương quan ($r$) | Hướng tác động | Đánh giá ý nghĩa |
| :--- | :---: | :---: | :--- |
| **`hour`** | **$+0.35$** | Thuận | Biến tương quan đơn tuyến tính mạnh nhất với lưu lượng xe. |
| **`temp_c` (Nhiệt độ)** | **$+0.13$** | Thuận | Thời tiết ấm áp thúc đẩy lưu lượng xe tăng lên. |
| **`clouds_all` (Mây phủ)** | **$+0.07$** | Thuận nhẹ | Mây che bớt nắng chói mắt khi lái xe trên cao tốc. |
| **`wind_speed_ms` (Tốc độ gió)** | **$+0.04$** | Rất yếu | Hầu như không ảnh hưởng tuyến tính đáng kể. |
| **`month` (Tháng)** | **$-0.01$** | Rất yếu | Do tính phi tuyến (chu kỳ mùa) triệt tiêu tương quan tuyến tính. |
| **`rain_1h` (Lượng mưa)** | **$-0.03$** | Nghịch nhẹ | Mưa lớn cản trở phương tiện lưu thông. |
| **`is_holiday` (Ngày lễ)** | **$-0.04$** | Nghịch | Ngày lễ làm giảm tổng thể lưu lượng xe. |
| **`snow_1h` (Lượng tuyết)** | **$-0.01$** | Rất yếu | Dữ liệu tuyết rất thưa (sparse) phần lớn thời gian bằng 0. |

#### Bài học rút ra từ Ma trận tương quan:
- Hệ số tương quan tuyến tính Pearson của nhiều biến số (như `month`, `temp`, `is_holiday`) ở mức thấp không có nghĩa là chúng không có giá trị dự báo! Thực tế, mối quan hệ giữa chúng với lưu lượng xe mang bản chất **phi tuyến tính (Non-linear)** và **tuần hoàn (Cyclical)**:
  - Giờ 23h ($r$ giảm) liền kề giờ 0h đêm; tháng 12 liền kề tháng 1.
  - Tác động của ngày lễ chỉ xuất hiện cục bộ ở một số ngày nhất định.
- Do đó, nếu chỉ dùng mô hình hồi quy tuyến tính đơn giản không có biến đổi phi tuyến, mô hình sẽ không tận dụng được các yếu tố thời tiết và ngày lễ.

---

## 3. Tổng kết Tri thức Miền & Ý nghĩa Nghiệp vụ

| # | Hiện tượng quan sát | Giải thích nghiệp vụ Giao thông đô thị |
| :---: | :--- | :--- |
| **1** | Hai đỉnh cao điểm sáng (7-8h) và chiều (16-17h) | Đây là tuyến cao tốc I-94 huyết mạch nối 2 đại đô thị Minneapolis và Saint Paul (*Twin Cities*). Dòng phương tiện chủ đạo là người lao động và học sinh đi làm/đi học vào buổi sáng và tan tầm vào buổi chiều. |
| **2** | Cuối tuần chỉ có 1 đỉnh trưa rộng (12-16h) | Hoạt động đi làm biến mất; lưu lượng chuyển dịch sang mục đích sinh hoạt gia đình, mua sắm và vui chơi cuối tuần. |
| **3** | Mùa đông lưu lượng giảm sâu | Khí hậu vùng Midwest nước Mỹ có mùa đông khắc nghiệt với băng tuyết dày; chính quyền địa phương khuyến cáo hạn chế di chuyển khi có bão tuyết. |
| **4** | Ngày lễ giảm lưu lượng nhưng đêm trước lễ tăng | Các kỳ nghỉ lễ lớn làm đóng cửa công sở và trường học, nhưng buổi chiều/tối trước ngày lễ thường có làn sóng di chuyển về quê hoặc đi nghỉ mát (*Holiday getaway traffic*). |

---

## 4. Định hướng Kỹ thuật cho các Giai đoạn Tiếp theo

Dựa trên toàn bộ kết quả phân tích khám phá dữ liệu, nhóm đề xuất kế hoạch thực hiện cho các Sprint tiếp theo như sau:

### 4.1. Kế hoạch Kỹ nghệ Đặc trưng (Feature Engineering - Sprint 2)

#### a. Mã hóa tuần hoàn (Cyclical Encoding):
Thay vì để `hour` ($0 - 23$) và `month` ($1 - 12$) ở dạng số nguyên đơn thuần, áp dụng biến đổi lượng giác để giữ tính liên tục qua ranh giới nửa đêm và giao thừa:
$$\text{sin\_hour} = \sin\left(\frac{2\pi \times \text{hour}}{24}\right), \quad \text{cos\_hour} = \cos\left(\frac{2\pi \times \text{hour}}{24}\right)$$
$$\text{sin\_month} = \sin\left(\frac{2\pi \times \text{month}}{12}\right), \quad \text{cos\_month} = \cos\left(\frac{2\pi \times \text{month}}{12}\right)$$

#### b. Tạo các biến cờ chỉ số (Domain Binary Flags):
- `is_rush_morning`: $1$ nếu `hour` $\in \{7, 8\}$ và là `Weekday`; ngược lại $0$.
- `is_rush_evening`: $1$ nếu `hour` $\in \{16, 17\}$ và là `Weekday`; ngược lại $0$.
- `is_weekend`: $1$ nếu là Thứ 7 hoặc Chủ Nhật.
- `is_freezing`: $1$ nếu `temp_c` $< 0^\circ\text{C}$ (nguy cơ đóng băng đường).
- `is_severe_weather`: $1$ nếu thời tiết là Squall, Snow, hoặc Thunderstorm.

#### c. Tạo đặc trưng chuỗi thời gian (Lag Features & Rolling Windows):
Dữ liệu giao thông có tính tự tương quan (Autocorrelation) cực cao với quá khứ gần:
- **Đặc trưng trễ (Lags):**
  - $\text{lag\_1h} = y_{t-1}$: Lưu lượng của giờ ngay trước.
  - $\text{lag\_2h} = y_{t-2}$: Lưu lượng 2 giờ trước.
  - $\text{lag\_24h} = y_{t-24}$: Lưu lượng cùng khung giờ ngày hôm qua.
  - $\text{lag\_168h} = y_{t-168}$: Lưu lượng cùng khung giờ của tuần trước (chu kỳ 7 ngày $\times$ 24 giờ).
- **Thống kê trượt (Rolling Statistics):**
  - $\text{rolling\_mean\_3h}$, $\text{rolling\_std\_3h}$: Trung bình và độ biến động động lượng 3 giờ gần nhất.
  - $\text{rolling\_mean\_24h}$: Xu hướng trung bình cả ngày vừa qua.

---

### 4.2. Chiến lược Phân chia Dữ liệu Huấn luyện & Đánh giá (Data Splitting)

> [!WARNING]
> **Tuyệt đối không sử dụng K-Fold Cross-Validation ngẫu nhiên (Random K-Fold)** cho tập dữ liệu này!  
> Việc xáo trộn ngẫu nhiên sẽ dẫn tới lỗi **Rò rỉ Dữ liệu Chuỗi thời gian (Time-series Data Leakage)**: mô hình dùng thông tin tương lai để dự đoán quá khứ, dẫn tới điểm số kiểm thử ảo giác cực cao nhưng hoàn toàn thất bại khi áp dụng dự báo thực tế.

#### Phương án phân chia chuẩn theo mốc thời gian (Time-based Split):
- **Tập Huấn luyện (Train Set - 70%):** Từ **10/2012** đến **12/2016** ($\approx 28,000$ quan sát).
- **Tập Thẩm định (Validation Set - 15%):** Từ **01/2017** đến **10/2017** ($\approx 6,000$ quan sát) dùng để tinh chỉnh siêu tham số (*Hyperparameter Tuning*).
- **Tập Kiểm thử (Test Set - 15%):** Từ **11/2017** đến **09/2018** ($\approx 6,000$ quan sát) dùng để đánh giá năng lực tổng quát hóa cuối cùng.

---

### 4.3. Định hướng Lựa chọn Thuật toán Học máy (Model Selection)

Nhóm đề xuất lộ trình xây dựng và so sánh các lớp mô hình:
1. **Mô hình Cơ sở (Baseline Models):**
   - Naive Persistence Baseline ($y_t = y_{t-24}$).
   - Hồi quy Tuyến tính (Linear Regression, Ridge, Lasso) để làm mốc đối chuẩn tối thiểu.
2. **Mô hình Cây nâng cao (Tree-based Ensembles - Trọng tâm đề xuất):**
   - **Random Forest Regressor:** Bắt tốt quan hệ phi tuyến và tương tác giữa các biến thời gian và thời tiết.
   - **LightGBM / XGBoost Regressor:** Tốc độ huấn luyện vượt trội, xử lý cực tốt dữ liệu bảng kết hợp lag features, độ chính xác cao nhất cho dữ liệu chuỗi thời gian dạng bảng.
3. **Mô hình Học sâu (Deep Learning - Tùy chọn nâng cao):**
   - Mạng hồi quy LSTM (Long Short-Term Memory) hoặc GRU để học trực tiếp chuỗi phụ thuộc thời gian nhiều bước.
4. **Hệ chỉ số đánh giá (Evaluation Metrics):**
   - **MAE (Mean Absolute Error):** Đo độ lệch tuyệt đối trung bình theo đơn vị xe/giờ (dễ diễn giải nghiệp vụ).
   - **RMSE (Root Mean Squared Error):** Phạt nặng các lỗi dự báo sai lệch lớn vào giờ cao điểm.
   - **$R^2$ Score (Coefficient of Determination):** Đo tỷ lệ phương sai mà mô hình giải thích được.

---
*Báo cáo được hoàn thiện và lưu trữ tại [reports/exploratory_data_analysis_report.md](file:///D:/lessonsatuniversity/DataScience/IT4930-KHDL/reports/exploratory_data_analysis_report.md) phục vụ giai đoạn nghiệm thu Sprint 1 & chuẩn bị cho Sprint 2.*
