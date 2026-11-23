# 🚗 Đồ án Môn học: IT4930 - Nhập môn Khoa học Dữ liệu (IT4930-KHDL)

**Đề tài:** Dự báo lưu lượng giao thông liên bang I-94 (*Metro Interstate Traffic Volume Forecasting*)  
**Đơn vị:** Viện Công nghệ Thông tin và Truyền thông - Đại học Bách khoa Hà Nội (HUST)  

---

## 📌 1. Giới thiệu Đề tài
Dự án tập trung vào việc nghiên cứu, tiền xử lý, phân tích khám phá (EDA) và ứng dụng các mô hình học máy (Machine Learning) để **dự báo lưu lượng giao thông theo giờ (`traffic_volume`)** trên tuyến đường cao tốc liên bang **I-94 Westbound** (đoạn nối Minneapolis và Saint Paul, tiểu bang Minnesota, Hoa Kỳ), kết hợp các yếu tố mốc thời gian, điều kiện khí tượng (nhiệt độ, lượng mưa, tuyết, mây, tốc độ gió) và lịch nghỉ lễ liên bang.

### Mục tiêu kỹ thuật
- **Tích hợp dữ liệu đa nguồn:** Hợp nhất 3 nguồn dữ liệu độc lập (Giao thông từ trạm cảm biến ATR 301, Khí tượng thời tiết, Lịch nghỉ lễ liên bang).
- **Làm sạch & Bù khuyết chuyên sâu:** Khử bỏ ngoại lai cảm biến vật lý (nhiệt độ $0\text{ K}$, mưa $9831\text{ mm}$), áp dụng nội suy chuỗi thời gian (Linear Interpolation).
- **Kỹ nghệ đặc trưng (Feature Engineering):** Tạo chu kỳ thời gian (Cyclical Hour/Month), các đặc trưng trễ (Lag features), thống kê trượt (Rolling statistics).
- **Mô hình hóa (Modeling):** Xây dựng các mô hình dự báo hồi quy (Linear Regression, Ridge, Random Forest, XGBoost, LightGBM, LSTM) với chiến lược kiểm thử phân chia theo chuỗi thời gian (*Time-based split*).

---

## 🗂️ 2. Cấu trúc Thư mục Dự án

```text
IT4930-KHDL/
│
├── data/
│   ├── raw/                                    # Dữ liệu thô nguyên bản (Read-only)
│   │   ├── traffic_data_raw.csv                # Dữ liệu trạm cảm biến ATR 301 (date_time, traffic_volume)
│   │   ├── weather_data_raw.csv                # Dữ liệu trạm thời tiết (temp, rain, snow, wind, clouds...)
│   │   └── holiday_calendar_raw.csv            # Danh mục ngày lễ liên bang và tiểu bang
│   ├── interim/                                # Dữ liệu trung gian sau tích hợp (SP1-T2)
│   │   └── merged_traffic_data.csv             # Dữ liệu gộp 3 nguồn theo ISO-8601 (40,576 dòng, 24 cột)
│   └── processed/                              # Dữ liệu chuẩn sạch phục vụ EDA & Modeling (SP1-T3)
│       └── clean_traffic_data.csv              # Dữ liệu đã khử ngoại lai & bù khuyết (40,576 dòng, 22 cột)
│
├── dataset/                                    # Dữ liệu gốc đối sánh (UCI Machine Learning Repository)
│   ├── Metro_Interstate_Traffic_Volume.csv
│   └── Metro_Interstate_Traffic_Volume_modified.csv
│
├── notebooks/                                  # Jupyter Notebooks thực nghiệm tương tác
│   ├── 01_data_merging.ipynb                   # Lab 1: Tích hợp dữ liệu đa nguồn
│   ├── 02_data_cleaning.ipynb                  # Lab 2: Tiền xử lý, lọc rác & bù khuyết
│   └── 03_exploratory_data_analysis.ipynb      # Lab 3: Khám phá & Trực quan hóa dữ liệu (EDA)
│
├── src/                                        # Mã nguồn Python tái sử dụng dạng module
│   ├── data_merge.py                           # Pipeline tích hợp dữ liệu đa nguồn
│   └── data_cleaning.py                        # Pipeline lọc rác, khử ngoại lai & bù khuyết
│
├── reports/                                    # Báo cáo phân tích và hình ảnh trực quan
│   ├── figures/                                # Các biểu đồ xuất ra từ quá trình EDA
│   └── exploratory_data_analysis_report.md     # Báo cáo phân tích & khám phá dữ liệu chuyên sâu (EDA)
│
├── data_integration_document.md                # Tài liệu kỹ thuật chi tiết tích hợp dữ liệu (SP1-T2)
├── data_preprocessing_document.md              # Tài liệu kỹ thuật chi tiết tiền xử lý & làm sạch (SP1-T3)
└── README.md                                   # Tổng quan dự án và hướng dẫn vận hành
```

---

## 🔄 3. Kiến trúc Đường ống Dữ liệu (Data Pipeline Architecture)

```mermaid
flowchart TD
    subgraph Sources["1. NGUỒN DỮ LIỆU THÔ (data/raw/)"]
        S1["traffic_data_raw.csv<br/>(Cảm biến ATR 301)"]
        S2["weather_data_raw.csv<br/>(Trạm thời tiết)"]
        S3["holiday_calendar_raw.csv<br/>(Lịch lễ liên bang)"]
    end

    subgraph Merge["2. TÍCH HỢP DỮ LIỆU (SP1-T2)"]
        M1["src/data_merge.py"]
        M2["- Chuẩn hóa thời gian ISO-8601 & DST<br/>- Khử trùng lặp 1-N dữ liệu thời tiết<br/>- Broadcast nhãn ngày lễ trọn 24h"]
        S1 & S2 & S3 --> M1 --> M2
        M2 --> I["data/interim/merged_traffic_data.csv"]
    end

    subgraph Clean["3. LÀM SẠCH & KHỬ RÁC (SP1-T3)"]
        C1["src/data_cleaning.py"]
        C2["- Loại bỏ cột thừa date_time_raw<br/>- Khử ngoại lai: temp=0K, rain=9831mm<br/>- Bù khuyết nội suy chuỗi thời gian"]
        I --> C1 --> C2
        C2 --> P["data/processed/clean_traffic_data.csv"]
    end

    subgraph Modeling["4. PHÂN TÍCH & MÔ HÌNH HÓA"]
        P --> EDA["notebooks/03_exploratory_data_analysis.ipynb<br/>(Phân tích chu kỳ, tương quan & trực quan hóa)"]
        EDA --> FE["Feature Engineering & Time-based Split"]
        FE --> ML["Model Training & Evaluation (Regression / LSTM)"]
    end
```

---

## 🚀 4. Hướng dẫn Vận hành & Cài đặt (Getting Started)

### 4.1. Cài đặt Môi trường
Khuyến nghị sử dụng Python 3.9+ trong môi trường ảo:

```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt trên Windows:
.\venv\Scripts\activate
# Hoặc trên Linux/macOS:
source venv/bin/activate

# Cài đặt các thư viện cần thiết
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
```

### 4.2. Chạy Đường ống Dữ liệu (Reproduction)

```bash
# Bước 1: Tích hợp dữ liệu từ 3 nguồn thô (tạo data/interim/merged_traffic_data.csv)
python src/data_merge.py

# Bước 2: Làm sạch, khử ngoại lai và bù khuyết (tạo data/processed/clean_traffic_data.csv)
python src/data_cleaning.py

# Bước 3: Khởi động Jupyter Notebook để khám phá dữ liệu (EDA)
jupyter notebook notebooks/03_exploratory_data_analysis.ipynb
```

---

## 📊 5. Tiến độ Dự án (Project Status)

- [x] **Sprint 1 - T1:** Khảo sát bài toán, từ điển dữ liệu (Data Dictionary) & đặc tả 13 thuộc tính.
- [x] **Sprint 1 - T2:** Tích hợp dữ liệu đa nguồn từ cảm biến, thời tiết và lịch lễ ([data_integration_document.md](file:///D:/lessonsatuniversity/DataScience/IT4930-KHDL/data_integration_document.md)).
- [x] **Sprint 1 - T3:** Lọc rác, khử ngoại lai cảm biến vật lý & bù khuyết chuỗi thời gian ([data_preprocessing_document.md](file:///D:/lessonsatuniversity/DataScience/IT4930-KHDL/data_preprocessing_document.md)).
- [x] **Sprint 2 - T1:** Khám phá & Trực quan hóa dữ liệu chuyên sâu (EDA - [notebooks/03_exploratory_data_analysis.ipynb](file:///D:/lessonsatuniversity/DataScience/IT4930-KHDL/notebooks/03_exploratory_data_analysis.ipynb) & [reports/exploratory_data_analysis_report.md](file:///D:/lessonsatuniversity/DataScience/IT4930-KHDL/reports/exploratory_data_analysis_report.md)).
- [ ] **Sprint 2 - T2:** Kỹ nghệ đặc trưng nâng cao (Lag Features, Cyclical Time, Rolling Window).
- [ ] **Sprint 3 - T1:** Huấn luyện mô hình hồi quy (Baseline, Random Forest, XGBoost/LightGBM).
- [ ] **Sprint 3 - T2:** Đánh giá, so sánh mô hình và đóng gói báo cáo tổng kết.
