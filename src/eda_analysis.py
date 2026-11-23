"""
Script thực hiện phân tích khám phá dữ liệu (EDA) chuyên sâu
và xuất biểu đồ trực quan vào thư mục reports/figures/
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Thiết lập phong cách hiển thị
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

FIGURES_DIR = 'reports/figures'
os.makedirs(FIGURES_DIR, exist_ok=True)

def load_data():
    df = pd.read_csv('data/processed/clean_traffic_data.csv')
    df['date_time_iso'] = pd.to_datetime(df['date_time_iso'])
    # Thêm độ C để trực quan hóa thân thiện
    df['temp_c'] = df['temp'] - 273.15
    return df

def plot_target_distribution(df):
    """1. Phân phối biến mục tiêu traffic_volume"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram & KDE
    sns.histplot(df['traffic_volume'], kde=True, ax=axes[0], color='#1f77b4', bins=40)
    axes[0].set_title('Phân phối Lưu lượng Giao thông (Histogram & KDE)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Lưu lượng xe (xe/giờ)', fontsize=11)
    axes[0].set_ylabel('Tần suất (Số giờ)', fontsize=11)
    
    mean_val = df['traffic_volume'].mean()
    median_val = df['traffic_volume'].median()
    axes[0].axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.0f}')
    axes[0].axvline(median_val, color='green', linestyle=':', label=f'Median: {median_val:.0f}')
    axes[0].legend()

    # Boxplot
    sns.boxplot(x=df['traffic_volume'], ax=axes[1], color='#aec7e8')
    axes[1].set_title('Biểu đồ Hộp Lưu lượng Giao thông (Boxplot)', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Lưu lượng xe (xe/giờ)', fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '01_traffic_volume_distribution.png'), dpi=300)
    plt.close()
    print("-> Đã xuất: 01_traffic_volume_distribution.png")

def plot_hourly_and_day_patterns(df):
    """2. Chu kỳ theo giờ trong ngày & so sánh Ngày thường vs Cuối tuần"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Pattern theo 24 giờ phân tách Weekday, Weekend, Holiday
    hourly_daytype = df.groupby(['hour', 'day_type'])['traffic_volume'].mean().reset_index()
    sns.lineplot(data=hourly_daytype, x='hour', y='traffic_volume', hue='day_type', marker='o', ax=axes[0], 
                 palette={'Weekday': '#1f77b4', 'Weekend': '#ff7f0e', 'Holiday': '#2ca02c'}, linewidth=2.5)
    axes[0].set_title('Lưu lượng trung bình theo 24 Giờ: Weekday vs Weekend vs Holiday', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Giờ trong ngày (0 - 23h)', fontsize=11)
    axes[0].set_ylabel('Lưu lượng xe trung bình (xe/giờ)', fontsize=11)
    axes[0].set_xticks(range(0, 24))
    axes[0].grid(True, linestyle='--', alpha=0.6)

    # Boxplot theo 7 ngày trong tuần
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    sns.boxplot(data=df, x='day_of_week', y='traffic_volume', order=day_order, ax=axes[1], hue='day_of_week', palette='Blues_r', legend=False)
    axes[1].set_title('Phân phối Lưu lượng theo Từng Ngày trong Tuần', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Ngày trong tuần', fontsize=11)
    axes[1].set_ylabel('Lưu lượng xe (xe/giờ)', fontsize=11)
    axes[1].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '02_hourly_weekday_weekend_patterns.png'), dpi=300)
    plt.close()
    print("-> Đã xuất: 02_hourly_weekday_weekend_patterns.png")

def plot_monthly_and_yearly_trends(df):
    """3. Xu hướng theo Tháng và Chuỗi thời gian các năm"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Monthly pattern
    monthly_avg = df.groupby('month')['traffic_volume'].mean().reset_index()
    sns.barplot(data=monthly_avg, x='month', y='traffic_volume', ax=axes[0], hue='month', palette='viridis', legend=False)
    axes[0].set_title('Lưu lượng xe trung bình theo Tháng trong năm (1 - 12)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Tháng', fontsize=11)
    axes[0].set_ylabel('Lưu lượng xe trung bình (xe/giờ)', fontsize=11)
    axes[0].set_ylim(2500, 3600)

    # Yearly time-series (resampled daily)
    daily_traffic = df.set_index('date_time_iso')['traffic_volume'].resample('D').mean()
    axes[1].plot(daily_traffic.index, daily_traffic.values, color='#2ca02c', alpha=0.7, linewidth=0.9)
    axes[1].plot(daily_traffic.rolling(window=30).mean().index, daily_traffic.rolling(window=30).mean().values, color='#d62728', linewidth=2, label='Đường xu hướng (MA-30 ngày)')
    axes[1].set_title('Xu hướng Chuỗi thời gian Lưu lượng xe Trung bình Ngày (2012 - 2018)', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Thời gian', fontsize=11)
    axes[1].set_ylabel('Lưu lượng xe trung bình (xe/ngày)', fontsize=11)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '03_monthly_yearly_trends.png'), dpi=300)
    plt.close()
    print("-> Đã xuất: 03_monthly_yearly_trends.png")

def plot_holiday_impact(df):
    """4. Tác động của Ngày lễ"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # So sánh Ngày lễ vs Ngày thường
    sns.barplot(data=df, x='is_holiday', y='traffic_volume', ax=axes[0], hue='is_holiday', palette=['#4c72b0', '#c44e52'], legend=False)
    axes[0].set_title('So sánh Lưu lượng Trung bình: Ngày thường (0) vs Ngày lễ (1)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Trạng thái Ngày lễ (0: Không, 1: Có)', fontsize=11)
    axes[0].set_ylabel('Lưu lượng xe trung bình (xe/giờ)', fontsize=11)

    # Phân tích các ngày lễ cụ thể
    holidays_df = df[df['is_holiday'] == 1]
    holiday_avg = holidays_df.groupby('holiday_name')['traffic_volume'].mean().sort_values(ascending=False).reset_index()
    sns.barplot(data=holiday_avg, x='traffic_volume', y='holiday_name', ax=axes[1], hue='holiday_name', palette='mako', legend=False)
    axes[1].set_title('Lưu lượng xe Trung bình theo Từng Ngày Lễ', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Lưu lượng xe trung bình (xe/giờ)', fontsize=11)
    axes[1].set_ylabel('Tên ngày lễ', fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '04_holiday_impact.png'), dpi=300)
    plt.close()
    print("-> Đã xuất: 04_holiday_impact.png")

def plot_weather_impact(df):
    """5. Tác động của Điều kiện Thời tiết"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Weather main categories
    weather_avg = df.groupby('weather_main')['traffic_volume'].agg(['mean', 'count']).sort_values('mean', ascending=False).reset_index()
    sns.barplot(data=weather_avg, x='mean', y='weather_main', ax=axes[0], hue='weather_main', palette='Spectral', legend=False)
    axes[0].set_title('Lưu lượng xe theo Nhóm Điều kiện Thời tiết chính (weather_main)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Lưu lượng xe trung bình (xe/giờ)', fontsize=11)
    axes[0].set_ylabel('Điều kiện thời tiết', fontsize=11)

    # Scatter / Bin nhiệt độ vs lưu lượng
    df['temp_bin'] = pd.cut(df['temp_c'], bins=[-40, -10, 0, 10, 20, 30, 45], labels=['< -10°C', '-10 đến 0°C', '0 đến 10°C', '10 đến 20°C', '20 đến 30°C', '> 30°C'])
    temp_grouped = df.groupby('temp_bin', observed=True)['traffic_volume'].mean().reset_index()
    sns.barplot(data=temp_grouped, x='temp_bin', y='traffic_volume', ax=axes[1], hue='temp_bin', palette='coolwarm', legend=False)
    axes[1].set_title('Tác động của Khoảng Nhiệt độ (°C) tới Lưu lượng xe', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Khoảng Nhiệt độ (°C)', fontsize=11)
    axes[1].set_ylabel('Lưu lượng xe trung bình (xe/giờ)', fontsize=11)
    axes[1].tick_params(axis='x', rotation=20)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '05_weather_impact.png'), dpi=300)
    plt.close()
    print("-> Đã xuất: 05_weather_impact.png")

def plot_correlation_matrix(df):
    """6. Ma trận tương quan giữa các biến số"""
    num_cols = ['traffic_volume', 'temp_c', 'rain_1h', 'snow_1h', 'clouds_all', 'fog_mm', 'wind_speed_ms', 'flood_mm', 'hour', 'month', 'is_holiday']
    corr = df[num_cols].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5, cbar_kws={'label': 'Pearson Correlation'})
    plt.title('Ma trận Tương quan Tuyến tính Pearson (Correlation Heatmap)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '06_correlation_matrix.png'), dpi=300)
    plt.close()
    print("-> Đã xuất: 06_correlation_matrix.png")

if __name__ == '__main__':
    print("=== BẮT ĐẦU CHẠY PIPELINE PHÂN TÍCH EDA ===")
    df = load_data()
    print(f"-> Đã nạp thành công {len(df):,} bản ghi từ data/processed/clean_traffic_data.csv")
    plot_target_distribution(df)
    plot_hourly_and_day_patterns(df)
    plot_monthly_and_yearly_trends(df)
    plot_holiday_impact(df)
    plot_weather_impact(df)
    plot_correlation_matrix(df)
    print("=== HOÀN THÀNH TOÀN BỘ EDA VÀ XUẤT BIỂU ĐỒ VÀO reports/figures/ ===")
