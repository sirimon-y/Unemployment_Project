from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "cleaned_unemployment.csv"
RATES = ["Total", "Male", "Female"]
COLUMNS = ["Year", "Quarter", *RATES]
EXPECTED = pd.period_range("2019Q1", "2024Q4", freq="Q")


def load_data(path=SOURCE):
    raw = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"ไม่พบคอลัมน์ {', '.join(sorted(missing))}")

    warnings = []
    data = raw[COLUMNS].apply(pd.to_numeric, errors="coerce")
    nulls = int(raw[COLUMNS].isna().sum().sum())
    duplicates = int(data.duplicated().sum())
    if nulls or duplicates:
        warnings.append(f"ไฟล์ต้นฉบับมีช่องว่าง {nulls} ช่อง และแถวซ้ำ {duplicates} แถว")

    valid = data["Year"].isin(EXPECTED.year) & data["Quarter"].isin([1, 2, 3, 4])
    valid &= (data[RATES].ge(0) & data[RATES].le(100)).all(axis=1)
    if (~valid).any():
        warnings.append(f"ตัดออก {(~valid).sum()} แถวที่ปี ไตรมาส หรืออัตราว่างงานขาดหายหรือไม่ถูกต้อง")
    data = data.loc[valid].drop_duplicates().copy()
    if data.duplicated(["Year", "Quarter"]).any():
        raise ValueError("พบหลายค่าที่ขัดแย้งกันในไตรมาสเดียวกัน โปรดตรวจสอบ CSV")
    if data.empty:
        raise ValueError("ไม่พบข้อมูลอัตราการว่างงานรายไตรมาสที่ใช้ได้")

    data[["Year", "Quarter"]] = data[["Year", "Quarter"]].astype(int)
    data = data.sort_values(["Year", "Quarter"]).reset_index(drop=True)
    periods = pd.PeriodIndex.from_fields(year=data["Year"], quarter=data["Quarter"], freq="Q")
    data["Date"] = periods.to_timestamp()
    data["Period"] = periods.strftime("%Y Q%q")
    absent = EXPECTED.difference(periods)
    if len(absent):
        warnings.append(f"ไตรมาสที่ไม่มีข้อมูลใช้ได้ {', '.join(absent.strftime('%Y Q%q'))}")
    for rate in RATES:
        low, high = data[rate].quantile([.25, .75])
        iqr = high - low
        unusual = data.loc[(data[rate] < low - 1.5 * iqr) | (data[rate] > high + 1.5 * iqr), "Period"]
        if len(unusual):
            warnings.append(f"{rate} มีค่านอกเกณฑ์ IQR ใน {', '.join(unusual)} โดยเก็บค่าต้นฉบับไว้")
    return data, warnings


def forecast(data):
    periods = data["Date"].dt.to_period("Q")
    expected = pd.period_range(periods.iloc[0], periods.iloc[-1], freq="Q")
    if len(data) < 6 or not pd.PeriodIndex(periods).equals(expected):
        raise ValueError("การพยากรณ์ต้องใช้ข้อมูลรายไตรมาสต่อเนื่องอย่างน้อย 6 ไตรมาส")

    time = np.arange(len(data)).reshape(-1, 1)
    target = data["Total"].to_numpy()
    evaluation = LinearRegression().fit(time[:-4], target[:-4])
    predicted = evaluation.predict(time[-4:])
    mae = mean_absolute_error(target[-4:], predicted)
    rmse = np.sqrt(mean_squared_error(target[-4:], predicted))

    final = LinearRegression().fit(time, target)
    future = pd.period_range(periods.iloc[-1] + 1, periods=4, freq="Q")
    future_table = pd.DataFrame({
        "Period": future.strftime("%Y Q%q"),
        "Date": future.to_timestamp(),
        "Forecast Rate": final.predict(np.arange(len(data), len(data) + 4).reshape(-1, 1)),
    })
    return mae, rmse, predicted, future_table
