from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error


SOURCE = Path(__file__).resolve().parent / "cleaned_unemployment_th.csv"
COLUMNS = [
    "year", "quarter", "region", "area", "sex", "age_group", "value", "unit",
    "source", "year_ad", "q_num", "period_label",
]
NATIONAL = "ทั่วราชอาณาจักร"
TOTAL = "รวม"
SEXES = ["ชาย", "หญิง"]
AGES = [
    "15-19 ปี", "20-24 ปี", "25-29 ปี", "30-34 ปี", "35-39 ปี", "40-49 ปี",
    "50-59 ปี", "60 ปีขึ้นไป",
]
NAVY = "#132C50"
BLUE = "#2468B5"
TEAL = "#07867A"
RATE = "อัตราการว่างงาน (%)"


def period_label(quarter_index):
    return f"{quarter_index // 4}-Q{quarter_index % 4 + 1}"


@st.cache_data
def load_data(path, modified_ns):
    # The modification time invalidates the cache when a new extract is supplied.
    raw = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(COLUMNS) - set(raw.columns)
    if missing or raw.empty:
        raise ValueError(f"ไม่พบคอลัมน์ {', '.join(sorted(missing))}" if missing else "ไฟล์ CSV ไม่มีข้อมูล")

    data = raw[COLUMNS].copy()
    for column in ["year", "year_ad", "q_num", "value"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in ["quarter", "region", "area", "sex", "age_group", "unit", "source", "period_label"]:
        data[column] = data[column].astype("string").str.strip()

    if data.isna().any().any() or not data["value"].between(0, 100).all():
        raise ValueError("พบข้อมูลว่างหรืออัตราการว่างงานนอกช่วง 0–100%")
    if not (data["year"].mod(1).eq(0) & data["year_ad"].eq(data["year"] - 543)
            & data["q_num"].isin([1, 2, 3, 4]) & data["unit"].eq("ร้อยละ")).all():
        raise ValueError("พบปี ไตรมาส หรือหน่วยที่ไม่ถูกต้อง")
    data[["year", "year_ad", "q_num"]] = data[["year", "year_ad", "q_num"]].astype(int)
    expected_labels = data["year"].astype(str) + "-Q" + data["q_num"].astype(str)
    expected_quarters = "ไตรมาส " + data["q_num"].astype(str)
    if not (data["period_label"].eq(expected_labels) & data["quarter"].eq(expected_quarters)).all():
        raise ValueError("ป้ายกำกับปีหรือไตรมาสไม่ตรงกับเลขไตรมาส")
    if data.duplicated(["year", "q_num", "region", "area", "sex", "age_group"]).any():
        raise ValueError("พบข้อมูลซ้ำในไตรมาสและกลุ่มเดียวกัน")
    data["time_idx"] = data["year"] * 4 + data["q_num"] - 1
    return data.sort_values("time_idx", kind="stable")


def forecast(series):
    if len(series) < 5:
        return None

    start = series["time_idx"].iloc[0]
    time = (series["time_idx"].to_numpy() - start).reshape(-1, 1)
    values = series["value"].to_numpy()
    split = len(series) * 4 // 5
    evaluation = LinearRegression().fit(time[:split], values[:split])
    actual = values[split:]
    predicted = evaluation.predict(time[split:])
    nonzero = actual != 0
    mape = mean_absolute_percentage_error(actual[nonzero], predicted[nonzero]) * 100 if nonzero.any() else None

    model = LinearRegression().fit(time, values)
    historical = np.arange(time[-1, 0] + 1)
    ahead = np.arange(historical[-1] + 1, historical[-1] + 5)
    future = pd.DataFrame({
        "time_idx": ahead + start,
        "period_label": [period_label(i + start) for i in ahead],
        "value": model.predict(ahead.reshape(-1, 1)),
    })
    return {
        "start": start, "split": split, "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)), "mape": mape,
        "zero_count": int((~nonzero).sum()), "history": historical + start,
        "trend": model.predict(historical.reshape(-1, 1)), "future": future,
    }


def chart(fig, height=400, *, card_key, **layout):
    fig.update_layout(
        template="plotly_white", height=height, font_color=NAVY,
        font_family="Sarabun, Tahoma, sans-serif",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=20, t=22, b=26),
        legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom", title_text=""),
    )
    fig.update_xaxes(gridcolor="#e7edf5", zerolinecolor="#dbe4ef")
    fig.update_yaxes(gridcolor="#e7edf5", zerolinecolor="#dbe4ef")
    fig.update_layout(**layout)
    with st.container(border=True, key=f"chart-card-{card_key}"):
        st.plotly_chart(fig, use_container_width=True,
                        config={"displaylogo": False, "scrollZoom": False})


def quarter_axis(fig, start, end):
    ticks = np.linspace(start, end, min(end - start + 1, 9), dtype=int)
    fig.update_xaxes(title="ปี พ.ศ. และไตรมาส", tickmode="array", tickvals=ticks,
                     ticktext=[period_label(i) for i in ticks], tickangle=-35)
    fig.update_yaxes(title=RATE, ticksuffix="%", rangemode="tozero")


def time_trace(index, values, name, color, dash="solid", mode="lines+markers"):
    return go.Scatter(
        x=index, y=values, text=[period_label(i) for i in index], name=name, mode=mode,
        line=dict(color=color, width=2.5, dash=dash), marker=dict(color=color, size=6),
        hovertemplate="%{text}<br>%{y:.3~f}%<extra>%{fullData.name}</extra>",
    )


def trend_chart(series):
    st.subheader("แนวโน้มรายไตรมาส")
    if series.empty:
        st.info("ไม่มีข้อมูลภาพรวมทุกช่วงอายุสำหรับตัวกรองนี้")
        return
    start, end = series["time_idx"].iloc[[0, -1]]
    quarters = np.arange(start, end + 1)
    values = series.set_index("time_idx")["value"].reindex(quarters)
    fig = go.Figure(time_trace(quarters, values, "อัตราการว่างงาน", BLUE))
    for label, row, color, symbol in [
        ("สูงสุด", series.loc[series["value"].idxmax()], "#CC334A", "triangle-up"),
        ("ต่ำสุด", series.loc[series["value"].idxmin()], TEAL, "triangle-down"),
    ]:
        fig.add_trace(go.Scatter(
            x=[row["time_idx"]], y=[row["value"]], text=[row["period_label"]],
            mode="markers", name=label, marker=dict(color=color, size=14, symbol=symbol),
            hovertemplate="%{text}<br>%{y:.2f}%<extra>%{fullData.name}</extra>",
        ))
    quarter_axis(fig, start, end)
    chart(fig, card_key="trend")


def gender_chart(rows):
    st.subheader("เปรียบเทียบชายและหญิงรายปี")
    st.caption("ใช้ปี ภูมิภาค และเขตที่เลือก รวมทุกช่วงอายุ และแสดงทั้งสองเพศเสมอ")
    if rows.empty:
        st.info("ไม่มีข้อมูลชายหรือหญิงสำหรับตัวกรองนี้")
        return
    counts = rows.groupby(["year", "sex"])["value"].agg(Rate="mean", Quarters="size").reset_index()
    fig = go.Figure()
    for sex, color in zip(SEXES, [BLUE, "#73B8DE"]):
        group = counts[counts["sex"].eq(sex)]
        fig.add_trace(go.Bar(
            x=group["year"].astype(str), y=group["Rate"], name=sex, marker_color=color,
            customdata=group["Quarters"],
            hovertemplate="%{x}<br>%{y:.2f}% จาก %{customdata} ไตรมาส<extra>%{fullData.name}</extra>",
        ))
    fig.update_layout(barmode="group", xaxis_title="ปี พ.ศ.", yaxis_title=RATE)
    fig.update_xaxes(type="category", categoryorder="category ascending", tickangle=-35)
    fig.update_yaxes(ticksuffix="%")
    chart(fig, card_key="gender")


def age_chart(rows):
    st.subheader("อัตราเฉลี่ยตามช่วงอายุ")
    st.caption("ใช้ตัวกรองทั้งหมด ตัวเลขเป็นค่าเฉลี่ยของไตรมาสที่มีข้อมูลในแต่ละช่วงอายุ")
    if rows.empty:
        st.info("ไม่มีข้อมูลแยกช่วงอายุสำหรับตัวกรองนี้")
        return
    stats = rows.groupby("age_group")["value"].agg(Rate="mean", Quarters="size").reindex(AGES).dropna()
    fig = go.Figure(go.Bar(
        x=stats["Rate"], y=stats.index, orientation="h", marker_color=BLUE,
        text=[f"{rate:.2f}%" for rate in stats["Rate"]], textposition="outside", cliponaxis=False,
        customdata=stats["Quarters"],
        hovertemplate="%{y}<br>%{x:.2f}% จาก %{customdata:.0f} ไตรมาส<extra></extra>",
    ))
    fig.update_layout(showlegend=False, xaxis_title=RATE)
    fig.update_xaxes(ticksuffix="%", range=[0, max(1, stats["Rate"].max() * 1.25)])
    fig.update_yaxes(categoryorder="array", categoryarray=AGES, autorange="reversed")
    chart(fig, card_key="age")


def region_heatmap(rows, regions, years):
    st.subheader("อัตราการว่างงานรายปีตามภูมิภาค")
    st.caption("แสดงภูมิภาคทั้งหมดโดยใช้ปี เขต และเพศที่เลือก รวมทุกช่วงอายุ ช่องว่างคือไม่มีข้อมูล")
    if rows.empty:
        st.info("ไม่มีข้อมูลรายภูมิภาคสำหรับตัวกรองนี้")
        return
    average = rows.pivot_table(index="region", columns="year", values="value", aggfunc="mean")
    average = average.reindex(index=regions, columns=years)
    average.columns = average.columns.astype(str)
    fig = px.imshow(average, color_continuous_scale="YlOrRd", text_auto=".2f",
                    aspect="auto", labels={"x": "ปี พ.ศ.", "y": "ภูมิภาค", "color": "%"})
    fig.update_traces(hoverongaps=False, hovertemplate="%{y} · %{x}<br>%{z:.2f}%<extra></extra>")
    fig.update_xaxes(type="category", tickangle=-35)
    chart(fig, 430, card_key="region")


def forecast_section(series, result):
    st.markdown("""
    <style>
    .forecast-callout {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 20px;
        color: #334155;
    }
    .forecast-callout p {margin: 0;}
    .forecast-callout .forecast-model {color: #1e3a8a; font-weight: 700;}
    .forecast-callout .forecast-split {margin-top: 8px;}
    .st-key-forecast-metrics [data-testid="stColumn"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, .05);
    }
    .st-key-forecast-metrics [data-testid="stMetricValue"] {
        font-size: clamp(1.25rem, 2.15vw, 1.75rem);
    }
    .st-key-forecast-metrics .forecast-metric-note {font-size: 13px; color: #166534; margin: 0;}
    .st-key-forecast-metrics .forecast-metric-note--relative {color: #92400e;}
    </style>
    """, unsafe_allow_html=True)
    st.subheader("พยากรณ์อัตราการว่างงาน 4 ไตรมาส")
    split_description = ""
    if result is not None:
        split = result["split"]
        held_out = series.iloc[split:]
        first, last = held_out["period_label"].iloc[[0, -1]]
        split_description = (
            '<p class="forecast-split">📊 <strong>การแบ่งข้อมูลแบบอนุกรมเวลา '
            '(Chronological Split 80/20)</strong> • '
            f'ชุดฝึกสอน (Train Set): {split} ไตรมาส • '
            f'ชุดทดสอบ (Test Set): {len(held_out)} ไตรมาส ({first} ถึง {last})</p>'
        )
    st.markdown(f"""
    <div class="forecast-callout">
        <p class="forecast-model">ℹ️ โมเดลพยากรณ์: Linear Regression</p>
        <p>ใช้ลำดับไตรมาสตามปฏิทินของข้อมูลที่เลือก • รวมทุกช่วงอายุ</p>
        {split_description}
    </div>
    """, unsafe_allow_html=True)
    if result is None:
        st.info("ต้องมีข้อมูลอย่างน้อย 5 ไตรมาสเพื่อแบ่งชุดฝึกและชุดทดสอบ")
        return

    with st.container(key="forecast-metrics"):
        mae, rmse, mape = st.columns(3)
        mae.metric("MAE", f"{result['mae']:.4f} pp")
        mae.markdown('<p class="forecast-metric-note">↓ คลาดเคลื่อนเฉลี่ย (จุดเปอร์เซ็นต์)</p>',
                     unsafe_allow_html=True)
        rmse.metric("RMSE", f"{result['rmse']:.4f} pp")
        rmse.markdown('<p class="forecast-metric-note">↓ ให้น้ำหนักกับข้อผิดพลาดสูง (จุดเปอร์เซ็นต์)</p>',
                      unsafe_allow_html=True)
        error = result["mape"]
        mape.metric("MAPE", "—" if error is None else f"{error:.2f}%")
        mape.markdown('<p class="forecast-metric-note forecast-metric-note--relative">'
                      'ความคลาดเคลื่อนเฉลี่ยเทียบค่าจริง (%)</p>', unsafe_allow_html=True)
    if result["zero_count"]:
        st.caption(f"MAPE เว้น {result['zero_count']} ไตรมาสที่ค่าจริงเป็น 0 เพราะคำนวณร้อยละความคลาดเคลื่อนไม่ได้")

    future = result["future"]
    history = result["history"]
    values = series.set_index("time_idx")["value"].reindex(history)
    forecast_values = future["value"]
    forecast_trace = time_trace(
        future["time_idx"], forecast_values, "ค่าพยากรณ์", TEAL, "dash", "lines+markers+text"
    )
    forecast_trace.update(
        text=[f"{v:.2f}%" for v in forecast_values],
        textposition=["top center", "bottom center", "top center", "bottom center"],
        textfont=dict(size=11, color="#0f766e"),
        customdata=future["period_label"],
        hovertemplate="%{customdata}<br>%{y:.3~f}%<extra>%{fullData.name}</extra>",
    )
    fig = go.Figure([
        time_trace(history, values, "ข้อมูลจริง", NAVY),
        time_trace(history, result["trend"], "แนวโน้มในอดีต", "#8797AA", "dot", "lines"),
        forecast_trace,
    ])
    fig.add_vline(x=history[-1] + .5, line_dash="dot", line_color="#9FAFC1")
    end = future["time_idx"].iloc[-1]
    quarter_axis(fig, history[0], end)
    fig.update_xaxes(range=[history[0] - .75, end + 1.5])
    chart(
        fig, 420, card_key="forecast",
        margin=dict(t=60, b=40, l=40, r=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    )
    st.dataframe(future[["period_label", "value"]], hide_index=True, width="stretch", column_config={
        "period_label": "ไตรมาส (พ.ศ.)",
        "value": st.column_config.NumberColumn("ค่าพยากรณ์ (%)", format="%.4f%%"),
    })
    st.caption("หลังประเมินแล้ว ฝึกโมเดลใหม่ด้วยข้อมูลที่เลือกทั้งหมดเพื่อแสดงเส้นแนวโน้มและพยากรณ์ "
               "ผลเป็นค่าประมาณจากแนวโน้มเชิงเส้นนับจากไตรมาสสุดท้ายของชุดที่เลือก")


def dashboard():
    st.set_page_config(page_title="Thailand Unemployment Rate Analysis", layout="wide")
    st.markdown("""
    <style>
    .block-container {max-width: 1320px; padding-top: 3.5rem; padding-bottom: 3rem;}
    .hero {
        background: linear-gradient(135deg, #0f172a, #1d4ed8);
        padding: clamp(1.4rem, 4vw, 3rem);
        border-radius: 14px;
        box-shadow: 0 10px 24px rgba(15, 23, 42, .14);
    }
    .hero h1 {color: #fff; font-size: clamp(1.6rem, 3.4vw, 2.8rem); margin: 0; padding: 0;}
    .hero p {color: #fff; margin: .65rem 0 0; font-size: clamp(.9rem, 1.4vw, 1.05rem);}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color: #cbd5e1;}
    [data-testid="stSidebar"] input::placeholder {color: #cbd5e1; opacity: 1;}
    .st-key-overview-kpis [data-testid="stColumn"] {
        background: #fff;
        padding: 1rem 1.1rem;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, .06);
    }
    .st-key-overview-kpis [data-testid="stMetricValue"] {font-size: clamp(1.4rem, 2.6vw, 2rem);}
    [data-testid="stMetricLabel"] p {white-space: normal; line-height: 1.25;}
    [class*="st-key-chart-card-"] {
        background: #fff;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, .05);
    }
    @media (max-width: 640px) {
        .st-key-overview-kpis [data-testid="stHorizontalBlock"] {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: .65rem;
        }
        .st-key-overview-kpis [data-testid="stColumn"] {width: 100%; min-width: 0; padding: .7rem;}
    }
    </style>
    """, unsafe_allow_html=True)

    try:
        data = load_data(SOURCE, SOURCE.stat().st_mtime_ns)
    except (OSError, ValueError) as error:
        st.error(f"อ่าน {SOURCE.name} ไม่สำเร็จ · {error}")
        st.stop()

    start, end = int(data["year"].min()), int(data["year"].max())
    coverage = f"{data['period_label'].iloc[0]} ถึง {data['period_label'].iloc[-1]}"
    st.markdown(f"""
    <header class="hero">
      <h1>การวิเคราะห์อัตราการว่างงานในประเทศไทย</h1>
      <p>Thailand Unemployment Rate Analysis · {coverage}</p>
    </header>
    """, unsafe_allow_html=True)

    regions = [NATIONAL, *[r for r in data["region"].unique() if r != NATIONAL]]
    with st.sidebar:
        st.header("ตัวกรองข้อมูล")
        year_range = st.slider("ช่วงปี พ.ศ.", start, end, (start, end))
        selected_years = st.multiselect(
            "🔍 ค้นหา / เจาะจงปี พ.ศ. (ไม่บังคับ)",
            sorted(data["year"].unique().tolist(), reverse=True),
            placeholder="พิมพ์ตัวเลขปี เช่น 2564, 2568...",
        )
        region = st.selectbox("ภูมิภาค", regions)
        area = st.selectbox("เขต", [TOTAL, "เขตเทศบาล", "นอกเขตเทศบาล"])
        sex = st.radio("เพศ", [TOTAL, *SEXES], horizontal=True)
        st.divider()
        st.caption("แหล่งข้อมูล สำนักงานสถิติแห่งชาติ")
        st.caption(SOURCE.name)

    years = sorted(selected_years) if selected_years else list(range(year_range[0], year_range[1] + 1))
    scoped = data[data["year"].isin(years) & data["area"].eq(area)]
    regional = scoped[scoped["region"].eq(region)]
    overview = regional[regional["sex"].eq(sex) & regional["age_group"].eq(TOTAL)]
    result = forecast(overview)

    st.header("ภาพรวม")
    st.caption(f"{region} · เขต {area} · เพศ {sex} · รวมทุกช่วงอายุ · {len(overview)} ไตรมาส")
    with st.container(key="overview-kpis"):
        mean, maximum, minimum, next_quarter = st.columns(4)
        if overview.empty:
            for col, label in zip([mean, maximum, minimum],
                                  ["อัตราเฉลี่ย", "อัตราสูงสุด", "อัตราต่ำสุด"]):
                col.metric(label, "—")
        else:
            peak = overview.loc[overview["value"].idxmax()]
            low = overview.loc[overview["value"].idxmin()]
            mean.metric("อัตราเฉลี่ย", f"{overview['value'].mean():.2f}%")
            maximum.metric("อัตราสูงสุด", f"{peak['value']:.2f}%", help=peak["period_label"])
            maximum.caption(peak["period_label"])
            minimum.metric("อัตราต่ำสุด", f"{low['value']:.2f}%", help=low["period_label"])
            minimum.caption(low["period_label"])
        if result is None:
            next_quarter.metric("พยากรณ์ไตรมาสถัดไป", "—")
        else:
            upcoming = result["future"].iloc[0]
            next_quarter.metric("พยากรณ์ไตรมาสถัดไป", f"{upcoming['value']:.4f}%")
            next_quarter.caption(upcoming["period_label"])

    analysis, forecasts, table = st.tabs(["กราฟวิเคราะห์", "พยากรณ์", "ตารางข้อมูล"])
    with analysis:
        trend_chart(overview)
        gender_chart(regional[regional["sex"].isin(SEXES) & regional["age_group"].eq(TOTAL)])
        age_chart(regional[regional["sex"].eq(sex) & regional["age_group"].isin(AGES)])
        region_heatmap(scoped[scoped["region"].ne(NATIONAL) & scoped["sex"].eq(sex)
                              & scoped["age_group"].eq(TOTAL)], regions[1:], years)
        st.caption("ค่าเฉลี่ยรายปีให้น้ำหนักแต่ละไตรมาสเท่ากัน ปีล่าสุดหรือบางกลุ่มอาจมีข้อมูลไม่ครบ 4 ไตรมาส")
    with forecasts:
        forecast_section(overview, result)
    with table:
        st.subheader("ตารางข้อมูลตามตัวกรอง")
        st.caption("รวมทุกช่วงอายุ · ชุดเดียวกับกราฟแนวโน้มรายไตรมาส")
        filtered = overview[COLUMNS]
        st.dataframe(filtered, hide_index=True, width="stretch", column_config={
            "value": st.column_config.NumberColumn(RATE, format="%.2f%%"),
        })
        st.download_button("Download CSV", filtered.to_csv(index=False).encode("utf-8-sig"),
                           file_name="unemployment_filtered.csv", mime="text/csv", disabled=filtered.empty)


if __name__ == "__main__":
    dashboard()
