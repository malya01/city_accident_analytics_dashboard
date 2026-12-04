"""City Traffic Accident Analysis & Safety Dashboard.

Run:  python accident_analysis.py [path_to_csv]
Workflow: load -> clean -> EDA -> charts -> map -> dashboard
"""
import sys
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from folium.plugins import HeatMap
from plotly.subplots import make_subplots

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/accidents_raw.csv")
CLEAN = Path("data/processed/accidents_clean.csv")
OUT = Path("outputs")
CH = OUT / "charts"
CH.mkdir(parents=True, exist_ok=True)
CLEAN.parent.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

SEV_ORDER = ["Minor", "Major", "Fatal"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------- 1. CLEAN
def load_and_clean(path):
    df = pd.read_csv(path)
    print(f"Raw rows: {len(df)}")
    print("Missing values:\n", df.isna().sum()[lambda s: s > 0].to_string(), "\n")

    df = df.drop_duplicates(subset="Accident_ID")

    # fix inconsistent text
    for c in ["Area", "Severity", "Weather", "Road_Condition"]:
        df[c] = df[c].str.strip().str.title()
    df["Weather"] = df["Weather"].replace({"Rainy": "Rain", "Foggy": "Fog"})

    # invalid values -> NaN
    df.loc[df["Traffic_Volume"] <= 0, "Traffic_Volume"] = pd.NA
    df.loc[(df["Latitude"] == 0) | (df["Longitude"] == 0), ["Latitude", "Longitude"]] = pd.NA

    # fill missing: categorical -> mode, numeric -> median (per area for traffic)
    for c in ["Weather", "Road_Condition"]:
        df[c] = df[c].fillna(df[c].mode()[0])
    df["Traffic_Volume"] = df["Traffic_Volume"].fillna(df.groupby("Area")["Traffic_Volume"].transform("median"))
    df["Vehicles_Involved"] = df["Vehicles_Involved"].fillna(df["Vehicles_Involved"].median()).astype(int)
    for c in ["Latitude", "Longitude"]:
        df[c] = df[c].fillna(df.groupby("Area")[c].transform("median"))

    # feature engineering
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    df["Hour"] = df["Time"].str[:2].astype(int)
    df["Day"] = df["Date"].dt.day_name()
    df["Month"] = df["Date"].dt.month_name()
    df["Month_Num"] = df["Date"].dt.month
    df["Severity"] = pd.Categorical(df["Severity"], SEV_ORDER, ordered=True)
    df["Severity_Score"] = df["Severity"].cat.codes + 1  # 1=Minor 2=Major 3=Fatal

    df.to_csv(CLEAN, index=False)
    print(f"Clean rows: {len(df)}  -> saved {CLEAN}\n")
    return df


# ---------------------------------------------------------------- 2. EDA
def eda(df):
    print("=== DESCRIPTIVE STATS ===")
    print(df[["Traffic_Volume", "Vehicles_Involved", "Casualties"]].describe().round(1).to_string())
    print("\nSeverity share (%):\n", (df["Severity"].value_counts(normalize=True) * 100).round(1).to_string())
    print("\nTop 5 accident areas:\n", df["Area"].value_counts().head(5).to_string())
    print("\nPeak hours:", df["Hour"].value_counts().head(3).index.tolist())
    corr = df[["Traffic_Volume", "Severity_Score", "Casualties", "Vehicles_Involved", "Hour"]].corr()
    return corr


# ---------------------------------------------------------------- 3. CHARTS
def save(fig, name):
    fig.tight_layout()
    fig.savefig(CH / name, dpi=130)
    plt.close(fig)


def make_charts(df, corr):
    # severity pie
    fig, ax = plt.subplots(figsize=(5, 5))
    df["Severity"].value_counts().reindex(SEV_ORDER).plot.pie(
        autopct="%1.1f%%", colors=["#6baed6", "#fd8d3c", "#d7301f"], ax=ax, ylabel="")
    ax.set_title("Accident Severity Distribution")
    save(fig, "01_severity_pie.png")

    # accidents by hour (line) split by severity
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.lineplot(data=df.groupby(["Hour", "Severity"], observed=True).size().reset_index(name="n"),
                 x="Hour", y="n", hue="Severity", marker="o", ax=ax)
    ax.set(title="Accidents by Hour of Day", ylabel="Accidents", xticks=range(0, 24))
    save(fig, "02_by_hour.png")

    # by day of week (bar)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(data=df, x="Day", order=DAY_ORDER, color="#3182bd", ax=ax)
    ax.set(title="Accidents by Day of Week", ylabel="Accidents")
    plt.setp(ax.get_xticklabels(), rotation=30)
    save(fig, "03_by_day.png")

    # by month (line)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    m = df.groupby("Month_Num").size()
    ax.plot(m.index, m.values, marker="o", color="#e6550d")
    ax.set(title="Accidents by Month", xlabel="Month", ylabel="Accidents", xticks=range(1, 13))
    save(fig, "04_by_month.png")

    # hour x day heatmap
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(df.pivot_table(index="Day", columns="Hour", values="Accident_ID", aggfunc="count").reindex(DAY_ORDER),
                cmap="YlOrRd", ax=ax)
    ax.set_title("Accident Heatmap: Day vs Hour")
    save(fig, "05_day_hour_heatmap.png")

    # weather: frequency + severity
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.countplot(data=df, x="Weather", order=df["Weather"].value_counts().index, color="#3182bd", ax=axes[0])
    axes[0].set(title="Accident Frequency by Weather", ylabel="Accidents")
    sns.barplot(data=df, x="Weather", y="Severity_Score", errorbar=None, color="#e6550d", ax=axes[1])
    axes[1].set(title="Avg Severity Score by Weather (1=Minor, 3=Fatal)", ylabel="Avg severity")
    save(fig, "06_weather.png")

    # road condition vs severity (stacked %)
    ct = pd.crosstab(df["Road_Condition"], df["Severity"], normalize="index").mul(100)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ct.plot.bar(stacked=True, color=["#6baed6", "#fd8d3c", "#d7301f"], ax=ax)
    ax.set(title="Severity Mix by Road Condition", ylabel="% of accidents", xlabel="")
    plt.setp(ax.get_xticklabels(), rotation=20)
    save(fig, "07_road_severity.png")

    # traffic volume vs accidents (per area-hour)
    g = df.groupby(["Area", "Hour"]).agg(accidents=("Accident_ID", "count"), traffic=("Traffic_Volume", "mean")).reset_index()
    r = g["traffic"].corr(g["accidents"])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.regplot(data=g, x="traffic", y="accidents", scatter_kws={"alpha": .5}, line_kws={"color": "red"}, ax=ax)
    ax.set(title=f"Traffic Volume vs Accidents (r = {r:.2f})", xlabel="Avg traffic (vehicles/hr)", ylabel="Accidents per area-hour")
    save(fig, "08_traffic_vs_accidents.png")
    print(f"\nTraffic volume vs accident count correlation: r = {r:.2f}")

    # correlation heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix")
    save(fig, "09_correlation.png")

    # top areas
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(data=df, y="Area", order=df["Area"].value_counts().index, color="#3182bd", ax=ax)
    ax.set(title="Accident Hotspots by Area", xlabel="Accidents")
    save(fig, "10_top_areas.png")


# ---------------------------------------------------------------- 4. MAP
def make_map(df):
    m = folium.Map(location=[df["Latitude"].mean(), df["Longitude"].mean()], zoom_start=11, tiles="OpenStreetMap")
    HeatMap(df[["Latitude", "Longitude"]].values.tolist(), radius=12, blur=15).add_to(m)
    colors = {"Minor": "blue", "Major": "orange", "Fatal": "red"}
    for _, r in df[df["Severity"] == "Fatal"].sample(150, random_state=1).iterrows():  # sample keeps map fast
        folium.CircleMarker([r.Latitude, r.Longitude], radius=3, color=colors["Fatal"], fill=True,
                            tooltip=f"{r.Area} | {r.Date:%d %b %Y} {r.Time} | {r.Weather}").add_to(m)
    m.save(OUT / "accident_map.html")


# ---------------------------------------------------------------- 5. DASHBOARD
def make_dashboard(df):
    cmap = {"Minor": "#6baed6", "Major": "#fd8d3c", "Fatal": "#d7301f"}
    fig = make_subplots(rows=2, cols=3, subplot_titles=(
        "Accidents by Hour", "Accidents by Day", "Severity Split",
        "Weather vs Severity", "Road Condition vs Severity", "Top Areas"),
        specs=[[{}, {}, {"type": "domain"}], [{}, {}, {}]])

    h = df.groupby("Hour").size()
    fig.add_bar(x=h.index, y=h.values, marker_color="#3182bd", row=1, col=1)
    d = df["Day"].value_counts().reindex(DAY_ORDER)
    fig.add_bar(x=d.index, y=d.values, marker_color="#3182bd", row=1, col=2)
    s = df["Severity"].value_counts().reindex(SEV_ORDER)
    fig.add_pie(labels=s.index, values=s.values, marker_colors=[cmap[k] for k in s.index], row=1, col=3)
    for col, pos in [("Weather", (2, 1)), ("Road_Condition", (2, 2))]:
        ct = pd.crosstab(df[col], df["Severity"], normalize="index").mul(100)
        for sev in SEV_ORDER:
            fig.add_bar(x=ct.index, y=ct[sev], name=sev, marker_color=cmap[sev],
                        showlegend=(col == "Weather"), row=pos[0], col=pos[1])
    a = df["Area"].value_counts().head(8)[::-1]
    fig.add_bar(x=a.values, y=a.index, orientation="h", marker_color="#3182bd", row=2, col=3)

    fig.update_layout(barmode="stack", height=800, title_text="City Traffic Accident Safety Dashboard",
                      template="plotly_white")
    fig.update_yaxes(title_text="% of accidents", row=2, col=1)
    fig.update_yaxes(title_text="% of accidents", row=2, col=2)
    fig.write_html(OUT / "dashboard.html")

    # interactive time-series explorer
    ts = df.groupby([df["Date"].dt.to_period("M").dt.to_timestamp(), "Severity"], observed=True).size().reset_index(name="n")
    px.line(ts, x="Date", y="n", color="Severity", color_discrete_map=cmap, markers=True,
            title="Monthly Accident Trend by Severity").write_html(OUT / "monthly_trend.html")


# ---------------------------------------------------------------- MAIN
def insights(df):
    night = df[(df.Hour >= 22) | (df.Hour <= 4)]
    print("\n=== KEY INSIGHTS ===")
    print(f"- Busiest area: {df.Area.mode()[0]}; peak hour: {df.Hour.mode()[0]}:00")
    print(f"- Fatal share overall {df.Severity.eq('Fatal').mean():.1%} vs night {night.Severity.eq('Fatal').mean():.1%}")
    print(f"- Worst weather for severity: {df.groupby('Weather').Severity_Score.mean().idxmax()}")
    print(f"- Worst road condition for severity: {df.groupby('Road_Condition').Severity_Score.mean().idxmax()}")


if __name__ == "__main__":
    data = load_and_clean(RAW)
    correlation = eda(data)
    make_charts(data, correlation)
    make_map(data)
    make_dashboard(data)
    insights(data)
    print(f"\nDone. Open {OUT}/dashboard.html and {OUT}/accident_map.html")
