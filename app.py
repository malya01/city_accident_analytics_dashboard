"""Flask dashboard for City Traffic Accident Analysis.  Run: python app.py"""
import json
from pathlib import Path

import folium
import pandas as pd
import plotly.express as px
from flask import Flask, jsonify, render_template, request
from folium.plugins import HeatMap

from accident_analysis import CLEAN, DAY_ORDER, RAW, SEV_ORDER, load_and_clean

app = Flask(__name__)
COLORS = {"Minor": "#6baed6", "Major": "#fd8d3c", "Fatal": "#d7301f"}

DF = load_and_clean(RAW) if not Path(CLEAN).exists() else pd.read_csv(CLEAN, parse_dates=["Date"])
DF["Severity"] = pd.Categorical(DF["Severity"], SEV_ORDER, ordered=True)


def filtered():
    """Apply ?area=&severity=&weather= filters from the query string."""
    df = DF
    for col, key in [("Area", "area"), ("Severity", "severity"), ("Weather", "weather")]:
        val = request.args.get(key)
        if val:
            df = df[df[col] == val]
    return df


def fig_json(fig):
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=10, t=40, b=40), height=320)
    return json.loads(fig.to_json())


@app.route("/")
def index():
    return render_template("index.html", areas=sorted(DF.Area.unique()),
                           weathers=sorted(DF.Weather.unique()), severities=SEV_ORDER)


@app.route("/api/data")
def data():
    df = filtered()
    if df.empty:
        return jsonify(kpis={"total": 0}, charts={})
    kpis = {"total": len(df), "fatal": int((df.Severity == "Fatal").sum()),
            "casualties": int(df.Casualties.sum()), "peak_hour": int(df.Hour.mode()[0]),
            "top_area": df.Area.mode()[0]}

    hour = df.groupby(["Hour", "Severity"], observed=True).size().reset_index(name="n")
    day = df.Day.value_counts().reindex(DAY_ORDER).reset_index()
    day.columns = ["Day", "n"]
    month = df.groupby("Month_Num").size().reset_index(name="n")
    wx = df.groupby("Weather", observed=True).agg(n=("Accident_ID", "count"), sev=("Severity_Score", "mean")).reset_index()
    road = pd.crosstab(df.Road_Condition, df.Severity, normalize="index").mul(100).reset_index().melt(
        "Road_Condition", var_name="Severity", value_name="pct")
    g = df.groupby(["Area", "Hour"]).agg(acc=("Accident_ID", "count"), traffic=("Traffic_Volume", "mean")).reset_index()
    area = df.Area.value_counts().head(10)[::-1]

    charts = {
        "hour": fig_json(px.line(hour, x="Hour", y="n", color="Severity", markers=True,
                                 color_discrete_map=COLORS, title="Accidents by Hour")),
        "day": fig_json(px.bar(day, x="Day", y="n", title="Accidents by Day of Week")),
        "month": fig_json(px.line(month, x="Month_Num", y="n", markers=True, title="Accidents by Month")),
        "severity": fig_json(px.pie(df, names="Severity", color="Severity", color_discrete_map=COLORS,
                                    title="Severity Split")),
        "weather": fig_json(px.bar(wx, x="Weather", y="n", color="sev", color_continuous_scale="OrRd",
                                   title="Weather: Frequency (colour = avg severity)")),
        "road": fig_json(px.bar(road, x="Road_Condition", y="pct", color="Severity", color_discrete_map=COLORS,
                                title="Road Condition vs Severity (%)")),
        "traffic": fig_json(px.scatter(g, x="traffic", y="acc", trendline="ols",
                                       title=f"Traffic Volume vs Accidents (r = {g.traffic.corr(g.acc):.2f})")
                            if _has_statsmodels() else
                            px.scatter(g, x="traffic", y="acc",
                                       title=f"Traffic Volume vs Accidents (r = {g.traffic.corr(g.acc):.2f})")),
        "area": fig_json(px.bar(x=area.values, y=area.index, orientation="h", title="Top Accident Areas")),
    }
    return jsonify(kpis=kpis, charts=charts)


def _has_statsmodels():
    try:
        import statsmodels  # noqa: F401
        return True
    except ImportError:
        return False


@app.route("/map")
def map_view():
    df = filtered()
    if df.empty:
        return "<p style='font-family:sans-serif'>No data for this filter.</p>"
    m = folium.Map(location=[df.Latitude.mean(), df.Longitude.mean()], zoom_start=11)
    HeatMap(df[["Latitude", "Longitude"]].values.tolist(), radius=12, blur=15).add_to(m)
    return m.get_root().render()


if __name__ == "__main__":
    app.run(debug=True)
