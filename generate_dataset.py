"""Generate a synthetic *raw* city accident dataset (deliberately messy).

Run:  python generate_dataset.py
Output: data/raw/accidents_raw.csv
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 5000

# area: (lat, lon, base traffic volume, accident weight)
AREAS = {
    "Connaught Place": (28.6315, 77.2167, 1800, 1.3),
    "ITO":             (28.6285, 77.2410, 2000, 1.5),
    "Dhaula Kuan":     (28.5918, 77.1611, 1900, 1.4),
    "Ashram":          (28.5710, 77.2587, 1700, 1.2),
    "Kashmere Gate":   (28.6675, 77.2285, 1500, 1.0),
    "Lajpat Nagar":    (28.5677, 77.2433, 1200, 0.8),
    "Rohini":          (28.7380, 77.0822, 1000, 0.7),
    "Dwarka":          (28.5921, 77.0460, 900, 0.6),
    "Noida Border":    (28.5800, 77.3200, 1400, 1.0),
    "Gurgaon Border":  (28.4800, 77.0900, 1300, 0.9),
}
names = list(AREAS)

# hourly traffic profile: morning and evening rush hours
hours = np.arange(24)
profile = 0.25 + 1.0 * np.exp(-((hours - 9) ** 2) / 8) + 1.1 * np.exp(-((hours - 18) ** 2) / 8)
profile[0:5] *= 0.5

# sample hour & area (accidents follow traffic)
hour = rng.choice(hours, N, p=profile / profile.sum())
area = rng.choice(names, N, p=np.array([AREAS[a][3] for a in names]) / sum(AREAS[a][3] for a in names))

# dates over 2 years, weighted so winter (fog) has slightly more accidents
dates = pd.date_range("2023-01-01", "2024-12-31")
w = np.where(dates.month.isin([11, 12, 1, 2]), 1.4, 1.0)
date = rng.choice(dates, N, p=w / w.sum())
month = pd.DatetimeIndex(date).month

# weather depends on month
def pick_weather(m):
    if m in (11, 12, 1, 2):
        return rng.choice(["Clear", "Fog", "Cloudy", "Rain"], p=[.35, .35, .2, .1])
    if m in (7, 8, 9):
        return rng.choice(["Clear", "Rain", "Cloudy", "Fog"], p=[.3, .45, .22, .03])
    return rng.choice(["Clear", "Cloudy", "Rain", "Fog"], p=[.6, .2, .15, .05])

weather = np.array([pick_weather(m) for m in month])

# road condition depends on weather
def pick_road(wx):
    if wx == "Rain":
        return rng.choice(["Wet", "Waterlogged", "Dry", "Potholes"], p=[.6, .2, .05, .15])
    return rng.choice(["Dry", "Potholes", "Under Construction", "Wet"], p=[.7, .12, .13, .05])

road = np.array([pick_road(w_) for w_ in weather])

# traffic volume (vehicles/hr) = area base * hourly profile * noise
traffic = np.array([AREAS[a][2] for a in area]) * profile[hour] * rng.normal(1, .08, N)

# severity: worse at night, in fog, on wet/waterlogged roads
risk = (0.8 * (weather == "Fog") + 0.5 * (weather == "Rain")
        + 0.6 * np.isin(road, ["Wet", "Waterlogged"]) + 0.4 * np.isin(road, ["Potholes"])
        + 0.7 * ((hour >= 22) | (hour <= 4)))
p_fatal = np.clip(0.04 + 0.05 * risk, 0, .3)
p_major = np.clip(0.22 + 0.10 * risk, 0, .6)
u = rng.random(N)
severity = np.where(u < p_fatal, "Fatal", np.where(u < p_fatal + p_major, "Major", "Minor"))

vehicles = rng.choice([1, 2, 3, 4], N, p=[.2, .6, .15, .05])
casualties = np.where(severity == "Fatal", rng.integers(1, 4, N),
              np.where(severity == "Major", rng.integers(1, 4, N), rng.integers(0, 2, N)))

lat = np.array([AREAS[a][0] for a in area]) + rng.normal(0, .008, N)
lon = np.array([AREAS[a][1] for a in area]) + rng.normal(0, .008, N)
minute = rng.integers(0, 60, N)

df = pd.DataFrame({
    "Accident_ID": [f"ACC{100000 + i}" for i in range(N)],
    "Date": pd.DatetimeIndex(date).strftime("%d-%m-%Y"),
    "Time": [f"{h:02d}:{m:02d}" for h, m in zip(hour, minute)],
    "Area": area, "Latitude": lat.round(6), "Longitude": lon.round(6),
    "Severity": severity, "Weather": weather, "Road_Condition": road,
    "Traffic_Volume": traffic.round(0), "Vehicles_Involved": vehicles, "Casualties": casualties,
})

# ---- make it messy (raw data is never clean) ----
n = len(df)
for col, frac in [("Weather", .03), ("Road_Condition", .03), ("Traffic_Volume", .04), ("Vehicles_Involved", .02)]:
    df.loc[rng.choice(n, int(n * frac), replace=False), col] = np.nan
df.loc[rng.choice(n, 40, replace=False), ["Latitude", "Longitude"]] = 0           # bad GPS
df.loc[rng.choice(n, 25, replace=False), "Traffic_Volume"] = -1                   # invalid values
idx = rng.choice(n, 300, replace=False)
df.loc[idx, "Severity"] = df.loc[idx, "Severity"].str.upper()                     # FATAL / MAJOR
idx = rng.choice(n, 200, replace=False)
df.loc[idx, "Weather"] = df.loc[idx, "Weather"].replace({"Rain": "rainy", "Fog": "foggy ", "Clear": "clear"})
idx = rng.choice(n, 150, replace=False)
df.loc[idx, "Area"] = df.loc[idx, "Area"].str.lower() + " "                       # case / spaces
df = pd.concat([df, df.sample(60, random_state=1)], ignore_index=True)            # duplicates
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("data/raw/accidents_raw.csv", index=False)
print(f"Saved data/raw/accidents_raw.csv  ({len(df)} rows)")
