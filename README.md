# City Traffic Accident Analysis & Safety Dashboard

Python data-analytics project (Pandas, NumPy, Matplotlib, Seaborn, Plotly, Folium).

## Run
```
pip install -r requirements.txt
python generate_dataset.py      # (optional) regenerates data/raw/accidents_raw.csv
python accident_analysis.py     # or: python accident_analysis.py your_data.csv
```

## Structure
| Path | Purpose |
|---|---|
| `data/raw/accidents_raw.csv` | Raw, messy dataset (duplicates, nulls, bad GPS, inconsistent text) |
| `data/processed/accidents_clean.csv` | Cleaned output |
| `generate_dataset.py` | Builds the raw dataset |
| `accident_analysis.py` | Clean -> EDA -> charts -> map -> dashboard |
| `outputs/charts/*.png` | 10 static charts |
| `outputs/accident_map.html` | Folium heatmap + fatal-accident markers |
| `outputs/dashboard.html`, `monthly_trend.html` | Interactive Plotly dashboard |

## Raw columns
Accident_ID, Date (dd-mm-yyyy), Time, Area, Latitude, Longitude, Severity, Weather,
Road_Condition, Traffic_Volume (vehicles/hr), Vehicles_Involved, Casualties

## Note
The bundled dataset is **synthetic** (Delhi-area locations, 2023-2024). To use real data
(e.g. data.gov.in / Kaggle accident data), rename its columns to match the above and pass the CSV path.

## Flask web app
```
python app.py        # then open http://127.0.0.1:5000
```
Filters (area / severity / weather) update the KPIs, 8 Plotly charts and the heatmap live.
