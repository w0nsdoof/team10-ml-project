# Hourly bike-share demand forecasting — Team 10

MSc Machine Learning group project, KBTU (Fall 2026).
Team: Zhumabayev Askar, Osaulenko Muratali, Askarov Kazbek.

**Live app:** https://ml.w0nsdoof.com/ (pick a date and hour, change the weather, get a forecast with a SHAP explanation)
**Notebooks online:** https://ml.w0nsdoof.com/docs/

## Research question

Does an `hour × workingday` interaction plus a `log1p(cnt)` target let a linear Ridge model forecast hourly bike
demand as well as tree ensembles?

**Answer:** partly. Ridge improves from 85.16 to 67.12 CV RMSE, but tuned XGBoost reaches 41.28 (test RMSE 40.77,
R² 0.949), so the tree models still win by about 26 bikes per hour.

## Data

UCI Bike Sharing Dataset, hourly (17,379 rows, Capital Bikeshare, Washington D.C., 2011–2012), by Fanaee-T and Gama
(2014), CC BY 4.0: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset. Copies of `hour.csv` and `day.csv`
are next to the notebooks that read them.

## Results (5-fold CV on the training set, plus the held-out test set)

| Model | CV RMSE | Test RMSE | Test R² |
|---|---|---|---|
| Ridge (Week 2 baseline) | 85.16 ± 1.22 | 85.69 | 0.773 |
| Ridge + `hr × workingday`, log1p target | 67.12 ± 2.17 | 65.18 | 0.869 |
| Random Forest (tuned) | 45.29 ± 1.46 | 43.69 | 0.941 |
| Gradient Boosting (tuned) | 42.49 ± 1.51 | 42.33 | 0.945 |
| **XGBoost (tuned), best** | **41.28 ± 1.47** | **40.77** | **0.949** |

Ablation (change in CV RMSE when one part is removed from the full pipeline): default instead of tuned
hyperparameters +4.26, no engineered `high_demand_period` feature +1.84, no log target +0.55 (not significant, but MAPE
rises from 25% to 45%), no SelectKBest −0.68.

## Repository layout

| Path | Contents |
|---|---|
| `week1/` | Project proposal |
| `week2/` | Feature engineering notebook and PDF |
| `week3/` | Modelling, tuning and SHAP notebook, PDF, and the fitted pipeline `artifacts/best_bike_pipeline.joblib` |
| `week4/ablation/` | Ablation notebook and its results |
| `week4/app/` | Streamlit app that serves the saved pipeline with a SHAP waterfall |
| `week4/slides/` | Presentation slides (PDF and PPTX) |

## Running it

Python 3.13:

```bash
pip install -r week4/app/requirements.txt seaborn scipy jupyter
jupyter lab                                  # run notebooks from their own folder
streamlit run week4/app/app.py               # the app, from the repo root
```

Or the container: `podman build -f week4/app/Containerfile -t bike-app . && podman run -p 8501:8501 bike-app`.
