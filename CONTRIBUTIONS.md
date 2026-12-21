# Contributions — Team 10 (Group 2)

Same split as our signed Week 3 contribution forms (submitted on Teams) and slide E6 of the Week 4 slides.

| Member | Student ID | Role |
|---|---|---|
| Zhumabayev Askar Erikuli | 26MD0631 | Modelling & Deployment Lead |
| Osaulenko Muratali | 26MD0338 | Feature Engineer |
| Askarov Kazbek | 26MD0308 | Tech Support & Report Lead |

## Zhumabayev Askar — Modelling & Deployment Lead

- **Week 1:** planned the 4-model comparison (Ridge, Random Forest, Gradient Boosting, XGBoost), 5-fold `KFold` CV
  and `RandomizedSearchCV` (`n_iter=50`) tuning; wrote the deployment plan.
- **Week 2:** helped set up the season-stratified 80/20 split and the 5-fold evaluation helper; found the 365 negative
  predictions of the raw-target Ridge baseline (85.16 CV RMSE) on night hours.
- **Week 3** (`week3/Team10_Week3_Modelling.ipynb`):
  - wrapped the model step in `TransformedTargetRegressor(log1p/expm1)` (`make_model_pipeline`): Ridge 85.16 → 81.06
    CV RMSE, no negative predictions, test MAPE 261.7% → 55.5%;
  - Section 2.2: tuned `GradientBoostingRegressor`, CV RMSE 74.42 → 42.49;
  - Section 3: tuned `XGBRegressor`, 45.54 → 41.28 (test RMSE 40.77, R² 0.949), the best model;
  - Section 3.2: early stopping on an 80/20 split of `X_train` (`early_stopping_rounds=50`, best iteration 474) and the
    train vs validation curve;
  - Section 7: saved the pipeline with `joblib` (`artifacts/best_bike_pipeline.joblib`) and checked the reload.
- **Week 4:** Streamlit app (`week4/app/`) and its deployment at https://ml.w0nsdoof.com/; ablation runs
  (`week4/ablation/`). Presents slides 6 (model comparison) and 9 (live demo).

## Osaulenko Muratali — Feature Engineer

- **Week 1:** explored `hour.csv`, found the leakage columns (`casual`, `registered`), the `temp`/`atemp` collinearity
  (r = 0.99) and the target skew; wrote the feature engineering, encoding, scaling and feature selection sections.
- **Week 2:** variance and correlation checks (dropped `atemp`), zero-humidity imputation; created `high_demand_period`
  (Ridge CV RMSE 101.72 → 85.16); compared `SelectKBest(k=55)` with Lasso; assembled the Week 2 Pipeline.
- **Week 3** (`week3/Team10_Week3_Modelling.ipynb`):
  - Section 0: ported the Week 2 Pipeline (`sparse_output=False`, named humidity function instead of a `lambda`) and
    checked that `SelectKBest` drops the same 3 weekday columns;
  - Section 1: ran the Ridge baseline comparison;
  - Section 2.1: tuned `RandomForestRegressor`, CV RMSE 46.02 → 45.29 (test RMSE 43.69);
  - Section 4.1: research-question experiment, Ridge + `hr × workingday` + `log1p`: 85.16 → 67.12 CV RMSE;
  - Section 6: SQ1 table comparing SelectKBest and Lasso rankings with XGBoost SHAP.
- **Week 4:** presents slides 4 (data), 5 (feature engineering insight) and 7 (ablation).

## Askarov Kazbek — Tech Support & Report Lead

- **Week 1:** formulated the research question and sub-questions SQ1, SQ2; wrote motivation and related work;
  formatted the proposal PDF.
- **Week 2:** PCA (30 components, 90.5% variance) and t-SNE experiments and why PCA was not kept; feature summary and
  feature selection tables; prepared the Week 2 PDF.
- **Week 3** (`week3/Team10_Week3_Modelling.ipynb`):
  - Section 4.2: unified CV vs test table (RMSE, MAE, R², MAPE), comparison chart, 95% CI for the XGBoost test RMSE
    ([37.55, 43.75]);
  - Section 5: Predicted vs Actual and Residuals vs Predicted plots, error by hour and weather, SQ2 failure analysis;
  - Section 6: `shap.TreeExplainer`, beeswarm and both waterfalls, with the bike-demand interpretations;
  - ran Restart & Run All and exported the PDF.
- **Week 4:** technical report (`week4/report/`). Presents slides 1–3, 8 (SHAP), 10 and 11 (failures, answer to the
  research question).
