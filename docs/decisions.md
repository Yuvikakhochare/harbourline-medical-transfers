Model Selection Decision

Evaluation Basis

* Dataset SHA-256: 9aca110a05ef3d799907b63b6664e14002bf3c1f26ef3e10ff4b8004906a56ad
* Initial training window: 245 hours
* Forecast horizon: 168 hours (7 days)
* Rolling-origin folds: 3
* Random seed: 42
* Selection metric: Mean fold MAE (lower is better).
* Forecast test flight schedules use only schedules available at each fold's forecast origin.
* Zone groups (low/medium/high) are demand-volume terciles calculated from each fold's training data. These are analytical groups, not official geographic classifications.

Mean Fold MAE

|Model|Mean Fold MAE|
|-|-:|
|Seasonal Naive|4.7919|
|LightGBM|7.5940|
|Statsmodels Poisson GLM|11.7510|

Selected Model

Selected model: Seasonal Naive (mean fold MAE: 4.7919).

No trained model outperformed the seasonal-naive baseline on mean fold MAE. Therefore, retain seasonal naive as the current baseline pending further feature engineering and model improvements.

Segments Where Models Lose to Baseline

LightGBM

* Afternoon: MAE 7.574 vs baseline 5.105.
* Evening: MAE 10.903 vs baseline 7.483.
* Morning: MAE 6.892 vs baseline 3.858.
* Overnight: MAE 5.007 vs baseline 2.721.
* High-demand zones: MAE 17.977 vs baseline 13.077.
* Low-demand zones: MAE 2.222 vs baseline 0.255.
* Medium-demand zones: MAE 2.582 vs baseline 1.044.

Statsmodels Poisson GLM

* Afternoon: MAE 11.739 vs baseline 5.105.
* Evening: MAE 19.252 vs baseline 7.483.
* Morning: MAE 8.096 vs baseline 3.858.
* Overnight: MAE 7.917 vs baseline 2.721.
* High-demand zones: MAE 33.810 vs baseline 13.077.
* Low-demand zones: MAE 0.289 vs baseline 0.255.
* Medium-demand zones: MAE 1.154 vs baseline 1.044.

CR-2: Provisional Flight-Feature Ablation

Objective

Evaluate whether scheduled flight-arrival features improve forecasting performance by comparing each trained model with and without flight-related features.

This is a feature-impact analysis and should not be interpreted as a confirmed financial or operational savings estimate.

Evaluation Method

* Three rolling-origin backtesting folds.
* Forecast horizon: 168 hours.
* Flight schedules are included only when they were available at the relevant forecast origin.
* The same evaluation periods and model configurations are used for the with-flight and without-flight comparisons.
* Evaluation metrics: MAE, RMSE, and WAPE.

Mean MAE Results

|Model|With Flight Features|Without Flight Features|
|-|-:|-:|
|LightGBM|7.5940|7.6307|
|Poisson GLM|11.7510|11.7504|

Findings

* LightGBM: Including flight features produced a small improvement. The aggregate mean MAE decreased from 7.6307 to 7.5940, approximately a 0.48% reduction.
* Poisson GLM: Flight features produced no meaningful improvement. Its aggregate mean MAE was marginally higher with flight features (11.7510) than without them (11.7504).
* Overall model selection: Flight features did not change the model ranking. Seasonal naive remains the best-performing model based on mean fold MAE.
* Interpretation: Flight-arrival features may provide a small benefit to LightGBM, but the observed improvement is limited. Further validation with additional data and forecast periods is needed before drawing stronger conclusions.
* These results measure forecast error only. They do not establish operational improvements, cost reductions, or financial savings.

Generated Reports

Detailed fold-level comparison:

reports\\model\_backtesting\_origin\_aware\\cr2\_flight\_feature\_impact.csv

Aggregate comparison:

reports\\model\_backtesting\_origin\_aware\\cr2\_flight\_feature\_impact\_summary.csv

Decision

Retain seasonal naive as the selected forecasting baseline. Keep flight-arrival features available for further LightGBM experimentation, but do not claim a substantial forecasting improvement based on the current three-fold evaluation.

