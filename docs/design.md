Harbourline Medical Transfers – Forecasting Design

1. Objective
Develop a forecasting solution to predict hourly demand for the next seven days across operational zones.

The forecast will support clinic-day and overnight dispatch planning.

2. Forecasting Requirements
- Forecast horizon: 7 days.
- Forecast frequency: Hourly.
- Forecast periods: 168 hours.
- Forecast granularity: Zone-wise.
- Reporting: Separate clinic-hours and overnight demand totals for each zone.
- Forecast target: Exact demand measure to be confirmed.

3. Proposed Features
The following features will be evaluated, subject to dataset availability:
- Historical hourly demand.
- Operational zone.
- Hour of day.
- Day of week.
- Weekend indicator.
- Lagged demand values.
- Rolling average demand.
- Dispatch shift category.

4. Data Splitting Strategy
Use chronological splitting to prevent future information from leaking into model training.

- Training set: Earlier historical observations.
- Validation set: Later observations used for model selection.
- Test set: Most recent holdout period for final evaluation.

Exact split dates and proportions will be decided after inspecting the dataset.

5. Baseline Model – Seasonal Naive
Use a Seasonal Naive forecasting model as the initial benchmark.

For hourly data with a weekly seasonal pattern:

Forecast at time t = observed demand at time t - 168 hours.

This baseline will be compared with more advanced forecasting models.

6. Evaluation Metrics
Evaluate forecast accuracy using:
- MAE (Mean Absolute Error).
- RMSE (Root Mean Squared Error).
- WAPE (Weighted Absolute Percentage Error).

Metrics will be calculated overall and by operational zone where possible.

7. API Contract

Forecast Request
```json
{
  "forecast_horizon_hours": 168,
  "zones": ["zone_1", "zone_2"]
}
```

Forecast Response
```json
{
  "forecast_horizon_hours": 168,
  "forecasts": [
    {
      "zone": "zone_1",
      "hourly_forecast": [
        {
          "timestamp": "2026-12-13T00:00:00",
          "predicted_demand": 5
        }
      ],
      "clinic_hours_total": 120,
      "overnight_total": 45
    }
  ]
}
```

8. API Considerations
- Validate the requested forecast horizon.
- Validate zone identifiers.
- Return hourly predictions for each requested zone.
- Calculate clinic-hours and overnight totals using client-approved shift boundaries.
- Return clear validation and server error messages.

9. Open Items
- Confirm the historical data window.
- Confirm the exact forecasting target.
- Confirm clinic and overnight shift boundaries.
- Confirm the final API framework and endpoint structure with the mentor.

10. Approval Status
Pending mentor review and approval.