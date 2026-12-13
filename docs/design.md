Harbourline Medical Transfers – Forecasting Design

1. Objective

Develop a zone-wise hourly demand forecasting solution to help Harbourline Medical Transfers plan van allocation and dispatch staffing for the next seven days.

The system will generate forecasts for 168 consecutive hourly periods.

2. Forecast Targets
The proposed forecasting target is hourly medical transfer demand for each operational zone.

The exact target definition must be confirmed against the project dataset and client requirements. In particular, the team must confirm whether demand represents requested, scheduled, or completed transfers.

The system must report two separate totals for every zone:
- Clinic-hours demand total.
- Overnight demand total.

Clinic and overnight shift boundaries must be confirmed by the client before these totals are calculated.

3. Proposed Features

The following features will be evaluated, subject to data availability:

- Historical hourly demand.
- Operational zone.
- Hour of day.
- Day of week.
- Weekend indicator.
- Lagged demand values.
- Rolling average demand.
- Dispatch shift category.

Only features available at forecast time will be used to avoid data leakage.

4. Time-Based Data Splitting Strategy

The dataset will be split chronologically to ensure that future observations are not used to train models that predict the past.

Proposed approach:
- Training set: Earliest historical observations for model fitting.
- Validation set: Subsequent observations for model selection and tuning.
- Test set: Most recent holdout period for final performance evaluation.

A proposed 70:15:15 chronological split may be used if the available history is sufficient. Final split dates and proportions will be decided after dataset inspection.

Random splitting will not be used for time-series evaluation.

5. Baseline Model – Seasonal Naive

The Seasonal Naive model will serve as the initial benchmark.

For hourly demand with a weekly seasonal pattern, the forecast will use the observation from the same hour in the previous week.

Formula:

Forecast(t) = Actual demand(t - 168 hours)

The baseline will be evaluated before comparing it with more advanced forecasting models.

6. Evaluation Metrics

Forecast accuracy will be evaluated using:

- MAE (Mean Absolute Error).
- RMSE (Root Mean Squared Error).
- WAPE (Weighted Absolute Percentage Error).

Metrics will be calculated overall and by operational zone where possible.

7. API Contract

Forecast Request

The API will accept a forecast horizon and the requested operational zones.

Example:

```json
{
  "forecast_horizon_hours": 168,
  "zones": ["zone_1", "zone_2"]
}
```

Forecast Response

The API will return 168 hourly predictions for every requested zone, along with separate clinic-hours and overnight totals.

Illustrative structure:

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

The example above is illustrative. The production response must contain all 168 hourly predictions per zone, and totals must be calculated from those predictions using client-approved shift boundaries.

8. API Considerations

- Validate the requested forecast horizon.
- Validate zone identifiers.
- Return hourly predictions for each requested zone.
- Calculate clinic-hours and overnight totals separately.
- Use client-approved shift boundaries for aggregation.
- Return clear validation and server error messages.

9. Open Items Requiring Confirmation

- Historical dataset start and end dates.
- Exact forecasting target definition.
- Clinic-hours and overnight shift boundaries.
- Final train, validation, and test split dates.
- Final API framework and endpoint structure.

10. Approval Status

Design document prepared for mentor review. Approval is pending.