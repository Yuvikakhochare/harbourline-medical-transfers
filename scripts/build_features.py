
import argparse
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.forecasting.features import (
    build_features,
    build_hourly_demand,
)
from src.forecasting.flight_arrivals import (
    build_hourly_flight_arrivals,
)


def main():
    parser = argparse.ArgumentParser(
        description="Build hourly demand forecasting features."
    )
    parser.add_argument(
        "--input",
        default="data/interim/accepted_trips.parquet",
    )
    parser.add_argument(
        "--output",
        default="data/processed/hourly_features.parquet",
    )
    parser.add_argument(
        "--flight-arrivals",
        default="data/raw/flight_arrivals_synthetic.csv",
        help="Optional flight-arrival schedule CSV.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    flight_path = Path(args.flight_arrivals)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input Parquet file not found: {input_path}"
        )

    print(f"Reading source data: {input_path}")
    hourly = build_hourly_demand(str(input_path))

    first_date = pd.to_datetime(hourly["pickup_hour"]).min()
    last_date = pd.to_datetime(hourly["pickup_hour"]).max()

    holiday_calendar = USFederalHolidayCalendar()
    holiday_dates = set(
        holiday_calendar.holidays(
            start=first_date,
            end=last_date,
        ).date
    )

    flight_arrivals = None

    if flight_path.exists():
        print(f"Loading flight-arrival schedule: {flight_path}")
        flight_arrivals = build_hourly_flight_arrivals(
            str(flight_path)
        )
        print(
            "Scheduled arrival records:",
            int(flight_arrivals["scheduled_arrivals"].sum()),
        )
    else:
        print(
            "Flight-arrival CSV not found. "
            "Using zero scheduled-arrival features."
        )

    print("Building forecasting features...")
    features = build_features(
        hourly,
        holidays=holiday_dates,
        flight_arrivals=flight_arrivals,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    features.to_parquet(
        output_path,
        index=False,
    )

    print("\nFeature generation complete.")
    print(f"Output: {output_path}")
    print(f"Rows: {len(features):,}")
    print(f"Zones: {features['zone_id'].nunique():,}")
    print(f"Columns: {len(features.columns)}")
    print(
        "Holiday rows:",
        int(features["is_public_holiday"].sum()),
    )
    print(
        "Zero-trip rows:",
        int((features["trip_count"] == 0).sum()),
    )
    print(
        "Scheduled arrivals:",
        int(features["scheduled_arrivals"].sum()),
    )
    print(
        "Hours with scheduled arrivals:",
        int(features["has_scheduled_arrivals"].sum()),
    )


if __name__ == "__main__":
    main()
