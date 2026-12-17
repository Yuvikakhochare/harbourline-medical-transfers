import argparse
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.forecasting.features import (
    build_features,
    build_hourly_demand,
)


def main():
    parser = argparse.ArgumentParser(
        description="Build hourly demand forecasting features."
    )
    parser.add_argument(
        "--input",
        default="data/raw/yellow_tripdata_2025-01.parquet",
    )
    parser.add_argument(
        "--output",
        default="data/processed/hourly_features.parquet",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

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

    print("Building forecasting features...")
    features = build_features(
        hourly,
        holidays=holiday_dates,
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


if __name__ == "__main__":
    main()

