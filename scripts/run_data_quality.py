
import argparse
from pathlib import Path

from src.forecasting.quality import validate_trips


def main():
    parser = argparse.ArgumentParser(
        description="Validate TLC trip records and quarantine invalid rows."
    )
    parser.add_argument(
        "--input",
        default="data/raw/yellow_tripdata_2025-01.parquet",
    )
    parser.add_argument(
        "--accepted",
        default="data/interim/accepted_trips.parquet",
    )
    parser.add_argument(
        "--quarantine",
        default="data/interim/quarantined_trips.parquet",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    accepted_path = Path(args.accepted)
    quarantine_path = Path(args.quarantine)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    print(f"Reading source data: {input_path}")
    accepted, quarantined = validate_trips(str(input_path))

    accepted_path.parent.mkdir(parents=True, exist_ok=True)
    quarantine_path.parent.mkdir(parents=True, exist_ok=True)

    accepted.to_parquet(accepted_path, index=False)
    quarantined.to_parquet(quarantine_path, index=False)

    reason_counts = (
        quarantined["rejection_reason"]
        .value_counts()
        .sort_index()
    )

    print("\nDATA QUALITY RESULTS")
    print("=" * 40)
    print(f"Total records:      {len(accepted) + len(quarantined):,}")
    print(f"Accepted records:   {len(accepted):,}")
    print(f"Quarantined records:{len(quarantined):,}")

    print("\nREJECTION REASONS")
    print("-" * 40)

    if reason_counts.empty:
        print("No rejected records.")
    else:
        for reason, count in reason_counts.items():
            print(f"{reason}: {count:,}")

    print("\nOUTPUT FILES")
    print(f"Accepted: {accepted_path}")
    print(f"Quarantine: {quarantine_path}")


if __name__ == "__main__":
    main()
