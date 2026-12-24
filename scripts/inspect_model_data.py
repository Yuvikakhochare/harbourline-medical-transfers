
from pathlib import Path

import duckdb

FEATURE_FILE = Path("data/processed/hourly_features.parquet")

if not FEATURE_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {FEATURE_FILE}")

con = duckdb.connect()

# Overall dataset coverage
coverage = con.execute(
    """
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT pickup_hour) AS unique_hours,
        MIN(pickup_hour) AS first_hour,
        MAX(pickup_hour) AS last_hour,
        COUNT(DISTINCT zone_id) AS total_zones,
        SUM(has_scheduled_arrivals) AS scheduled_arrival_rows
    FROM read_parquet(?)
    """,
    [str(FEATURE_FILE)],
).df()

print("\nDATA COVERAGE")
print(coverage.to_string(index=False))

# Check hourly coverage by zone
zones = con.execute(
    """
    SELECT
        zone_id,
        COUNT(*) AS records,
        MIN(pickup_hour) AS first_hour,
        MAX(pickup_hour) AS last_hour
    FROM read_parquet(?)
    GROUP BY zone_id
    ORDER BY zone_id
    LIMIT 20
    """,
    [str(FEATURE_FILE)],
).df()

print("\nZONE COVERAGE")
print(zones.to_string(index=False))

# Check feature columns
columns = con.execute(
    """
    DESCRIBE SELECT *
    FROM read_parquet(?)
    """,
    [str(FEATURE_FILE)],
).df()

print("\nFEATURE COLUMNS")
print(columns.to_string(index=False))

# Check scheduled flight arrivals
flights = con.execute(
    """
    SELECT
        SUM(scheduled_arrivals) AS total_arrivals,
        SUM(has_scheduled_arrivals) AS hours_with_arrivals,
        COUNT(*) AS total_records
    FROM read_parquet(?)
    """,
    [str(FEATURE_FILE)],
).df()

print("\nFLIGHT ARRIVAL SUMMARY")
print(flights.to_string(index=False))

con.close()
