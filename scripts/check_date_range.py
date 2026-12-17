from pathlib import Path

import duckdb

data_file = Path("data/raw/yellow_tripdata_2025-01.parquet").resolve()
connection = duckdb.connect(":memory:")

query = f"""
SELECT
    MIN(tpep_pickup_datetime) AS first_pickup,
    MAX(tpep_pickup_datetime) AS last_pickup,
    COUNT(*) AS total_rows,
    COUNT(*) FILTER (
        WHERE tpep_pickup_datetime IS NULL
    ) AS missing_pickup_times,
    COUNT(*) FILTER (
        WHERE PULocationID IS NULL
    ) AS missing_pickup_zones
FROM read_parquet('{data_file.as_posix()}')
"""

print(connection.execute(query).fetchdf().to_string(index=False))
connection.close()
