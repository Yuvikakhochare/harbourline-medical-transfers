from pathlib import Path

import duckdb

data_file = Path("data/raw/yellow_tripdata_2025-01.parquet").resolve()
connection = duckdb.connect(":memory:")

query = f"""
SELECT
    COUNT(DISTINCT CAST(tpep_pickup_datetime AS DATE)) AS distinct_days,
    COUNT(DISTINCT date_trunc('hour', tpep_pickup_datetime)) AS distinct_hours,
    MIN(CAST(tpep_pickup_datetime AS DATE)) AS first_date,
    MAX(CAST(tpep_pickup_datetime AS DATE)) AS last_date
FROM read_parquet('{data_file.as_posix()}')
"""

print(connection.execute(query).fetchdf().to_string(index=False))
connection.close()
