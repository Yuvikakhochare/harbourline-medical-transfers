from pathlib import Path

import duckdb

data_file = Path("data/raw/yellow_tripdata_2025-01.parquet").resolve()
connection = duckdb.connect(":memory:")

query = f"""
SELECT
    COUNT(DISTINCT PULocationID) AS unique_zones,
    MIN(PULocationID) AS minimum_zone_id,
    MAX(PULocationID) AS maximum_zone_id
FROM read_parquet('{data_file.as_posix()}')
WHERE PULocationID IS NOT NULL
"""

print(connection.execute(query).fetchdf().to_string(index=False))

connection.close()
