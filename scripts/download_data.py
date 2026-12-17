import argparse
from pathlib import Path
from urllib.request import urlretrieve


def download_tlc_data(year: int, month: int) -> Path:
    if not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12.")

    filename = f"yellow_tripdata_{year}-{month:02d}.parquet"
    url = (
        "https://d37ci6vzurychx.cloudfront.net/"
        f"trip-data/{filename}"
    )

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / filename

    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"File already exists: {output_path}")
        return output_path

    print(f"Downloading: {url}")

    try:
        urlretrieve(url, output_path)
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    if output_path.stat().st_size == 0:
        output_path.unlink()
        raise RuntimeError("Downloaded file is empty.")

    print(f"Download complete: {output_path}")
    print(f"File size: {output_path.stat().st_size / (1024**2):.2f} MB")

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--month", type=int, default=1)

    args = parser.parse_args()

    download_tlc_data(args.year, args.month)
