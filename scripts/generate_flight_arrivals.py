
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "flight_arrivals_synthetic.csv"

# Development-only mappings. These are not Harbourline-approved mappings.
AIRPORTS = {
    "JFK": 132,
    "LGA": 138,
}

AIRLINES = ["SYN1", "SYN2", "SYN3"]


def generate_flight_arrivals() -> int:
    """Generate reproducible synthetic January 2025 flight arrivals."""
    rng = random.Random(42)
    rows = []

    start = datetime(2025, 1, 1)
    end = datetime(2025, 2, 1)

    current_date = start

    while current_date < end:
        for airport_code, zone_id in AIRPORTS.items():
            flights_per_day = rng.randint(6, 10)

            for sequence in range(1, flights_per_day + 1):
                arrival = current_date + timedelta(
                    hours=rng.randint(0, 23),
                    minutes=rng.choice([0, 15, 30, 45]),
                )

                available_at = arrival - timedelta(days=8)

                rows.append(
                    {
                        "flight_id": (
                            f"SYN-{airport_code}-"
                            f"{current_date:%Y%m%d}-{sequence:02d}"
                        ),
                        "airport_code": airport_code,
                        "scheduled_arrival": arrival.isoformat(
                            sep=" "
                        ),
                        "schedule_available_at": available_at.isoformat(
                            sep=" "
                        ),
                        "service_zone_id": zone_id,
                        "airline_code": rng.choice(AIRLINES),
                        "is_synthetic": True,
                    }
                )

        current_date += timedelta(days=1)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "flight_id",
                "airport_code",
                "scheduled_arrival",
                "schedule_available_at",
                "service_zone_id",
                "airline_code",
                "is_synthetic",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Synthetic flight-arrival dataset generated.")
    print(f"File: {OUTPUT_PATH}")
    print(f"Total flights: {len(rows)}")
    print("Airports: JFK, LGA")
    print("Period: January 2025")
    print("Synthetic data: True")

    return len(rows)


if __name__ == "__main__":
    generate_flight_arrivals()
