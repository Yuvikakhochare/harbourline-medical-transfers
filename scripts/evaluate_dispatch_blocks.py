
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "model_backtesting_origin_aware"
    / "all_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "dispatch_block_evaluation"
)

REQUIRED_COLUMNS = {
    "zone_id",
    "pickup_hour",
    "prediction",
    "actual",
    "model",
    "fold",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate forecast accuracy by dispatch block."
    )

    parser.add_argument(
        "--clinic-start-hour",
        type=int,
        required=True,
        help="Clinic-hours start, inclusive (0-23).",
    )

    parser.add_argument(
        "--clinic-end-hour",
        type=int,
        required=True,
        help="Clinic-hours end, exclusive (1-24).",
    )

    return parser.parse_args()


def validate_hours(start: int, end: int) -> None:
    if not 0 <= start <= 23:
        raise ValueError(
            "Clinic start hour must be between 0 and 23."
        )

    if not 1 <= end <= 24:
        raise ValueError(
            "Clinic end hour must be between 1 and 24."
        )

    if start == end:
        raise ValueError(
            "Clinic start and end hours cannot be equal."
        )

    if start > end:
        raise ValueError(
            "Clinic hours must not cross midnight. "
            "Use a same-day clinic-hours window."
        )


def load_predictions() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT_FILE}"
        )

    # source_hour is not needed for dispatch-block evaluation.
    data = pd.read_csv(
        INPUT_FILE,
        usecols=lambda column: column in REQUIRED_COLUMNS,
        low_memory=False,
    )

    missing = REQUIRED_COLUMNS.difference(data.columns)

    if missing:
        raise ValueError(
            f"Missing required prediction columns: {sorted(missing)}"
        )

    data["pickup_hour"] = pd.to_datetime(
        data["pickup_hour"],
        errors="coerce",
    )

    data["prediction"] = pd.to_numeric(
        data["prediction"],
        errors="coerce",
    )

    data["actual"] = pd.to_numeric(
        data["actual"],
        errors="coerce",
    )

    data["fold"] = pd.to_numeric(
        data["fold"],
        errors="coerce",
    )

    data["zone_id"] = data["zone_id"].astype(str)

    data = data.dropna(
        subset=[
            "pickup_hour",
            "prediction",
            "actual",
            "fold",
            "model",
            "zone_id",
        ]
    ).copy()

    if data.empty:
        raise ValueError(
            "No valid prediction rows were found."
        )

    if (data["actual"] < 0).any():
        raise ValueError(
            "Actual demand cannot be negative."
        )

    if not np.isfinite(data["prediction"]).all():
        raise ValueError(
            "Predictions contain infinite values."
        )

    if not np.isfinite(data["actual"]).all():
        raise ValueError(
            "Actual values contain infinite values."
        )

    if (data["prediction"] < 0).any():
        raise ValueError(
            "Negative predictions found. Review the prediction output "
            "before evaluating dispatch performance."
        )

    duplicate_columns = [
        "zone_id",
        "pickup_hour",
        "model",
        "fold",
    ]

    duplicates = data.duplicated(
        subset=duplicate_columns,
        keep=False,
    )

    if duplicates.any():
        raise ValueError(
            "Duplicate zone/hour/model/fold predictions found. "
            "Resolve duplicates before calculating metrics."
        )

    return data


def assign_dispatch_blocks(
    data: pd.DataFrame,
    clinic_start: int,
    clinic_end: int,
) -> pd.DataFrame:
    result = data.copy()

    result["hour"] = result["pickup_hour"].dt.hour

    clinic_mask = (
        (result["hour"] >= clinic_start)
        & (result["hour"] < clinic_end)
    )

    result["dispatch_block"] = np.where(
        clinic_mask,
        "clinic_hours",
        "overnight",
    )

    result["absolute_error"] = (
        result["actual"] - result["prediction"]
    ).abs()

    result["squared_error"] = (
        result["actual"] - result["prediction"]
    ) ** 2

    result["signed_error"] = (
        result["prediction"] - result["actual"]
    )

    return result


def calculate_metrics(group: pd.DataFrame) -> pd.Series:
    actual = group["actual"].to_numpy(dtype=float)
    prediction = group["prediction"].to_numpy(dtype=float)

    absolute_error = np.abs(actual - prediction)

    mae = float(np.mean(absolute_error))

    rmse = float(
        np.sqrt(np.mean((actual - prediction) ** 2))
    )

    actual_total = float(np.sum(actual))

    if actual_total > 0:
        wape = float(
            np.sum(absolute_error) / actual_total
        )
    else:
        wape = np.nan

    return pd.Series(
        {
            "rows": len(group),
            "zones": group["zone_id"].nunique(),
            "actual_total": actual_total,
            "predicted_total": float(np.sum(prediction)),
            "mae": mae,
            "rmse": rmse,
            "wape": wape,
            "mean_bias": float(
                np.mean(prediction - actual)
            ),
        }
    )


def calculate_grouped_metrics(
    data: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    records = []

    for keys, group in data.groupby(
        group_columns,
        sort=True,
        observed=True,
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        record = dict(
            zip(group_columns, keys, strict=True)
        )

        record.update(
            calculate_metrics(group).to_dict()
        )

        records.append(record)

    return pd.DataFrame(records)


def build_model_comparison(
    fold_metrics: pd.DataFrame,
    evaluated: pd.DataFrame,
) -> pd.DataFrame:
    comparison = (
        fold_metrics.groupby(
            ["model", "dispatch_block"],
            as_index=False,
        )
        .agg(
            folds=("fold", "nunique"),
            rows=("rows", "sum"),
            actual_total=("actual_total", "sum"),
            predicted_total=("predicted_total", "sum"),
            mean_fold_mae=("mae", "mean"),
            mean_fold_rmse=("rmse", "mean"),
            mean_fold_wape=("wape", "mean"),
        )
    )

    pooled = (
        evaluated.groupby(
            ["model", "dispatch_block"],
            as_index=False,
        )
        .agg(
            pooled_absolute_error=("absolute_error", "sum"),
            pooled_actual_total=("actual", "sum"),
        )
    )

    comparison = comparison.merge(
        pooled,
        on=["model", "dispatch_block"],
        how="left",
        validate="one_to_one",
    )

    comparison["pooled_wape"] = np.where(
        comparison["pooled_actual_total"] > 0,
        comparison["pooled_absolute_error"]
        / comparison["pooled_actual_total"],
        np.nan,
    )

    return comparison


def write_decision_summary(
    comparison: pd.DataFrame,
    clinic_start: int,
    clinic_end: int,
) -> None:
    decision_file = PROJECT_ROOT / "docs" / "decisions.md"

    decision_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    section_title = (
        "## Task 4 - Dispatch-block business evaluation"
    )

    lines = [
        section_title,
        "",
        "### Evaluation configuration",
        "",
        "- Demand target evaluated: `trip_count` (confirm "
        "that this represents the client's intended demand measure).",
        f"- Clinic-hours window: {clinic_start:02d}:00 "
        f"to {clinic_end:02d}:00.",
        "- Overnight: all remaining hours in the 24-hour day.",
        "- Evaluation source: existing out-of-sample backtesting predictions.",
        "- Models: Seasonal Naive, LightGBM and Poisson GLM.",
        "- Metrics: MAE, RMSE, WAPE and mean bias.",
        "",
        "### Model comparison",
        "",
        "| Model | Dispatch block | MAE (mean fold) | "
        "RMSE (mean fold) | WAPE (mean fold) | Pooled WAPE |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for row in comparison.itertuples(index=False):
        mean_wape = (
            f"{row.mean_fold_wape:.4f}"
            if pd.notna(row.mean_fold_wape)
            else "N/A"
        )

        pooled_wape = (
            f"{row.pooled_wape:.4f}"
            if pd.notna(row.pooled_wape)
            else "N/A"
        )

        lines.append(
            f"| {row.model} | {row.dispatch_block} | "
            f"{row.mean_fold_mae:.4f} | "
            f"{row.mean_fold_rmse:.4f} | "
            f"{mean_wape} | {pooled_wape} |"
        )

    lines.extend(
        [
            "",
            "### Interpretation and limitations",
            "",
            "- Results measure historical out-of-sample hourly "
            "trip-count accuracy, not operational dispatch outcomes.",
            "- Lower MAE and RMSE indicate lower forecast error.",
            "- WAPE is undefined when total actual demand is zero.",
            "- Mean bias above zero indicates overprediction; "
            "below zero indicates underprediction.",
            "- Dispatch boundaries and the demand target must be "
            "confirmed by the client before operational conclusions.",
            "- No staffing, vehicle allocation or cost-saving "
            "claims are made from forecast metrics alone.",
            "",
            "### Output files",
            "",
            "- `dispatch_block_metrics.csv`",
            "- `dispatch_block_zone_metrics.csv`",
            "- `dispatch_block_model_comparison.csv`",
            "",
        ]
    )

    new_section = "\n".join(lines)

    if decision_file.exists():
        existing = decision_file.read_text(
            encoding="utf-8"
        )
    else:
        existing = ""

    if section_title in existing:
        section_start = existing.index(section_title)

        next_section = existing.find(
            "\n## ",
            section_start + len(section_title),
        )

        if next_section == -1:
            updated = (
                existing[:section_start].rstrip()
                + "\n\n"
                + new_section
            )
        else:
            updated = (
                existing[:section_start].rstrip()
                + "\n\n"
                + new_section
                + "\n"
                + existing[next_section + 1:].lstrip()
            )
    else:
        updated = (
            existing.rstrip()
            + "\n\n"
            + new_section
        )

    decision_file.write_text(
        updated.rstrip() + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_arguments()

    validate_hours(
        args.clinic_start_hour,
        args.clinic_end_hour,
    )

    print("Loading existing backtesting predictions...")

    predictions = load_predictions()

    print(
        f"Loaded {len(predictions):,} prediction rows."
    )

    evaluated = assign_dispatch_blocks(
        predictions,
        args.clinic_start_hour,
        args.clinic_end_hour,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fold_metrics = calculate_grouped_metrics(
        evaluated,
        [
            "model",
            "fold",
            "dispatch_block",
        ],
    )

    zone_metrics = calculate_grouped_metrics(
        evaluated,
        [
            "model",
            "fold",
            "dispatch_block",
            "zone_id",
        ],
    )

    comparison = build_model_comparison(
        fold_metrics,
        evaluated,
    )

    fold_metrics.to_csv(
        OUTPUT_DIR / "dispatch_block_metrics.csv",
        index=False,
    )

    zone_metrics.to_csv(
        OUTPUT_DIR / "dispatch_block_zone_metrics.csv",
        index=False,
    )

    comparison.to_csv(
        OUTPUT_DIR / "dispatch_block_model_comparison.csv",
        index=False,
    )

    write_decision_summary(
        comparison,
        args.clinic_start_hour,
        args.clinic_end_hour,
    )

    print("\nDispatch-block evaluation completed.")

    print("\nModel comparison:")
    print(
        comparison.to_string(index=False)
    )

    print("\nReports saved to:")
    print(OUTPUT_DIR)

    print("\nDecision log updated:")
    print(
        PROJECT_ROOT / "docs" / "decisions.md"
    )


if __name__ == "__main__":
    main()
