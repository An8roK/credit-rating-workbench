"""CLI entrypoint for publishing `signals_credit.v1_default_risk` and `v1_market_spreads`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure repo root is on sys.path when invoked as `python scripts/publish_credit_signals.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from src.market_spreads import (
    DEFAULT_DRY_RUN_PATH as DEFAULT_SPREADS_DRY_RUN_PATH,
    TARGET_TABLE as SPREADS_TARGET_TABLE,
    publish_market_spreads,
)
from src.signals_publisher import (
    DEFAULT_BQ_LOCATION,
    DEFAULT_BUNDLE_PATH,
    DEFAULT_DRY_RUN_PATH,
    DEFAULT_PROJECT_ID,
    TARGET_DATASET,
    TARGET_TABLE,
    run_publisher,
)


def _print_summary(df: pd.DataFrame, dry_run: bool, output_path: Path) -> None:
    mode = f"DRY-RUN (saved to {output_path})" if dry_run else f"PUBLISHED ({DEFAULT_PROJECT_ID}.{TARGET_DATASET}.{TARGET_TABLE})"
    print(f"\n=== Credit Signals Batch Run Complete | {mode} ===")
    print(f"Total rows: {len(df)} | dq_passed: {int(df['dq_passed'].sum())} | template_guarded: {int(df['is_template_guarded'].sum())}")

    print("\n--- Breakdown by (market, analysis_template, scoring_method) ---")
    grp = (
        df.groupby(["market", "analysis_template", "scoring_method"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    print(grp.to_string(index=False))

    print("\n--- Distress Tier Distribution ---")
    tiers = df["distress_tier"].fillna("UNSCORED").value_counts().reset_index()
    tiers.columns = ["distress_tier", "count"]
    print(tiers.to_string(index=False))

    print("\n--- Merton Status Distribution ---")
    mstat = df["merton_status"].value_counts(dropna=False).reset_index()
    mstat.columns = ["merton_status", "count"]
    print(mstat.to_string(index=False))

    cols = [
        "ticker",
        "market",
        "analysis_template",
        "scoring_method",
        "shadow_rating",
        "distance_to_default",
        "pd_12m_fundamental",
        "pd_12m_merton",
        "pd_12m",
        "distress_tier",
    ]
    valid = df[df["pd_12m"].notna()]

    print("\n--- Top 10 Highest-PD (Riskiest) Equities ---")
    print(valid.sort_values("pd_12m", ascending=False).head(10)[cols].to_string(index=False))

    print("\n--- Top 5 Lowest-PD (Safest) Equities ---")
    print(
        valid.sort_values(["pd_12m", "distance_to_default"], ascending=[True, False])
        .head(5)[cols]
        .to_string(index=False)
    )

    sample_tickers = ["JPM", "HDFCBANK.NS", "BAC", "SBIN.NS", "GS", "PLD", "GODREJPROP.NS", "O"]
    sample = df[df["ticker"].isin(sample_tickers)]
    if not sample.empty:
        print("\n--- Sample Banks & REITs (Template Guard Verification) ---")
        guard_cols = [
            "ticker",
            "market",
            "analysis_template",
            "is_template_guarded",
            "scoring_method",
            "shadow_notch",
            "shadow_rating",
            "distance_to_default",
            "pd_12m_merton",
            "pd_12m",
            "merton_status",
        ]
        print(sample[guard_cols].to_string(index=False))


def _print_spreads_summary(
    df: pd.DataFrame,
    dry_run: bool,
    output_path: Path,
    project_id: str,
) -> None:
    mode = (
        f"DRY-RUN (saved to {output_path})"
        if dry_run
        else f"MERGED ({project_id}.{TARGET_DATASET}.{SPREADS_TARGET_TABLE})"
    )
    print(f"\n=== Market Credit Spreads Run Complete | {mode} ===")
    baa_dates = df.loc[df["moodys_baa_10y_bps"].notna(), "trade_date"]
    oas_dates = df.loc[df["hy_oas_bps"].notna(), "trade_date"]
    print(
        f"Total rows: {len(df)} | "
        f"Moody's BAA10Y: {baa_dates.min()} -> {baa_dates.max()} ({len(baa_dates)} rows) | "
        f"ICE BofA HY OAS: {oas_dates.min()} -> {oas_dates.max()} ({len(oas_dates)} rows)"
    )

    print("\n--- Spread Regime Distribution ---")
    regimes = df["spread_regime"].fillna("WARMUP").value_counts().reset_index()
    regimes.columns = ["spread_regime", "count"]
    print(regimes.to_string(index=False))

    snap_cols = [
        "trade_date",
        "hy_oas_bps",
        "ig_oas_bps",
        "bbb_oas_bps",
        "hy_ig_spread_bps",
        "moodys_baa_10y_bps",
        "hy_oas_z_3y",
        "spread_regime",
    ]
    print("\n--- Latest 5 Trading Days Snapshot ---")
    print(df.tail(5)[snap_cols].to_string(index=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Batch credit-signals publisher for "
            "an8rok-labs.signals_credit.{v1_default_risk, v1_market_spreads}"
        )
    )
    parser.add_argument(
        "--project-id",
        default=os.environ.get("GCP_PROJECT_ID", DEFAULT_PROJECT_ID),
        help=f"GCP project ID (default: $GCP_PROJECT_ID or {DEFAULT_PROJECT_ID})",
    )
    parser.add_argument(
        "--location",
        default=DEFAULT_BQ_LOCATION,
        help=f"BigQuery dataset location (default: {DEFAULT_BQ_LOCATION})",
    )
    parser.add_argument(
        "--bundle-path",
        type=Path,
        default=REPO_ROOT / DEFAULT_BUNDLE_PATH,
        help="Path to frozen model_bundle.joblib",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read BigQuery inputs and score locally without writing to BigQuery",
    )
    parser.add_argument(
        "--dry-run-output",
        type=Path,
        default=REPO_ROOT / DEFAULT_DRY_RUN_PATH,
        help="Parquet output path for v1_default_risk when --dry-run is set",
    )
    parser.add_argument(
        "--spreads-dry-run-output",
        type=Path,
        default=REPO_ROOT / DEFAULT_SPREADS_DRY_RUN_PATH,
        help="Parquet output path for v1_market_spreads when --dry-run is set",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    df = run_publisher(
        project_id=args.project_id,
        location=args.location,
        bundle_path=args.bundle_path,
        dry_run=args.dry_run,
        dry_run_output=args.dry_run_output,
    )
    _print_summary(df, dry_run=args.dry_run, output_path=args.dry_run_output)

    spreads_df = publish_market_spreads(
        project_id=args.project_id,
        location=args.location,
        dry_run=args.dry_run,
        dry_run_output=args.spreads_dry_run_output,
    )
    _print_spreads_summary(
        spreads_df,
        dry_run=args.dry_run,
        output_path=args.spreads_dry_run_output,
        project_id=args.project_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
