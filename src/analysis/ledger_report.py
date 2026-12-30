"""Summarize operational forecast errors against each monitor's own daily data."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.config import ROOT_DIR

MIN_DAYS = 30
LOCAL = ZoneInfo("Asia/Dhaka")


def _network(provider: str) -> str:
    if "airgradient" in str(provider).casefold():
        return "AirGradient-provider DPHI-C2AHR"
    return str(provider or "Unknown provider")


def _paired_ci(frame: pd.DataFrame, *, draws: int, seed: int) -> list[float] | None:
    days = frame["target_date"].unique()
    if len(days) < MIN_DAYS:
        return None
    rng = np.random.default_rng(seed)
    grouped = {day: frame.loc[frame["target_date"] == day, "delta"].to_numpy(float) for day in days}
    values = np.empty(draws)
    for i in range(draws):
        chosen = rng.choice(days, size=len(days), replace=True)
        values[i] = np.mean(np.concatenate([grouped[day] for day in chosen]))
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def _filter_issued(issued: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    excluded = {"manual": 0}
    keep = []
    for _, row in issued.iterrows():
        flags = {flag.strip().casefold() for flag in str(row.get("flags", "")).replace(",", ";").split(";") if flag.strip()}
        if "manual" in flags:
            excluded["manual"] += 1
            keep.append(False)
            continue
        keep.append(True)
    return issued.loc[keep].copy(), excluded


def _timing(row: pd.Series, horizon: int) -> tuple[float, bool]:
    stamp = pd.to_datetime(row.get("issued_at_utc"), errors="coerce", utc=True)
    if pd.isna(stamp):
        stamp = pd.to_datetime(row.get("issued_at_local"), errors="coerce", utc=True)
    target = pd.to_datetime(row.get(f"target_date_{horizon}h"), errors="coerce")
    if pd.isna(stamp) or pd.isna(target):
        return float("nan"), False
    local = stamp.tz_convert(LOCAL)
    after_start = local >= pd.Timestamp(target.date(), tz=LOCAL)
    delay = pd.to_numeric(row.get("issue_delay_hours"), errors="coerce")
    if pd.isna(delay):
        first_target = pd.to_datetime(row.get("target_date_24h"), errors="coerce")
        try:
            hour, minute = map(int, str(row["nominal_slot"]).split(":"))
            nominal = pd.Timestamp(first_target.date() - timedelta(days=1), tz=LOCAL) + pd.Timedelta(hours=hour, minutes=minute)
            delay = (local - nominal).total_seconds() / 3600
        except (KeyError, TypeError, ValueError, AttributeError):
            return float("nan"), after_start
    return float(delay), after_start


def _missed_slots(issued: pd.DataFrame, slot: str, valid: pd.DataFrame, as_of: datetime, *, horizon: int = 24) -> int:
    date_col = f"target_date_{horizon}h"
    days_ahead = horizon // 24
    dates_24 = pd.to_datetime(issued.get("target_date_24h", pd.Series(dtype=str)), errors="coerce").dropna()
    if not dates_24.empty:
        first = dates_24.min().date() - timedelta(days=1)
    else:
        dates_h = pd.to_datetime(issued.get(date_col, pd.Series(dtype=str)), errors="coerce").dropna()
        if dates_h.empty:
            return 0
        first = dates_h.min().date() - timedelta(days=days_ahead)
    local_now = pd.Timestamp(as_of).tz_convert(LOCAL)
    hour, minute = map(int, slot.split(":"))
    expected = set()
    day = first
    while day <= local_now.date():
        if pd.Timestamp(day, tz=LOCAL) + pd.Timedelta(hours=hour, minutes=minute) <= local_now:
            expected.add((day + timedelta(days=days_ahead)).isoformat())
        day += timedelta(days=1)
    present = set(valid.get(date_col, pd.Series(dtype=str)).dropna())
    return len(expected - present)


def issuance_summary(issued: pd.DataFrame, *, as_of: datetime | None = None) -> dict:
    """Summarize issuance independently of monitor observations."""
    as_of = as_of or datetime.now(timezone.utc)
    rows, excluded = _filter_issued(issued)
    if "target_date_24h" in rows:
        rows["target_date_24h"] = pd.to_datetime(rows["target_date_24h"], errors="coerce").dt.strftime("%Y-%m-%d")
    statuses = rows.get("status", pd.Series(dtype=str)).fillna("unknown").value_counts()
    forecasts = rows.loc[rows.get("status", pd.Series(index=rows.index, dtype=str)).eq("issued")].copy()
    flags = forecasts.get("flags", pd.Series(index=forecasts.index, dtype=str)).fillna("").astype(str)
    aged = int(flags.str.contains(r"(?:^|[;,])\s*snapshot_aged\s*(?:$|[;,])", case=False, regex=True).sum())
    timing = [_timing(row, 24) for _, row in forecasts.iterrows()]
    delays = pd.Series([value[0] for value in timing], index=forecasts.index, dtype=float)
    bins = {"up_to_3h": int(delays.le(3).sum()), "3_to_8h": int((delays.gt(3) & delays.le(8)).sum()),
            "above_8h": int(delays.gt(8).sum()), "unknown": int(delays.isna().sum())}
    valid = forecasts.loc[[not value[1] for value in timing]]
    missed = 0
    for slot in ("01:00", "15:00"):
        slot_rows = valid.loc[valid.get("nominal_slot", pd.Series(index=valid.index, dtype=str)).eq(slot)]
        missed += _missed_slots(rows, slot, slot_rows, as_of)
    stamps = pd.to_datetime(forecasts.get("issued_at_utc", pd.Series(index=forecasts.index, dtype=str)), errors="coerce", utc=True)
    if stamps.isna().any() and "issued_at_local" in forecasts:
        fallback = pd.to_datetime(forecasts["issued_at_local"], errors="coerce", utc=True)
        stamps = stamps.fillna(fallback)
    last = stamps.max()
    return {"issued_count": len(forecasts), "status_counts": {str(k): int(v) for k, v in statuses.items()},
            "aged_snapshot_count": aged, "delay_counts": bins, "missed_slot_count": missed,
            "manual_excluded": excluded["manual"],
            "last_issued_local": None if pd.isna(last) else last.tz_convert(LOCAL).isoformat()}


def report_from_frames(issued: pd.DataFrame, observed: pd.DataFrame, *, min_days: int = MIN_DAYS, draws: int = 2000, seed: int = 42, as_of: datetime | None = None) -> dict:
    as_of = as_of or datetime.now(timezone.utc)
    issued = issued.copy()
    observed = observed.copy()
    for frame in (issued, observed):
        if "target_date" in frame:
            frame["target_date"] = pd.to_datetime(frame["target_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    issued, excluded_counts = _filter_issued(issued)
    if not issued.empty:
        issued["target_date_24h"] = pd.to_datetime(issued["target_date_24h"], errors="coerce").dt.strftime("%Y-%m-%d")
        issued["target_date_48h"] = pd.to_datetime(issued["target_date_48h"], errors="coerce").dt.strftime("%Y-%m-%d")
    aged_count = 0
    issue_status_counts: dict[str, int] = {}
    if not issued.empty:
        issue_status_counts = {str(status): int(count) for status, count in issued["status"].fillna("unknown").astype(str).value_counts().items()}
        aged_count = int(issued.loc[issued["status"].eq("issued"), "flags"].fillna("").astype(str).str.contains(r"(?:^|[;,])\s*snapshot_aged\s*(?:$|[;,])", case=False, regex=True).sum()) if "flags" in issued else 0
    output = {"status": "ok", "minimum_days_for_interpretation": min_days, "excluded_forecasts": excluded_counts, "issue_status_counts": issue_status_counts, "inference_failed_count": issue_status_counts.get("inference_failed", 0), "aged_snapshot_forecasts": aged_count, "comparison_note": "Errors are calculated within each monitor against its own observations; monitor level differences are not compared.", "horizons": {}}
    for horizon in (24, 48):
        forecast_date_col = f"target_date_{horizon}h"
        point_col, base_col = f"forecast_{horizon}h_mean", f"seasonal_{horizon}h_mean"
        lower_col, upper_col = f"forecast_{horizon}h_lower", f"forecast_{horizon}h_upper"
        horizon_out = {}
        for slot in sorted(set(issued.get("nominal_slot", pd.Series(dtype=str)).dropna().astype(str)) | {"01:00", "15:00"}):
            forecasts = issued.loc[issued.get("nominal_slot", pd.Series(index=issued.index, dtype=str)).astype(str) == slot].copy() if not issued.empty else pd.DataFrame()
            if not forecasts.empty:
                forecasts = forecasts.loc[forecasts["status"].eq("issued")].copy()
            after_target_count = 0
            if not forecasts.empty:
                timing = [_timing(row, horizon) for _, row in forecasts.iterrows()]
                forecasts["_delay"] = [item[0] for item in timing]
                forecasts["_after_start"] = [item[1] for item in timing]
                after_target_count = int(forecasts["_after_start"].sum())
                forecasts = forecasts.loc[~forecasts["_after_start"]].copy()
            if not forecasts.empty:
                sort_col = "issued_at_utc" if "issued_at_utc" in forecasts else None
                if sort_col:
                    forecasts = forecasts.sort_values(sort_col, kind="stable")
                forecasts = forecasts.drop_duplicates(subset=["nominal_slot", forecast_date_col], keep="first")
            if forecasts.empty:
                forecasts = pd.DataFrame(columns=list(dict.fromkeys(["target_date_24h", forecast_date_col, "status", point_col, base_col, lower_col, upper_col, "nominal_slot", "issued_at_utc", "_delay"])))
            forecasts["_delay"] = pd.to_numeric(forecasts["_delay"], errors="coerce")
            forecasts["delay_group"] = pd.cut(
                forecasts["_delay"], bins=[float("-inf"), 3, 8, float("inf")],
                labels=["up_to_3h", "3_to_8h", "above_8h"]
            ).astype(object).fillna("unknown")
            missed_slots = _missed_slots(issued, slot, forecasts, as_of, horizon=horizon)
            obs = observed.copy()
            if not obs.empty and {"target_date", "monitor_id"}.issubset(obs.columns):
                obs["_monitor_key"] = obs["monitor_id"].astype(str)
                obs = obs.drop_duplicates(subset=["target_date", "_monitor_key"], keep="last").drop(columns="_monitor_key")
            joined = obs.merge(forecasts, left_on="target_date", right_on=forecast_date_col, how="left", suffixes=("", "_forecast")) if not obs.empty else pd.DataFrame()
            if not joined.empty:
                joined["network"] = joined["provider"].map(_network)
                joined["missing_forecast"] = joined.get("status_forecast", pd.Series(index=joined.index, dtype=object)).ne("issued") | joined[point_col].isna()
                good_all = joined.loc[(joined["status"] == "ok") & ~joined["missing_forecast"]].copy()
                good_all["observed"] = pd.to_numeric(good_all["daily_mean_ug_m3"], errors="coerce")
                good_all["model"] = pd.to_numeric(good_all[point_col], errors="coerce")
                good_all["baseline"] = pd.to_numeric(good_all[base_col], errors="coerce")
                good_all["delta"] = (good_all["model"] - good_all["observed"]).abs() - (good_all["baseline"] - good_all["observed"]).abs()
                good_all = good_all.loc[np.isfinite(good_all["delta"])].copy()
                good = good_all
                good["weather_source_group"] = good.get("weather_source", pd.Series(index=good.index, dtype=object)).fillna("unknown").replace("", "unknown")
                flags = good.get("flags", pd.Series(index=good.index, dtype=object)).fillna("").astype(str)
                good["snapshot_age_group"] = flags.str.contains(r"(?:^|[;,])\s*snapshot_aged\s*(?:$|[;,])", case=False, regex=True).map({True: "snapshot_aged", False: "fresh"})
                low = pd.to_numeric(good[lower_col], errors="coerce")
                high = pd.to_numeric(good[upper_col], errors="coerce")
                good["covered"] = (good["observed"] >= low) & (good["observed"] <= high)
            else:
                good = pd.DataFrame(columns=["target_date", "network", "delta", "covered"])
                good_all = good
            missing_count = int(joined["missing_forecast"].sum()) if not joined.empty else int(len(obs))

            def summarize(part: pd.DataFrame, key: str, h: int = horizon) -> dict:
                days = int(part["target_date"].nunique()) if not part.empty else 0
                ready = days >= min_days
                mean_delta = float(part["delta"].mean()) if ready else None
                if mean_delta is not None and not np.isfinite(mean_delta):
                    mean_delta = None
                cov = float(part["covered"].mean() * 100) if ready else None
                if cov is not None and not np.isfinite(cov):
                    cov = None
                return {"status": "ready" if ready else "collecting", "days_scored": days, "monitor_days_scored": int(len(part)), "mae_difference_model_minus_seasonal": mean_delta, "paired_day_clustered_95pct_ci": _paired_ci(part, draws=draws, seed=seed + h + len(key)) if ready else None, "range_coverage_pct": cov}

            by_delay = {}
            for label in ("up_to_3h", "3_to_8h", "above_8h", "unknown"):
                part = good_all.loc[good_all["delay_group"].eq(label)] if "delay_group" in good_all else good_all
                by_delay[label] = {**summarize(part, label), "issued_count": int(forecasts["delay_group"].eq(label).sum())}
            good = good.loc[good["delay_group"].eq("up_to_3h")].copy() if "delay_group" in good else good
            groups = {"pooled": good}
            if not good.empty:
                for network, data in good.groupby("network"):
                    groups[f"network:{network}"] = data
                for monitor_id, data in good.groupby("monitor_id"):
                    groups[f"monitor:{monitor_id}"] = data
            summaries = {name: summarize(frame, name) for name, frame in groups.items()}
            by_weather_source = {str(source): summarize(data, f"weather:{source}") for source, data in good.groupby("weather_source_group")} if not good.empty else {}
            snapshot_groups = {
                label: summarize(good.loc[good["snapshot_age_group"] == label], f"snapshot:{label}")
                for label in ("fresh", "snapshot_aged")
            }
            monthly = []
            if not good.empty:
                good["month"] = good["target_date"].str[:7]
                for month, data in good.groupby("month"):
                    days = int(data["target_date"].nunique())
                    monthly.append({"month": month, "monitor_days": int(len(data)), "days": days, "coverage_pct": round(float(data["covered"].mean() * 100), 2), "flag": "fewer_than_20_days" if days < 20 else None})
            horizon_out[slot] = {"summaries": summaries, "by_weather_source": by_weather_source, "by_snapshot_age": snapshot_groups,
                                 "by_issue_delay": by_delay, "headline_count": int(forecasts["delay_group"].eq("up_to_3h").sum()),
                                 "late_count": int(forecasts["delay_group"].isin(["3_to_8h", "above_8h"]).sum()),
                                 "missed_slot_count": missed_slots, "excluded_after_target_count": after_target_count,
                                 "coverage_by_month": monthly, "missing_forecast_count": missing_count}
        output["horizons"][f"{horizon}h"] = horizon_out
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--issued", type=Path, default=ROOT_DIR / "data/ledger/issued.csv")
    parser.add_argument("--observed", type=Path, default=ROOT_DIR / "data/ledger/observed.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.issued.exists() or not args.observed.exists():
        result = {"status": "collecting", "message": "No complete operational ledger data yet."}
    else:
        result = report_from_frames(pd.read_csv(args.issued), pd.read_csv(args.observed))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
