"""Build reports/openaq_comparison.json from OpenAQ using a private API key.

Run with OPENAQ_API_KEY configured in the environment or Streamlit secrets.
The key is passed only in an HTTP header and is never emitted in reports,
logs, or exception text. If absent, a status-only report is written.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.openaq_validation import exception_status, get_openaq_api_key, run_openaq_comparison
from src.config import REPORTS_DIR


def report_quality(report: dict) -> dict[str, int]:
    locations = report.get("locations", [])
    return {
        "monitors_with_data": sum(int(location.get("hourly_values_in_query", 0) or 0) > 0 for location in locations),
        "total_monitor_hours": sum(int(location.get("hourly_values_in_query", 0) or 0) for location in locations),
        "incomplete_flags": sum(
            bool((location.get("pagination") or {}).get("incomplete")
                 or (location.get("pagination") or {}).get("truncated"))
            for location in locations
        ),
    }


def _candidate_is_at_least_as_good(candidate: dict, existing: dict) -> bool:
    if candidate.get("status") not in {"ok", "no_hourly_pm25"}:
        return False
    new_quality, old_quality = report_quality(candidate), report_quality(existing)
    return (
        new_quality["monitors_with_data"] >= old_quality["monitors_with_data"]
        and new_quality["total_monitor_hours"] >= old_quality["total_monitor_hours"]
        and new_quality["incomplete_flags"] <= old_quality["incomplete_flags"]
    )


def main() -> int:
    key = get_openaq_api_key()
    if not key:
        result = {
            "status": "needs_api_key",
            "generated_at_utc": None,
            "source": "OpenAQ API v3",
            "message": "OPENAQ_API_KEY is not configured. Set it locally and rerun python -m src.models.build_openaq_comparison.",
            "locations": [],
        }
        code = 2
    else:
        try:
            result = run_openaq_comparison(key)
            result["generated_at_utc"] = __import__("pandas").Timestamp.now(tz="UTC").isoformat()
            result["status"] = result.get("status", "ok")
            result["source"] = "OpenAQ API v3"
            code = 0 if result["status"] in {"ok", "no_hourly_pm25", "no_locations"} else 1
        except Exception as exc:
            # No request text, headers, or local variables are written to the report.
            result = {
                "status": "failed",
                "generated_at_utc": __import__("pandas").Timestamp.now(tz="UTC").isoformat(),
                "source": "OpenAQ API v3",
                "status_block": {"report_assembly_error": exception_status(exc, stage="report_assembly", api_key=key)},
                "locations": [],
            }
            code = 1
        finally:
            key = None
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "openaq_comparison.json"
    candidate_path = REPORTS_DIR / "openaq_comparison.candidate.json"
    candidate_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote candidate {candidate_path} (status={result['status']}, locations={len(result.get('locations', []))})")

    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            existing = None
        if existing is None:
            print("Kept existing report: it could not be parsed safely; candidate remains available for review.")
        elif not _candidate_is_at_least_as_good(result, existing):
            old_quality, new_quality = report_quality(existing), report_quality(result)
            print(
                "Kept existing report: candidate coverage is not better or equal "
                f"(monitors {new_quality['monitors_with_data']}/{old_quality['monitors_with_data']}, "
                f"hours {new_quality['total_monitor_hours']}/{old_quality['total_monitor_hours']}, "
                f"incomplete {new_quality['incomplete_flags']}/{old_quality['incomplete_flags']}); "
                "candidate remains available for review."
            )
        else:
            candidate_path.replace(path)
            print(f"Promoted candidate report to {path} (coverage is better or equal).")
    else:
        candidate_path.replace(path)
        print(f"Promoted candidate report to {path} (no prior report existed).")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
