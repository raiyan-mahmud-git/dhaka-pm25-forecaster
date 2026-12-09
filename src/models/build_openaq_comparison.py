"""Build reports/openaq_comparison.json from OpenAQ using a private API key.

Run with OPENAQ_API_KEY configured in the environment or Streamlit secrets.
The key is passed only in an HTTP header and is never emitted in reports,
logs, or exception text. If absent, a status-only report is written.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.openaq_validation import get_openaq_api_key, run_openaq_comparison
from src.config import REPORTS_DIR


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
            code = 0
        except Exception as exc:
            # Request exceptions may contain request metadata; keep only class.
            result = {
                "status": "fetch_error",
                "generated_at_utc": __import__("pandas").Timestamp.now(tz="UTC").isoformat(),
                "source": "OpenAQ API v3",
                "error_type": type(exc).__name__,
                "locations": [],
            }
            code = 1
        finally:
            key = None
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "openaq_comparison.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {path} (status={result['status']}, locations={len(result.get('locations', []))})")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
