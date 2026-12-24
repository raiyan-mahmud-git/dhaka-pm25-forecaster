import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from src.data.score_ledger import fetch_monitor_day


FIXTURE = Path(__file__).parent / "fixtures" / "openaq_hours_sample.json"


def test_real_openaq_hour_starts_and_daily_mean():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8-sig"))

    class Response:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            pass

        def json(self):
            return payload

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    starts = {
        item["period"]["datetimeFrom"]["local"][11:13]
        for item in payload["results"]
    }
    assert {"00", "23"} <= starts
    assert len(starts) == 19
    total = sum(Decimal(str(item["value"])) for item in payload["results"])
    assert total == Decimal("3883.0")
    row = fetch_monitor_day(Session(), {"monitor_id": "17769322"}, date(2026, 12, 8), "mock")
    assert row["status"] == "ok"
    assert row["valid_hours"] == 19
    assert abs(row["daily_mean_ug_m3"] - float(total / len(starts))) < 1e-9
