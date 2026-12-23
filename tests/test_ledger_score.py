from datetime import date, datetime, timezone

from src.data.score_ledger import fetch_monitor_day, active_monitors, default_target_date


class Response:
    status_code = 200
    headers = {}
    def raise_for_status(self):
        pass
    def json(self):
        return {"meta": {"found": 17}, "results": [
            {"period": {"datetimeTo": {"local": f"2026-12-22T{hour:02}:00:00+06:00"}}, "value": 10 + hour}
            for hour in range(17)
        ]}


class Session:
    def __init__(self): self.calls = []
    def get(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return Response()


def test_monitor_day_with_too_few_hours_keeps_only_count_and_status():
    session = Session()
    row = fetch_monitor_day(session, {"monitor_id": "55", "monitor": "sample", "provider": "AirGradient", "license": "CC BY 4.0", "units": "µg/m³", "attribution": "OpenAQ"}, date(2026, 12, 22), "mock-key")
    assert row["valid_hours"] == 17
    assert row["daily_mean_ug_m3"] == ""
    assert row["status"] == "too_few_hours"
    assert session.calls[0][1]["headers"]["X-API-Key"] == "mock-key"


def test_active_monitor_selection_uses_recent_nonempty_records():
    monitors = active_monitors({"locations": [
        {"sensor_id": 1, "latest_measurement": "2026-12-22", "hourly_values_in_query": 5, "location": "A"},
        {"sensor_id": 2, "latest_measurement": None, "hourly_values_in_query": 0, "location": "B"},
    ]})
    assert [monitor["monitor_id"] for monitor in monitors] == ["1"]


def test_default_target_date_uses_previous_dhaka_day_at_utc_schedule():
    # 18:20 UTC is 00:20 the next calendar day in Dhaka.
    now = datetime(2026, 12, 22, 18, 20, tzinfo=timezone.utc)
    assert default_target_date(now) == date(2026, 12, 22)
