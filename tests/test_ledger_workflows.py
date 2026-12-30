from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_ledger_workflows_pin_python_and_issue_delayed_slots():
    issue = (ROOT / ".github/workflows/ledger-issue.yml").read_text(encoding="utf-8")
    score = (ROOT / ".github/workflows/ledger-score.yml").read_text(encoding="utf-8")
    assert 'python-version: "3.14"' in issue
    assert 'python-version: "3.14"' in score
    assert 'cron: "17 19 * * *"' in issue
    assert 'cron: "17 9 * * *"' in issue
    assert "EVENT_NAME: ${{ github.event_name }}" in issue
    assert '--event "$EVENT_NAME"' in issue


def test_score_workflow_guards_missing_ledger_copies():
    workflow = (ROOT / ".github/workflows/ledger-score.yml").read_text(encoding="utf-8")
    assert 'if [ -f data/ledger/issued.csv ]; then' in workflow
    assert 'if [ -f data/ledger/observed.csv ]; then' in workflow


def test_issue_workflow_has_three_conditional_fresh_runner_attempts():
    workflow = (ROOT / ".github/workflows/ledger-issue.yml").read_text(encoding="utf-8")
    for name in ("attempt1:", "attempt2:", "attempt3:"):
        assert name in workflow
    assert workflow.count("runs-on: ubuntu-24.04") == 3
    assert workflow.count("group: forecast-ledger") == 1
    assert workflow.count("run: sleep 240") == 2
    assert "needs.attempt1.outputs.issued != 'true'" in workflow
    assert "needs.attempt2.outputs.issued != 'true'" in workflow
    assert "--final --max-snapshot-age-hours 8" in workflow


def test_score_workflow_validates_observed_csv_before_commit():
    workflow = (ROOT / ".github/workflows/ledger-score.yml").read_text(encoding="utf-8")
    assert "Validate observed.csv" in workflow
    assert "fewer rows" in workflow
    assert "csv.reader" in workflow
