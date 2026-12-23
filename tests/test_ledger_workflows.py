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
