from pathlib import Path


ROOT = Path(__file__).parents[1]


def _requirement_names(path: Path) -> set[str]:
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-r")):
            continue
        names.add(line.split("=")[0].split("<")[0].strip().lower().replace("_", "-"))
    return names


def test_root_requirements_are_runtime_only_with_model_compatibility_pins():
    content = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    runtime = _requirement_names(ROOT / "requirements.txt")
    assert {"streamlit", "pandas", "numpy", "scikit-learn", "lightgbm", "joblib", "requests", "pyarrow"} <= runtime
    assert not {"shap", "matplotlib", "openpyxl", "pytest"} & runtime
    for pin in ("numpy==2.5.4", "scikit-learn==1.9.1", "lightgbm==4.7.0", "joblib==1.6.0"):
        assert pin in content


def test_training_and_dev_requirements_add_only_non_runtime_tools():
    train = (ROOT / "requirements-train.txt").read_text(encoding="utf-8")
    dev = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in train
    assert "openpyxl==" in train and "shap==" in train and "matplotlib==" in train
    assert "-r requirements-train.txt" in dev and "pytest==" in dev
