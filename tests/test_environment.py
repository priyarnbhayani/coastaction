from pathlib import Path
import importlib.util
import importlib.metadata
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("check_environment",ROOT/"scripts/check_environment.py")
checker=importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

def test_exact_installed_versions_match():
    assert checker.check_environment(ROOT)==[]

def test_drift_is_reported_with_expected_version(monkeypatch):
    original=importlib.metadata.version
    monkeypatch.setattr(importlib.metadata,"version",lambda p:"0.0.0" if p=="xarray" else original(p))
    assert any("Version mismatch: xarray" in issue for issue in checker.check_environment(ROOT))

def test_missing_dependency_is_reported(monkeypatch):
    original=importlib.metadata.version
    def missing(package):
        if package=="copernicusmarine": raise importlib.metadata.PackageNotFoundError(package)
        return original(package)
    monkeypatch.setattr(importlib.metadata,"version",missing)
    assert any("Missing: copernicusmarine" in issue for issue in checker.check_environment(ROOT))
