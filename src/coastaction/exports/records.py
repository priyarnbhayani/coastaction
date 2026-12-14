from pathlib import Path
from datetime import datetime, timezone
import hashlib, importlib.metadata, json, platform, subprocess, uuid

PACKAGES = ["copernicusmarine", "xarray", "streamlit", "plotly", "numpy", "scipy", "pydantic", "pandas", "h5netcdf", "reportlab"]

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def canonical_hash(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

def create_run_dir(root: Path) -> Path:
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:10]
    result = root / tag
    result.mkdir(parents=True, exist_ok=False)
    return result

def environment(root: Path) -> dict:
    commit = None
    dirty = None
    try:
        repository = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip())
        if repository.resolve() != root.resolve():
            raise FileNotFoundError("This extracted project is not its own Git checkout.")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    versions = {}
    for package in PACKAGES:
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    paths = list((root / "src").rglob("*.py")) + list((root / "scripts").glob("*.py"))
    paths += [root / p for p in ("streamlit_app.py", "pyproject.toml", "requirements.lock", "uv.lock",
                                "config/mission.json", "config/sources.json", "config/alignment.json", "config/features.json",
                                "config/evaluation.json", "config/planner.json", "config/adaptive.json")]
    sources = {str(p.relative_to(root)).replace("\\", "/"): digest(p) for p in sorted(paths) if p.is_file()}
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "source_sha256": canonical_hash(sources), "source_files": sources,
            "requirements_sha256": digest(root / "requirements.lock"), "source_commit": commit,
            "source_dirty": dirty}
