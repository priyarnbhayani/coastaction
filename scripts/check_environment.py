"""Check Python and every applicable pinned version without network access."""
from pathlib import Path
import importlib.metadata
import sys

def check_environment(root: Path) -> list[str]:
    issues=[]
    if sys.version_info[:2] != (3,12):
        issues.append("Python 3.12 is required; recreate .venv with Python 3.12.")
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return issues+["The pinned environment is not installed (packaging is missing)."]
    for line in (root/"requirements.lock").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith((" ","#")): continue
        requirement=Requirement(line.rstrip(" \\"))
        if requirement.marker and not requirement.marker.evaluate(): continue
        try: installed=importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            issues.append(f"Missing: {requirement.name}{requirement.specifier}")
            continue
        if not requirement.specifier.contains(installed,prereleases=True):
            issues.append(f"Version mismatch: {requirement.name} {installed}; expected {requirement.specifier}")
    return issues

if __name__=="__main__":
    issues=check_environment(Path(__file__).resolve().parents[1])
    if issues:
        print("Environment check failed:")
        for issue in issues: print(" - "+issue)
        sys.exit(1)
    print("PASS: Python 3.12 and every applicable package match requirements.lock.")
