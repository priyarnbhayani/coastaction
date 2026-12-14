"""Cache successful UI checks until a dependent file changes on disk."""
from pathlib import Path
import streamlit as st
from coastaction.data.cache import verify_case
from coastaction.evidence.case import verify_alignment
from coastaction.evidence.candidate_case import verify_candidate_case
from coastaction.evaluation.freeze import verify_frozen
from coastaction.exports.records import environment


def dependency_signature(root: Path, case: Path):
    # Include original, processed and run files plus the code used to verify
    # them. A changed size or modification time causes the checksum and
    # source-to-output checks to run again on the next app rerun.
    folders = (case, root/"data/raw"/case.name, root/"data/processed"/case.name,
               root/"src/coastaction", root/"config")
    paths = []
    for folder in folders:
        if folder.exists():
            paths.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    lock = root/"requirements.lock"
    if lock.exists(): paths.append(lock)
    return tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(paths))


@st.cache_data(show_spinner=False)
def cached_case(root,case,signature):
    return verify_case(Path(root),Path(case))


@st.cache_data(show_spinner=False)
def cached_alignment(run,case,signature):
    return verify_alignment(Path(run),Path(case))


@st.cache_data(show_spinner=False)
def cached_candidates(root,case,run,signature):
    return verify_candidate_case(Path(root),Path(case),Path(run))


@st.cache_data(show_spinner=False)
def cached_evaluation(root,case,run,signature):
    return verify_frozen(Path(root),Path(case),Path(run))


@st.cache_data(show_spinner=False)
def cached_environment(root,signature):
    return environment(Path(root))
