from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from coastaction.ui.portfolio import render_demo
from coastaction.ui.workspace import render

if "workspace" in st.query_params:
    render(ROOT)
else:
    render_demo(ROOT)
