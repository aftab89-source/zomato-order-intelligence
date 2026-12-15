# Starter file for Streamlit Cloud: runs the main dashboard.py
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parent.parent / "dashboard.py"), run_name="__main__")
