"""Entry point for Streamlit Community Cloud.

Streamlit Cloud looks for ``streamlit_app.py`` at the repository root, so this
thin wrapper runs the real app that lives under ``app/``.
"""

from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
runpy.run_path(str(ROOT / "app" / "streamlit_app.py"), run_name="__main__")
