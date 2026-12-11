"""ASCII-only Streamlit entry script for AppTest.

Renders one page of the application, chosen by the ``NIDS_PAGE_MODULE`` environment variable.
Kept ASCII-only and driven with ``AppTest.from_file`` so Streamlit's script reader never has to decode
the French (non-ASCII) page sources itself; those are imported through Python's normal UTF-8 import
machinery instead.
"""

import importlib
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

module = importlib.import_module(os.environ["NIDS_PAGE_MODULE"])
module.render()
