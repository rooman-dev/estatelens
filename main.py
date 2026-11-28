"""EstateLens desktop app entry point: python main.py

The window itself lives in ui/main_window.py. This file used to be a full copy
of it, so changes to the GUI did not reach `python main.py`; now there is one copy.
"""

import sys

from ui.main_window import run_app

if __name__ == "__main__":
    sys.exit(run_app())
