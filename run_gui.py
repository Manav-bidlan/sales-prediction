"""Launch the sales prediction GUI from the project root."""
import os
import runpy

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
os.chdir(_SRC)
runpy.run_path(os.path.join(_SRC, "gui.py"), run_name="__main__")
