import os,sys
from pathlib import Path
os.execv(sys.executable,[sys.executable,"-u",str(Path(__file__).with_name("simple_runner.py")),*sys.argv[1:]])
