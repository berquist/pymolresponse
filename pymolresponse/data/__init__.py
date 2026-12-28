from importlib.resources import files
from pathlib import Path


_datadir = files("pymolresponse.data")
# The data are opened by filename, so they must be on a real filesystem.
assert isinstance(_datadir, Path)
COORDDIR = _datadir / "coords"
REFDIR = _datadir / "reference"

del _datadir
del files
del Path
