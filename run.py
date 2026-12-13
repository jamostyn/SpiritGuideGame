"""What the packaged app (and `python run.py`) starts: the same game as `python -m spirit_guide`, with
the packaged app's output sent to the game log in the data folder first (it has no Terminal)."""

import sys

from spirit_guide import frozen
from spirit_guide.__main__ import main
from spirit_guide.data_folder import log_file

if __name__ == "__main__":
    frozen.send_output_to_log(log_file())
    sys.exit(main())
