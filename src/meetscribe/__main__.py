"""`python -m meetscribe`, the same entry point as the `meetscribe` script."""

import sys

from meetscribe.cli import main

if __name__ == "__main__":
    sys.exit(main())
