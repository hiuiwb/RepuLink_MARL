"""Training entrypoint for reporting_accountability_game."""

import sys

from experiments.common.train import main


if __name__ == "__main__":
    if "--game" not in sys.argv:
        sys.argv[1:1] = ["--game", "reporting_accountability_game"]
    main()

