#!/usr/bin/env python3
"""Study commands of the paper; a thin wrapper around yieldfamily.core.

    python fivep_fit.py demo         # 5P on exact data
    python fivep_fit.py multistart   # 5P against 200 random starts
    python fivep_fit.py select       # which member AICc picks on synthetic data
    python fivep_fit.py fit my.csv   # all members on a two-column CSV
    python fivep_fit.py window       # selection against window width and noise
    python fivep_fit.py dump         # every member's fit per synthetic data set

The scripts in scripts/ import this module as `fivep_fit`.
"""

import yieldfamily.core as _core

globals().update({k: v for k, v in vars(_core).items() if not k.startswith("__")})

if __name__ == "__main__":
    _core.main()
