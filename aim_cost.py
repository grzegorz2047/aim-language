"""Dawna nazwa modułu aim_lang.tools.cost, zostaje na czas przejścia."""

import sys

from aim_lang.tools import cost

if __name__ == "__main__":
    raise SystemExit(cost.main())
sys.modules[__name__] = cost
