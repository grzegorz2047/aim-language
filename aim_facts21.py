"""Dawna nazwa modułu aim_lang.assistant.facts, zostaje na czas przejścia."""

import sys

from aim_lang.assistant import facts

sys.modules[__name__] = facts
