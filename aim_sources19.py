"""Dawna nazwa modułu aim_lang.assistant.sources, zostaje na czas przejścia."""

import sys

from aim_lang.assistant import sources

sys.modules[__name__] = sources
