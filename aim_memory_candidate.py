"""Dawna nazwa modułu aim_lang.chat.candidate, zostaje na czas przejścia."""

import sys

from aim_lang.chat import candidate

sys.modules[__name__] = candidate
