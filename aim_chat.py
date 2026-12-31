"""Dawna nazwa modułu aim_lang.chat.session, zostaje na czas przejścia."""

import sys

from aim_lang.chat import session

sys.modules[__name__] = session
