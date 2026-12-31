"""Dawna nazwa modułu aim_lang.text.editor, zostaje na czas przejścia."""

import sys

from aim_lang.text import editor

if __name__ == "__main__":
    raise SystemExit(editor.main())
sys.modules[__name__] = editor
