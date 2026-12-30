# backtalk: talk to your Claude Code agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Session log — terminal print + timestamped append to logs/backtalk.log.

Exists because the hardest voice bug ever hit here (the off-by-one
interrupt desync) had to be diagnosed from source, because the session
only printed to a terminal window nobody saved. Every load-bearing line
([you], replies, interrupts, drain/rebuild events, TTS fallbacks) goes
through log() so the next gremlin comes with receipts.
"""
import datetime
import sys
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "backtalk.log"


def _init_console():
    """Ask a Windows console for UTF-8 before anything is printed at it.

    Windows consoles default to a legacy codepage (cp1252 on a UK/US
    install), so a UTF-8 em-dash arrives as mojibake: the startup banner
    rendered as "[backtalk] up a<TM>" instead of "up --". Fixing the
    banner's own characters would not have been a fix, because the
    agent's REPLIES are printed here too and can contain anything at all.

    errors="replace" on the streams means a character the terminal
    genuinely cannot draw degrades to "?" rather than raising mid
    sentence and taking the voice down. No-ops everywhere but Windows.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass
    _quick_edit_off()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_QUICK_EDIT = 0x0040        # ENABLE_QUICK_EDIT_MODE
_EXTENDED_FLAGS = 0x0080    # ENABLE_EXTENDED_FLAGS


def _quick_edit_off():
    """Stop a click in a classic Windows console from freezing the voice.

    With QuickEdit on, a click inside the window starts a text selection,
    and while a selection is open Windows holds up every program that
    writes to that console. This one writes from the thread that runs the
    whole conversation, so one stray click stalls everything, silently,
    until Enter or Esc is pressed in that window.

    QuickEdit is switched off for this console and nothing else in its
    mode is touched. Text can still be selected from the window's own
    menu (Edit, Mark). The mode it had is put back at exit, so a terminal
    that launched the voice line is left the way it was found.

    Only called on Windows. Never raises: with no real console behind
    stdin (a pipe, a file) there is nothing to change."""
    try:
        import atexit
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetStdHandle.argtypes = [wintypes.DWORD]
        k32.GetStdHandle.restype = wintypes.HANDLE
        k32.GetConsoleMode.argtypes = [wintypes.HANDLE,
                                       ctypes.POINTER(wintypes.DWORD)]
        k32.GetConsoleMode.restype = wintypes.BOOL
        k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetConsoleMode.restype = wintypes.BOOL
        stdin = k32.GetStdHandle(-10)              # STD_INPUT_HANDLE
        mode = wintypes.DWORD()
        if not k32.GetConsoleMode(stdin, ctypes.byref(mode)):
            return
        had = mode.value
        if not had & _QUICK_EDIT:
            return
        # Windows only honours a QuickEdit change that comes with the
        # extended-flags bit set.
        if k32.SetConsoleMode(stdin, (had & ~_QUICK_EDIT) | _EXTENDED_FLAGS):
            atexit.register(k32.SetConsoleMode, stdin,
                            had | _EXTENDED_FLAGS)
    except Exception:
        pass


_init_console()


def log(line: str):
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        # Last resort if the console refused UTF-8: readable beats fatal.
        try:
            print(line.encode("ascii", "replace").decode("ascii"), flush=True)
        except Exception:
            pass
    except Exception:
        pass  # a window that is gone must not cost the line its place in the file
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        # encoding pinned on purpose. The default is the platform's, which
        # on Windows is that same legacy codepage -- so the log file kept
        # its own permanently corrupted copy of every line the console had
        # already mangled, and the receipts this module exists to produce
        # were unreadable exactly where they were most needed.
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
    except Exception:
        pass  # a broken log file must never take the voice down
