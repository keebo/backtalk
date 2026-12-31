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
"""One lock serializing every real MLX/Metal GPU call across backtalk's
three local-model subsystems — mouth.py's Kokoro TTS, ears.py's Whisper
STT, and local_llm.py's Rosa — added 2026-11-18 after a live crash
(SIGABRT / MTLReleaseAssertionFailure, Apple's Metal driver aborting the
whole process) traced to two of these hitting MLX's Metal backend
concurrently from different threads. MLX's GPU dispatch is not
thread-safe on its own.

Before this, each module held its OWN separate threading.Lock, and each
one only guarded that module's one-time model-load step — the actual,
repeated inference call (generate/transcribe) that runs continuously
during live operation was completely unsynchronized against the other
two subsystems. This is what closes that gap, for the hot path only
(see mlx_guard below); each module's own load-time lock is untouched,
since the one-time startup load isn't where the race was ever observed.

Acquired with a bounded timeout rather than a plain blocking `with`, on
purpose: mouth.py's own model.generate() is a known, documented stall
risk (can hang with no exception at all — see mouth.py's
_stream_kokoro_mlx docstring). A plain lock would let one stalled call
permanently wedge every future MLX call across the whole process,
forever, since the thread holding it is stuck inside a call that never
returns to release it. Acquiring with a timeout means a caller that
can't get the lock in time treats that exactly like an ordinary stall —
log it and move on — rather than hanging the entire app behind a lock
nothing will ever release."""

import contextlib
import threading

from backtalk.vlog import log

MLX_LOCK = threading.Lock()

# Matches mouth.py's own _SYNTH_STALL_TIMEOUT_S -- if the lock can't be
# acquired within this long, something else already using MLX is itself
# stalled, and waiting even longer only compounds that, not fixes it.
MLX_LOCK_TIMEOUT_S = 8.0


@contextlib.contextmanager
def mlx_guard(who: str, timeout: float = MLX_LOCK_TIMEOUT_S):
    """Context manager yielding True if the shared MLX lock was
    acquired (caller should proceed into its real GPU call), False if
    it timed out (caller should log + skip, same as an existing stall
    -- never raises on timeout, since a failed acquire here is an
    expected, handled outcome, not an error).

    `who` is just a short tag (e.g. "mouth", "ears", "local_llm") for
    the log line if acquisition fails, so a contended lock is
    traceable to which two subsystems collided."""
    acquired = MLX_LOCK.acquire(timeout=timeout)
    if not acquired:
        log(f"[mlx_lock] {who} could not get the shared MLX lock within "
            f"{timeout:.0f}s -- something else is using the GPU (or "
            "stalled); skipping rather than risking a concurrent call.")
    try:
        yield acquired
    finally:
        if acquired:
            MLX_LOCK.release()
