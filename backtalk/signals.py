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
"""The signal bus — tiny files any other program can watch.

The voice line leaves notes; faces read the notes. That one dumb trick
is the whole integration surface:

  .voice_state        idle | listening | thinking | speaking
  .voice_waveform     JSON {ts, samples: [64 floats]} while audio plays
  .voice_loading_pid  exists while the thinking sound is playing
  .voice_rate_limits  JSON {window: {utilization, resets_at}} — only
                      written when show_usage is on

Written to signals_dir (default: the repo root). Visualizers built on
this contract just work.

THE BAREHANDS SEAM: set barehands_state_dir in backtalk.json to a
barehands checkout's state/ folder and the same signals are mirrored in
its format (state/state as a bare word, state/wave.json normalized
0..1) — the on-screen ring becomes your agent's face with zero glue.

Every write is wrapped: the bus must never crash the voice line.
"""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

from backtalk.config import CFG

_DIR = CFG["signals_dir"]
_STATE_FILE = os.path.join(_DIR, ".voice_state")
_WAVEFORM_FILE = os.path.join(_DIR, ".voice_waveform")
_LOADING_PID_FILE = os.path.join(_DIR, ".voice_loading_pid")
_DIRECTION_FILE = os.path.join(_DIR, ".voice_direction")
_REPLY_DONE_FILE = os.path.join(_DIR, ".voice_reply_done")
_RATE_LIMIT_FILE = os.path.join(_DIR, ".voice_rate_limits")

_BH = CFG.get("barehands_state_dir") or ""
_BH_STATE = os.path.join(_BH, "state") if _BH else ""
_BH_WAVE = os.path.join(_BH, "wave.json") if _BH else ""

_THINKING_SOUND = CFG.get("thinking_sound") or ""

_WAVEFORM_MIN_INTERVAL = 1.0 / 15   # ~15 writes/sec is plenty for 60fps reads
_last_waveform_write = 0.0
_static_proc: subprocess.Popen | None = None

# Every state write happens under this lock and bumps the counter. A
# waveform block remembers the count it was fed under, and the thread
# that writes it out re-asserts "speaking" only if the count has not
# moved since: a block that reaches the disk late can never put
# "speaking" back over the "idle" or "listening" that ended it.
_state_lock = threading.Lock()
_state_seq = 0

# One slot, newest wins. The playback thread leaves a block here and
# goes straight back to the speaker; _wave_writer does the file work.
_wave_cv = threading.Condition()
_wave_slot = None
_wave_thread: threading.Thread | None = None
# Stage directions waiting for the same thread, oldest first. Unlike the
# waveform every one of them is written: each is an event, not a reading.
_directions: list = []


def _write_state(name: str):
    """The state word into its file, and into the barehands mirror."""
    try:
        with open(_STATE_FILE, "w") as f:
            f.write(name)
    except OSError:
        pass
    if _BH_STATE:
        try:
            with open(_BH_STATE, "w") as f:
                f.write(name)
        except OSError:
            pass


def set_state(name: str):
    """Write the state. Never raises — the show must go on."""
    global _state_seq
    with _state_lock:
        _state_seq += 1
        _write_state(name)


def feed_waveform(pcm: np.ndarray):
    """Feed one PCM block (int16) — throttled, downsampled to 64 points.

    Called from the thread that feeds the speaker, between two blocks of
    audio, so it touches no file: a disk that takes longer than the
    device buffer lasts is heard as a click or a dropout. The 64 points
    are left in a one-slot mailbox and _wave_writer writes them out.

    That write also re-asserts state="speaking" on the same throttle:
    this only runs while the mouth is audibly playing, so the bus
    self-heals within ~70ms if a stray writer stomps the state
    mid-speech. (That self-heal rule once closed a bug that took a whole
    evening to find.)"""
    global _last_waveform_write, _wave_slot, _wave_thread
    if pcm.size == 0:
        return
    now = time.time()
    if now - _last_waveform_write < _WAVEFORM_MIN_INTERVAL:
        return
    _last_waveform_write = now
    try:
        idx = np.linspace(0, pcm.size - 1, 64).astype(int)
        raw = pcm[idx].astype(float)
    except (ValueError, IndexError):
        return
    with _wave_cv:
        _wave_slot = (_state_seq, now, raw)
        if _wave_thread is None:
            _wave_thread = threading.Thread(target=_wave_writer, daemon=True)
            _wave_thread.start()
        _wave_cv.notify()


def _wave_writer():
    """Write any stage directions that are waiting, then the newest
    waveform block, then re-assert "speaking".

    A block whose state count has moved on is dropped whole: the speech
    it belongs to has ended or been interrupted, and whoever ended it
    owns the state now."""
    global _wave_slot
    while True:
        with _wave_cv:
            while _wave_slot is None and not _directions:
                _wave_cv.wait()
            cues = _directions[:]
            del _directions[:]
            slot = _wave_slot
            _wave_slot = None
        for at, items in cues:
            try:
                with open(_DIRECTION_FILE, "w") as f:
                    f.write(json.dumps({"ts": at, "directions": items}))
            except Exception:
                pass      # this thread outlives any one bad write
        if slot is None:
            continue
        seq, ts, raw = slot
        if seq != _state_seq:
            continue
        try:
            with open(_WAVEFORM_FILE, "w") as f:
                f.write(json.dumps({"ts": ts, "samples": raw.tolist()}))
            if _BH_WAVE:
                norm = np.clip(np.abs(raw) / 32768.0, 0.0, 1.0)
                with open(_BH_WAVE, "w") as f:
                    f.write(json.dumps({"ts": ts, "samples": norm.tolist()}))
        except Exception:
            pass          # this thread outlives any one bad write
        with _state_lock:
            if seq == _state_seq:
                _write_state("speaking")


def direction(items):
    """Stage directions the agent wrote into its reply, published at the
    moment the audio carrying them starts playing. Directions with no
    words left to carry them are published once the words before them
    have played.

    Your agent can emit `<<anything>>` inline, up to 240 characters with
    no `<` or `>` inside, and backtalk will never speak it. Written with no
    space after the opening marks, a direction may hold whole sentences.
    With a space there, one that has a sentence end inside it is cut at
    that point and read aloud. What the tag MEANS is deliberately not
    backtalk's business: it
    publishes the raw strings and something else decides. That is the whole
    reason this is a file and not a plugin API.

    The timing is the point, and it is the one part a watcher cannot do for
    itself: these fire when the sentence becomes AUDIBLE, not when the model
    generated it. A screen cue lands on the spoken word instead of seconds
    early. Never raises.

    Called from the thread that feeds the speaker, just before a piece's
    first block of audio or in place of a piece that has none, so like
    feed_waveform it touches no file. The directions are queued with the
    time of this call and _wave_writer writes them out."""
    global _wave_thread
    if not items:
        return
    with _wave_cv:
        _directions.append((time.time(), list(items)))
        if _wave_thread is None:
            _wave_thread = threading.Thread(target=_wave_writer, daemon=True)
            _wave_thread.start()
        _wave_cv.notify()


def reply_done():
    """One reply has finished speaking and its audio has fully drained.

    Distinct from the state going idle, which also happens in the gaps
    BETWEEN sentences of the same reply. Anything waiting for the agent to
    genuinely stop talking wants this rather than a state flicker. Never
    raises."""
    try:
        with open(_REPLY_DONE_FILE, "w") as f:
            f.write(json.dumps({"ts": time.time()}))
    except OSError:
        pass


_rate_limits: dict = {}


def set_rate_limit(window: str, utilization, resets_at):
    """One usage window's reading — how much of the plan is spent.

    Merged rather than replaced, because the reading arrives one window
    at a time and a face wants to draw both at once. `utilization` is a
    0..1 fraction (or None when the window has not reported a number
    yet, which is a real state and not an error); `resets_at` is a unix
    epoch.

    NOTHING CALLS THIS UNLESS show_usage IS ON. That is a privacy
    default, not a performance one: this is the account holder's own
    spend, and it renders on a face that may well be pointed at a
    camera. It never appears without being asked for. (Community fix,
    ai-visualizer issue #1.)

    Never raises."""
    if not window:
        return
    _rate_limits[window] = {"utilization": utilization,
                            "resets_at": resets_at}
    try:
        with open(_RATE_LIMIT_FILE, "w") as f:
            f.write(json.dumps(_rate_limits))
    except OSError:
        pass


def _player_cmd(path: str) -> list[str] | None:
    if sys.platform == "darwin":
        return ["afplay", "-v", "0.35", path]
    for cand in ("ffplay", "aplay", "paplay"):
        from shutil import which
        if which(cand):
            if cand == "ffplay":
                return ["ffplay", "-nodisp", "-autoexit", "-loglevel",
                        "quiet", "-volume", "35", path]
            return [cand, path]
    return None


def static_start():
    """Optional thinking sound — plays while the brain works."""
    global _static_proc
    if not _THINKING_SOUND or not os.path.exists(_THINKING_SOUND):
        return
    static_stop()
    cmd = _player_cmd(_THINKING_SOUND)
    if not cmd:
        return
    try:
        _static_proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(_LOADING_PID_FILE, "w") as f:
            f.write(str(_static_proc.pid))
    except OSError:
        _static_proc = None


def static_stop():
    global _static_proc
    if _static_proc is not None:
        try:
            _static_proc.terminate()
        except OSError:
            pass
        _static_proc = None
    try:
        os.remove(_LOADING_PID_FILE)
    except OSError:
        pass
