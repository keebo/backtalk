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
"""The ears — mic capture with VAD endpointing, transcribed in-process
by faster-whisper. Local, free, no server, no API key.

record_held() is the hold-to-talk capture (the button is the VAD).
Ears.listen_once() is the legacy open-mic mode: blocks until one
complete utterance is heard, then returns its transcript. Endpointing:
an utterance opens after ~120ms of sustained speech, closes after
`silence_ms` of trailing quiet. A `gate` callable can suppress
listening (so the open mic ignores the speakers unless barge-in is on).
"""
import platform
import re
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import webrtcvad

from backtalk.config import CFG
from backtalk.mlx_lock import mlx_guard
from backtalk.vlog import log

RATE = 16000
FRAME_MS = 30
FRAME_LEN = RATE * FRAME_MS // 1000  # samples per frame
OPEN_FRAMES = 4        # ~120ms speech to open an utterance
MAX_UTTER_S = 30

_NONSPEECH = re.compile(r"[\[(][^\])]*[\])]")

# What the speech model writes when it is handed a noise instead of a
# voice: the caption a video would carry at that point. Matched against
# the WHOLE utterance only, and kept to wording nobody says to an
# assistant, so a real one-word command can never be on this list.
_PHANTOMS = frozenset((
    "thanks for watching", "thank you for watching", "please subscribe",
    "coughing", "coughs", "cough", "sneezing", "sneezes", "sneeze",
    "sighing", "sighs", "sigh", "clears throat", "throat clearing",
    "blank audio", "inaudible",
))

# A hold whose loudest sample stays under this is digital silence: a
# microphone that is passing sound is never that quiet. It is what a device
# the system has moved away from keeps delivering, what a muted or blocked
# microphone delivers, and what one that mutes itself between sentences
# delivers while nobody speaks.
_DEAD_PEAK = 4
# The voice detector for a hold: its least strict setting, and at least
# this many frames in a row called speech. Measured on short words from
# system voices mixed with generated noise, never on a person in a room.
# Down to 3% of full scale every word clears six frames, a single key
# click reaches five at most, and a quiet room scores none. Under about
# 2% short words ("no", "stop", "yes") start to fall short, and under
# 0.4% nearly every word does. Noise as loud as a voice passes, and so
# do two clicks close together.
_HOLD_VAD_MODE = 1
_HOLD_SPEECH_RUN = 6
# A hold that finds no speech and peaks under this (2% of full scale) is
# more likely a microphone problem than a quiet room, and the log says so.
_FAINT_PEAK = 655
# A key that is already up when the microphone starts leaves no recording
# to judge, only how long the start took. Under this many seconds it is a
# tap; over it a real spoken answer fits inside the wait (a wireless
# headset can take a second to wake), so the hold counts as one that was
# not heard. A judgement, not a measurement, and used only for a caller
# that cannot say when the key came up (see record_held). The voice
# line's own key listener has that time for every hold that has ended,
# so there this number decides nothing.
_SLOW_START_S = 0.5
# How long the open mic listens to digital silence before saying so.
_DEAD_LISTEN_S = 30

_model = None
_model_lock = threading.Lock()
_backend = None          # "mlx" once the GPU path loads, else "faster-whisper"


def _apple_gpu_available() -> bool:
    """Apple Silicon only. CTranslate2, the runtime under faster-whisper,
    has no Metal backend, so on every Mac it transcribes on the CPU while
    the GPU sits idle. mlx-whisper runs the SAME model on the GPU.

    Measured on an M4 Max, small.en, a 6.5s clip, warm: 0.88s on the CPU
    path against 0.12s on the GPU, with a character-identical transcript
    on three of four test clips and a two-comma difference on the fourth.

    Not a second product and not a user-facing choice: same model name
    from the same config key, same text out, one platform finally running
    it properly. Anything that is not an Apple Silicon Mac keeps
    faster-whisper, which uses an NVIDIA GPU only where a working CUDA
    runtime is installed and the CPU everywhere else."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx_whisper                       # noqa: F401
    except ImportError:
        return False
    return True


def _mlx_repo(model_name: str) -> str:
    """A faster-whisper model name -> its MLX conversion on the Hub."""
    return f"mlx-community/whisper-{model_name}-mlx"


_mic_checked = False


_mic_device_warned = False


def _mic_index():
    """Resolve mic_device (a device NAME) to an index, or None for the default.

    A NAME and never an index, because indices shift every time a device
    connects or disconnects, which is the exact event this setting exists
    to survive. Measured on a real machine: plugging a USB microphone in
    moved the default pair from [-1, 1] to [1, 3], silently changing the
    OUTPUT device too.

    Re-resolved on every stream open rather than cached at startup, for
    the same reason. Exact name wins, then the first case-insensitive
    substring, so a precise name can never be beaten by a loose one.
    """
    global _mic_device_warned
    want = str(CFG.get("mic_device", "") or "").strip()
    if not want:
        return None
    try:
        devices = sd.query_devices()
    except Exception as e:
        log(f"[ears] could not list audio devices ({e}) -- using the "
            f"default mic")
        return None
    ins = [(i, d) for i, d in enumerate(devices)
           if d.get("max_input_channels", 0) > 0]
    for i, d in ins:
        if d["name"] == want:
            _mic_device_warned = False
            return i
    low = want.lower()
    for i, d in ins:
        if low in d["name"].lower():
            _mic_device_warned = False
            return i
    if not _mic_device_warned:          # once per disappearance, not per press
        _mic_device_warned = True
        log(f"[ears] mic_device {want!r} not found -- using the system "
            f"default. Inputs I can see: {[d['name'] for _, d in ins]}")
    return None


def _open_mic():
    """Open the capture stream on the configured mic.

    Degrades to the system default if that device will not open --
    unplugged between the lookup and the open, busy, or refusing the
    sample rate. The mic gets worse; it never goes mute.
    """
    dev = _mic_index()
    opts = dict(samplerate=RATE, channels=1, dtype="int16",
                blocksize=FRAME_LEN)
    try:
        return sd.InputStream(device=dev, **opts)
    except Exception as e:
        if dev is not None:
            log(f"[ears] could not open mic_device {CFG.get('mic_device')!r} "
                f"({e}) -- using the system default")
            try:
                return sd.InputStream(**opts)
            except Exception:
                pass                   # fall through to the rebuild below
        return _reopen_after_device_change(opts)


def _reopen_after_device_change(opts):
    """Last resort: rebuild the audio system, then open the mic once more.

    PortAudio caches the device list when it initialises, so a device that
    disappears afterwards leaves a stale entry behind. A Bluetooth headset
    flipping between listening and call modes does this every time the mic
    opens, and from then on EVERY capture fails while the voice line looks
    perfectly healthy and simply never hears another word.

    Rebuilding refreshes the list. It also closes every open stream, the
    speaking one included, which is why Mouth._get_out rebuilds a stream
    it finds dead rather than trusting the one it is holding. Do not
    remove that guard without removing this.
    """
    log("[ears] the audio devices changed -- rebuilding and reopening")
    _rebuild_audio()
    return sd.InputStream(**opts)


# Counts the rebuilds. A stream opened under an older count is closed
# already and must not be touched again, not even to close it: the
# library may have handed its handle to a newer stream. Mouth reads this
# for its own stream (see Mouth._drop_out).
audio_epoch = 0

_rebuild_lock = threading.Lock()       # one rebuild at a time
_rebuild_wanted = False                # asks listen_once to let go of its stream
_listen_lock = threading.Lock()
_listening = 0                         # listen_once streams open right now


def _rebuild_audio():
    """Shut the audio system down and start it again.

    The one way to make PortAudio look at the devices afresh: after this
    it sees a device that connected, disconnected or became the default
    since it last looked. Every open stream is closed by it.

    An open microphone in listen_once is asked to close its own stream
    first and given half a second to do it, because the audio system
    should not be torn down under a thread that is blocked reading from
    it. After that it goes ahead regardless.
    """
    global audio_epoch, _rebuild_wanted
    with _rebuild_lock:
        _rebuild_wanted = True
        try:
            deadline = time.monotonic() + 0.5
            while _listening and time.monotonic() < deadline:
                time.sleep(0.01)
            try:
                sd._terminate()
            except Exception:
                pass                   # already down; re-initialising is the point
            audio_epoch += 1
            sd._initialize()
        finally:
            _rebuild_wanted = False


_mic_warned = False


class MicSilent(Exception):
    """Two holds in a row of digital silence: the microphone is delivering
    nothing at all.

    Raised by record_held once it has said why in the log and rebuilt the
    audio system. An exception and not a None, so the caller can tell it
    from a tap and say something out loud."""


_silent_run = 0               # holds of digital silence in a row
_listen_hinted = False        # the open-mic hint is given once per session

# Substrings PortAudio uses when the problem is the DEVICE rather than the
# audio. Matched on the message because the exception TYPE is the same
# PortAudioError whether a device vanished or a stream merely glitched.
_DEVICE_ERROR_HINTS = ("error querying device", "invalid device",
                       "device unavailable", "no default input",
                       "invalid number of channels", "device not found")


def _mic_message(detail: str) -> list[str]:
    """The one explanation, so startup and mid-session say the same thing."""
    return [
        "[ears] NO WORKING MICROPHONE. Nothing can be recorded on this "
        "machine, so the talk key will have nothing to send.",
        f"[ears] the audio system said: {detail}",
        "[ears] plug one in and start the voice line again. If one IS "
        "plugged in, check it is allowed in this system's microphone "
        "privacy settings -- and if you have several, put part of the "
        "one you want in \"mic_device\" in backtalk.json.",
    ]


def explain_audio_failure(exc) -> bool:
    """Turn a device-level audio failure into plain words. Returns True
    when it handled the message, so the caller can skip the raw repr.

    The startup pre-flight cannot cover a microphone that is unplugged or
    dies MID-SESSION, and that person gets the worst version of this:
    no warning at all, and a raw PortAudioError on every single press,
    forever. The key hook keeps working throughout, so it still looks
    like it is listening. This says the same sentences the pre-flight
    would have said, at the moment it becomes true.

    Said in full once, then briefly, because a message repeated on every
    key press stops being information and becomes noise.
    """
    global _mic_warned
    if isinstance(exc, MicSilent):
        return True             # record_held explained it when it raised
    text = str(exc).lower()
    # THE TWO HALVES OF THIS TEST ARE NOT DOING THE SAME JOB. Do not
    # simplify it to one. Measured on Windows: the SAME missing microphone
    # produces "Error querying device -1" when it is absent at startup and
    # "A device ID has been used that is out of range for your system
    # [MME error 2]" when it is unplugged mid-stream. The second matches
    # not one hint below, and was caught only by the type check -- on the
    # very first real test of the case this function exists for. The
    # hints catch device failures raised as something other than a
    # PortAudioError; the type catches PortAudio wording nobody predicted.
    if type(exc).__name__ != "PortAudioError" and \
            not any(h in text for h in _DEVICE_ERROR_HINTS):
        return False
    if _mic_warned:
        log("[ears] still no working microphone.")
        return True
    _mic_warned = True
    for line in _mic_message(f"{type(exc).__name__}: {exc}"):
        log(line)
    return True


def check_microphone() -> bool:
    """Say whether recording is possible at all, BEFORE the greeting.

    Without this the voice line boots on a machine with no microphone,
    warms, speaks its greeting and presents a working push-to-talk
    prompt. The key hook works perfectly throughout, so the user is
    given every impression it is listening -- and the only sign of
    trouble is a raw PortAudioError AFTER they have held the key and
    spoken. It then repeats forever, because holding a key again cannot
    conjure a device.
    """
    global _mic_checked
    if _mic_checked:
        return True
    _mic_checked = True
    try:
        sd.check_input_settings(device=_mic_index(), channels=1,
                                samplerate=RATE, dtype="int16")
        return True
    except Exception as e:
        global _mic_warned
        _mic_warned = True      # said it here; do not repeat on first press
        for line in _mic_message(str(e)):
            log(line)
        return False


def _probe(model):
    """Run a tenth of a second of silence through the real path.

    faster-whisper is lazy: transcribe() returns a generator and does no
    work until it is iterated, so the list() is what actually exercises
    the backend and is not redundant.
    """
    segments, _ = model.transcribe(np.zeros(RATE // 10, dtype=np.float32),
                                   language="en")
    list(segments)


def warm():
    """Load the STT model (first call downloads it to the HF cache).
    Called at startup while the greeting plays, so the first real
    utterance doesn't pay the load."""
    global _model, _backend
    check_microphone()
    with _model_lock:
        if _model is None:
            if _apple_gpu_available():
                import mlx_whisper
                repo = _mlx_repo(CFG["stt_model"])
                log(f"[ears] loading {CFG['stt_model']} on the Apple GPU...")
                # This API has no separate load call: the first transcribe
                # pulls and caches the weights. Warm on a beat of silence so
                # the first real utterance does not pay for it.
                with mlx_guard("ears", timeout=120):
                    mlx_whisper.transcribe(
                        np.zeros(RATE // 10, dtype=np.float32),
                        path_or_hf_repo=repo, language="en", verbose=None)
                _model, _backend = repo, "mlx"
            else:
                from faster_whisper import WhisperModel
                want = CFG["stt_device"]
                log(f"[ears] loading {CFG['stt_model']} "
                    f"({want}/{CFG['stt_compute']})...")
                _model = WhisperModel(CFG["stt_model"], device=want,
                                      compute_type=CFG["stt_compute"])
                # PROVE the device before the greeting, not at the first
                # spoken sentence. WhisperModel CONSTRUCTS perfectly well
                # against a GPU it cannot actually use: "auto" picks CUDA
                # on any NVIDIA machine, and the CUDA runtime is not
                # loaded until the first inference. So warm-up logged
                # "model ready", startup reported healthy, and a missing
                # cublas DLL only surfaced when the user finally spoke --
                # long after the greeting, in a place they could not
                # connect to a setting. The Apple-GPU branch above has
                # always done this; this one never did.
                try:
                    _probe(_model)
                except Exception as e:
                    if want == "cpu":
                        raise
                    log(f"[ears] {want!r} does not work on this machine "
                        f"({type(e).__name__}: {e}).")
                    log("[ears] falling back to the CPU. Set "
                        "\"stt_device\": \"cpu\" in backtalk.json to skip "
                        "this check in future.")
                    _model = WhisperModel(CFG["stt_model"], device="cpu",
                                          compute_type=CFG["stt_compute"])
                    _probe(_model)
                _backend = "faster-whisper"
            log(f"[ears] model ready ({_backend})")
    return _model


def _is_phantom(text: str) -> bool:
    """True when the whole utterance is one of the model's stock captions
    for a noise. Compared on letters alone, so "Coughing." and
    "BLANK_AUDIO" match their entries."""
    words = "".join(ch if ch.isalpha() else " " for ch in text.lower())
    return " ".join(words.split()) in _PHANTOMS


def transcribe(pcm: np.ndarray) -> str:
    """int16 mono 16kHz -> text. Bracketed non-speech markers that
    whisper emits ([BLANK_AUDIO], [SIGHS], (coughs)...) are stripped;
    if nothing remains, it was silence. The same goes for an utterance
    that is nothing but one of the model's captions for a noise
    (_PHANTOMS), whichever of the two engines wrote it."""
    model = warm()
    audio = pcm.astype(np.float32) / 32768.0
    lang = "en" if CFG["stt_model"].endswith(".en") else None
    if _backend == "mlx":
        import mlx_whisper
        # Long wait on purpose: a Rosa job can hold the GPU for a while,
        # and what was said must not be thrown away meanwhile.
        with mlx_guard("ears", timeout=120) as acquired:
            if not acquired:
                return ""
            text = mlx_whisper.transcribe(audio, path_or_hf_repo=model,
                                          temperature=0.0, language=lang,
                                          verbose=None)["text"].strip()
    else:
        segments, _ = model.transcribe(audio, temperature=0.0, language=lang)
        text = "".join(s.text for s in segments).strip()
    text = _NONSPEECH.sub("", text).strip()
    if text and _is_phantom(text):
        log(f"[ears] ignored {text!r}: that is the speech model's caption "
            f"for a noise, not something that was said")
        return ""
    return text


class Ears:
    def __init__(self, aggressiveness: int = 2, silence_ms: int = 480):
        self.vad = webrtcvad.Vad(aggressiveness)
        self.silence_frames = silence_ms // FRAME_MS

    def listen_once(self, gate=None, timeout_s: float | None = None,
                    abort=None, outcome: dict | None = None) -> str | None:
        """Block until one utterance completes; return transcript
        (or None on timeout). An `abort` callable is checked every
        frame; returning True closes the mic and returns None, which
        is how a live switch back to push-to-talk shuts the open mic
        down promptly instead of after one more utterance.

        A caller that passes a dict as `outcome` is told when the
        utterance it is handed began, in outcome["began"]: a
        time.monotonic() reading for the first frame kept, which is the
        start of the pre-roll, a little before the first word. An
        utterance that was under way when `gate` closed the microphone
        keeps the time it began with, however long the gate stayed
        closed. The permission gate goes by it: something said before a
        question is not an answer to it."""
        global _listening, _listen_hinted, _silent_run
        frames: list[np.ndarray] = []
        ring: list[np.ndarray] = []   # pre-roll so the first syllable survives
        speech_run = 0
        silence_run = 0
        speech_total = 0
        in_utterance = False
        elapsed = 0.0
        dead_run = 0

        while True:
            # One pass per microphone stream. A rebuild of the audio system
            # ends the pass (see _rebuild_audio), and the next pass opens a
            # fresh stream on whatever the system's microphone is by then.
            while _rebuild_wanted:
                time.sleep(0.01)
            stream = _open_mic()
            born = audio_epoch
            stream.start()
            with _listen_lock:
                _listening += 1
            try:
                while True:
                    if _rebuild_wanted or audio_epoch != born:
                        break
                    block, _ = stream.read(FRAME_LEN)
                    elapsed += FRAME_MS / 1000
                    if abort and abort():
                        return None
                    if timeout_s and elapsed > timeout_s and not in_utterance:
                        return None
                    mono = block[:, 0].copy()
                    if gate and gate():
                        # speakers are talking and barge-in isn't on: ignore
                        ring.clear()
                        continue
                    if -_DEAD_PEAK < int(mono.min()) and \
                            int(mono.max()) < _DEAD_PEAK:
                        dead_run += 1
                        if not _listen_hinted and \
                                dead_run * FRAME_MS / 1000 >= _DEAD_LISTEN_S:
                            _listen_hinted = True
                            log(f"[ears] the open microphone has sent pure "
                                f"silence for {_DEAD_LISTEN_S} seconds. A "
                                f"microphone that mutes itself between "
                                f"sentences does that, and it is fine. If "
                                f"it should be hearing you, a headset that "
                                f"connected or disconnected after start-up "
                                f"has left it on a dead device: hold the "
                                f"talk key for a second and let go, and it "
                                f"moves to the live one.")
                    else:
                        dead_run = 0
                        # The microphone has just passed sound, so a
                        # silent hold after this is a first one again. A
                        # microphone that mutes itself between sentences
                        # is silent on every press made only to
                        # interrupt, and is not a dead one.
                        _silent_run = 0
                    is_speech = self.vad.is_speech(mono.tobytes(), RATE)
                    if not in_utterance:
                        ring.append(mono)
                        if len(ring) > 8:
                            ring.pop(0)
                        speech_run = speech_run + 1 if is_speech else 0
                        if speech_run >= OPEN_FRAMES:
                            in_utterance = True
                            frames = ring[:]
                            silence_run = 0
                            if outcome is not None:
                                outcome["began"] = time.monotonic() - \
                                    len(frames) * FRAME_MS / 1000
                    else:
                        frames.append(mono)
                        if is_speech:
                            speech_total += 1
                            silence_run = 0
                        else:
                            silence_run += 1
                        if silence_run >= self.silence_frames or \
                           len(frames) * FRAME_MS / 1000 > MAX_UTTER_S:
                            if speech_total < 8:
                                # <240ms of actual speech: a noise blip, not
                                # a sentence — keep listening
                                in_utterance = False
                                frames, ring = [], []
                                speech_run = speech_total = 0
                                continue
                            return transcribe(np.concatenate(frames))
            finally:
                with _listen_lock:
                    _listening -= 1
                # A stream from before a rebuild is closed already, and
                # its handle may belong to a newer stream by now.
                if audio_epoch == born:
                    stream.stop()
                    stream.close()
            # The audio on either side of a rebuild is not one utterance.
            frames, ring = [], []
            speech_run = silence_run = speech_total = 0
            in_utterance = False


def _percent(peak: int) -> str:
    """A sample value as a share of full scale, for the log."""
    pct = peak / 327.67
    return f"{pct:.0f}%" if pct >= 10 else f"{pct:.1f}%"


def _speech_frames(frames) -> tuple[int, int]:
    """(longest unbroken run, total) of the frames in a hold that the
    voice detector calls speech.

    The detector hears the hold twice and only the second pass counts. A
    fresh detector calls the first few frames of ANYTHING speech while it
    finds the noise level, which is enough to make a silent hold look
    like a short word. After one pass it has settled.

    A detector that fails counts every frame as speech: in doubt, the
    hold is transcribed, exactly as if this check were not here."""
    try:
        vad = webrtcvad.Vad(_HOLD_VAD_MODE)
        raw = [f.tobytes() for f in frames]
        for b in raw:
            vad.is_speech(b, RATE)
        run = best = total = 0
        for b in raw:
            if vad.is_speech(b, RATE):
                run += 1
                total += 1
                best = max(best, run)
            else:
                run = 0
        return best, total
    except Exception:
        return len(frames), len(frames)


def _voice_talking() -> bool:
    """True while the mouth has a reply on the speaker.

    Read through sys.modules, the way the mouth reads audio_epoch from
    here, so neither side imports the other. With no mouth loaded
    nothing is talking."""
    ask = getattr(sys.modules.get("backtalk.mouth"), "speaking_now", None)
    try:
        return bool(ask and ask())
    except Exception:
        return False


def _dead_hold(held_s: float):
    """A hold of digital silence: say why in the log and rebuild. From the
    second one in a row, raise MicSilent as well.

    It is never transcribed, because the speech model does not return
    nothing for silence, it returns a word. The rebuild is what lets the
    NEXT hold reach the microphone the system has moved to. It cannot
    help a muted or blocked one, which is why the log names all three
    causes.

    The first silent hold is not raised, because one proves nothing: a
    microphone that mutes itself when nobody is talking sends the same
    zeros when the key is held without a word. A second one straight
    after it is a microphone that is muted, blocked or gone, and that is
    worth saying out loud.

    While the voice is talking there is no rebuild, because a rebuild
    closes the speaker's stream under it. That hold is dropped and not
    counted, and the next silent hold does the rebuild."""
    global _silent_run
    if _voice_talking():
        log(f"[ears] the microphone sent pure silence for that whole "
            f"{held_s:.1f}s hold, so nothing was transcribed. The voice "
            f"was talking, so the audio system was left alone this time. "
            f"Try again.")
        return
    _silent_run += 1
    if _silent_run > 1:
        log(f"[ears] pure silence again from the microphone "
            f"({held_s:.1f}s hold).")
    else:
        log(f"[ears] THE MICROPHONE SENT PURE SILENCE for that whole "
            f"{held_s:.1f}s hold, so nothing was transcribed.")
        log("[ears] the usual causes: a headset connected or disconnected "
            "after the voice line started, the microphone is muted, or "
            "this program is not allowed to use the microphone in the "
            "system's privacy settings.")
        log("[ears] the audio system is rebuilt after a silent hold, so "
            "the next one uses the microphone the system points at now. "
            "Try again. If it stays silent, check the mute switch and the "
            "privacy setting.")
    try:
        _rebuild_audio()
    except Exception as e:
        log(f"[ears] could not rebuild the audio system ({e})")
    if _silent_run > 1:
        raise MicSilent(f"{_silent_run} silent holds in a row")


def record_held(is_held, max_s: float = 60.0, min_s: float = 0.25,
                pressed_at: float | None = None,
                outcome: dict | None = None,
                released_at=None) -> str | None:
    """Hold-to-talk capture: record raw audio while is_held() is True,
    then transcribe. The button is the VAD — no endpointing. Returns
    None for taps shorter than min_s (accidental presses) and for holds
    with no speech in them. Raises MicSilent when the microphone
    delivers nothing at all for a second hold in a row.

    `pressed_at` is the caller's time.monotonic() reading of the key
    going down. Without it the clock starts here, and whatever the
    caller did between the press and this call is not counted.

    `released_at`, when given, is called for the key listener's own
    time.monotonic() reading of the moment the hold ended, on the same
    footing as is_held() turning false. It may return None. It is asked
    only when the key was already up as the microphone started, which
    is the one press this function cannot time by itself. A reading
    older than the press means the key was up again before the caller
    had even seen it go down, and that is a tap.

    A caller that passes a dict as `outcome` is told which kind of
    nothing it got, in outcome["dropped"]:
      "tap"      the key came up less than min_s after it went down
      "silent"   a longer hold of digital silence (see _dead_hold)
      "unheard"  a longer hold with no words found in it
    The key is not set when a transcript is returned."""
    global _silent_run
    t0 = time.monotonic() if pressed_at is None else pressed_at

    def dropped(why):
        if outcome is not None:
            outcome["dropped"] = why

    frames: list[np.ndarray] = []
    with _open_mic() as stream:
        # How long after the press the microphone was running. It is in
        # every log line below, because it decides how much of a short
        # press is caught and differs from one microphone to the next.
        ready_s = time.monotonic() - t0
        while is_held() and len(frames) * FRAME_MS / 1000 < max_s:
            block, _ = stream.read(FRAME_LEN)
            frames.append(block[:, 0].copy())
        # THE TAP TEST IS A CLOCK ON THE KEY, NOT A COUNT OF FRAMES. The
        # first frame arrives only once the microphone has started, and
        # counting frames charges that wait to the press: a short spoken
        # answer on a microphone that is slow to start then looks like a
        # tap. The 180ms tail below is not part of the hold either. With
        # no frame at all the key was up before the microphone started,
        # and the clock shows the start-up, not the hold. The listener's
        # time for the end of the hold settles it exactly, and a time
        # from before the press makes it a tap: the caller noticed the
        # press late, with the key already up. A caller with no time to
        # give gets _SLOW_START_S.
        held_s = time.monotonic() - t0
        timed = bool(frames)
        if not frames and released_at is not None:
            ended = released_at()
            if ended is not None:
                held_s, timed = ended - t0, True
        if held_s < min_s or (not timed and held_s < _SLOW_START_S):
            dropped("tap")
            return None
        caught_s = len(frames) * FRAME_MS / 1000
        # a small tail so the last word isn't clipped at release
        for _ in range(6):
            block, _ = stream.read(FRAME_LEN)
            frames.append(block[:, 0].copy())
    # From the microphone's start to 180ms past the release.
    recorded_s = len(frames) * FRAME_MS / 1000
    if recorded_s < min_s:
        # A real press that the microphone caught next to none of. A
        # recording this short is never sent to the speech model, which
        # answers a scrap of sound with a word of its own.
        log(f"[ears] the microphone took {ready_s:.2f}s to start and "
            f"caught only {caught_s:.2f}s of that press, so nothing was "
            f"sent. Hold the key until you have finished "
            f"speaking. A microphone this slow to start is usually a "
            f"wireless headset.")
        dropped("unheard")
        return None
    pcm = np.concatenate(frames)
    peak = max(int(pcm.max()), -int(pcm.min()))
    if peak < _DEAD_PEAK:
        _dead_hold(held_s)
        dropped("silent")
        return None
    _silent_run = 0
    run, total = _speech_frames(frames)
    if run < _HOLD_SPEECH_RUN:
        # The level is in the line because it is what tells a quiet room
        # from a microphone that is turned down, muted or the wrong one.
        log(f"[ears] no speech found in that {held_s:.1f}s hold (peak "
            f"{_percent(peak)} of full scale, {recorded_s:.1f}s "
            f"recorded, microphone started {ready_s:.2f}s after the "
            f"press), so nothing was sent."
            + (" If you did speak, the microphone is delivering almost no "
               "signal: check its gain, its mute switch and which "
               "microphone is selected." if peak < _FAINT_PEAK else ""))
        dropped("unheard")
        return None
    log(f"[ears] hold {held_s:.1f}s, peak {_percent(peak)}, speech "
        f"{total * FRAME_MS / 1000:.1f}s of the {recorded_s:.1f}s recorded, "
        f"microphone started {ready_s:.2f}s after the press")
    text = transcribe(pcm)
    if not text:
        dropped("unheard")
    return text


if __name__ == "__main__":
    import time
    print("[ears] listening — say something...", flush=True)
    ears = Ears()
    start = time.time()
    while time.time() - start < 30:
        text = ears.listen_once(timeout_s=30 - (time.time() - start))
        if text:
            print(f"[ears] heard: {text!r}", flush=True)
            break
        if text is None:
            print("[ears] timed out with no speech", flush=True)
            break
        print("[ears] (noise/empty — still listening)", flush=True)
