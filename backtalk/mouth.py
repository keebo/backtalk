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
"""The mouth — streaming sentence-chunked TTS, played through one
long-lived output stream.

Default engine: Kokoro, in-process. Local, free, no server, no API key,
~0.2s to first audio once warm. Optional premium engine: ElevenLabs on
YOUR key — read from the system keychain, never from a file (see
_get_elevenlabs_key) — with Kokoro as the automatic fallback: the voice
degrades instead of going mute if the cloud fails.

One thread renders and another plays. A piece starts playing while it
is still rendering, and the piece after it is rendered while it plays,
so a long reply has no pause between pieces. Rendering runs one piece
ahead and no further. Playback is cancellable mid-word: an interrupt
outdates everything queued, and the speaker goes silent within one audio
block plus the device buffer (~0.15s).

HARD-WON AUDIO LAW #1 — ONE long-lived OutputStream, reused for every
sentence for the life of the process. A fresh stream per sentence gives
an audible onset blip or a beat of dead air on plenty of audio setups
(USB interfaces, Bluetooth, streaming mixers that latch onto each new
stream late). Proven by A/B test; do not "simplify" this away.

HARD-WON AUDIO LAW #2 — buffer ~0.75s of synthesized audio before a
sentence starts playing, so a slower machine never underruns into
slow-motion garble.
"""
import os
import queue
import re
import shutil
import sys
import tempfile
import threading

import numpy as np
import sounddevice as sd

from backtalk.config import CFG
from backtalk.vlog import log

KOKORO_RATE = 24000
EL_RATE = 44100
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_pipe = None
_pipe_lock = threading.Lock()


def _ensure_espeak():
    """kokoro phonemizes through system espeak-ng (its bundled loader
    ships a broken build path — found the hard way; upstream's own docs
    say install the system package). Help phonemizer find it in the
    usual homes when the env isn't already set."""
    if os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
        return
    candidates = (
        "/opt/homebrew/lib/libespeak-ng.dylib",       # macOS arm64 (brew)
        "/usr/local/lib/libespeak-ng.dylib",          # macOS intel (brew)
        "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",  # debian/ubuntu
        "/usr/lib/libespeak-ng.so.1",                 # other linux
        "C:\\Program Files\\eSpeak NG\\libespeak-ng.dll",       # windows
        "C:\\Program Files (x86)\\eSpeak NG\\libespeak-ng.dll",
    )
    for lib in candidates:
        if os.path.exists(lib):
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = lib
            break


# Every espeak library filename phonemizer might copy, on any platform. A
# directory holding exactly one of these and nothing else is a phonemizer
# scratch dir and is not plausibly anything else.
_ESPEAK_LIB_NAMES = (
    "espeak-ng.dll",
    "libespeak-ng.dll",
    "libespeak-ng.so",
    "libespeak-ng.so.1",
    "libespeak-ng.dylib",
)


def _is_orphan_espeak_tempdir(path: str) -> bool:
    """True only for a directory whose ENTIRE contents are one espeak
    library. That signature is what makes it safe to point a delete at a
    shared temp folder: one file, and its name is one of five."""
    try:
        entries = os.listdir(path)
    except OSError:
        return False
    return len(entries) == 1 and entries[0] in _ESPEAK_LIB_NAMES


def _sweep_orphan_espeak_tempdirs():
    """Delete espeak scratch dirs left behind by previous runs.

    phonemizer copies the espeak shared library into a fresh temp dir for
    every backend it builds, because espeak-ng keeps its state in globals
    and the loader refuses the same file twice. Kokoro builds several
    backends, so ONE start leaves several behind.

    On POSIX that cleanup rides a finalizer and usually happens. On
    Windows phonemizer can only register it with atexit, and atexit does
    not run when a process is KILLED rather than exited -- so anything
    stopping the voice line by terminating it, which is most launchers and
    every supervisor, leaks every directory it ever made. Sixty had piled
    up on the machine where this was found, and fifteen were sitting on
    the author's own Mac when it was reviewed: the POSIX path is not as
    reliable as it looks either. The count only ever grows.

    Patching phonemizer where it is installed is not a fix, because the
    launcher runs a dependency sync that would overwrite it. Sweeping at
    our own startup bounds the total at one run's worth instead.

    Two things make deleting from a shared temp folder safe, and only the
    first is ours: the signature above is narrow enough that nothing else
    matches it, and anything we are not permitted to remove raises and is
    skipped. On Windows a loaded library cannot be deleted at all, so a
    live instance is protected by the OS rather than by us noticing it.
    POSIX does not work that way, but a process that has already mapped
    the library keeps it after the unlink, so a running instance is
    unharmed either way.
    """
    root = tempfile.gettempdir()
    swept = 0
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        path = os.path.join(root, name)
        if not os.path.isdir(path) or not _is_orphan_espeak_tempdir(path):
            continue
        try:
            shutil.rmtree(path)
            swept += 1
        except OSError:
            pass          # in use, or not ours. Leaving it is correct.
    if swept:
        log(f"[mouth] swept {swept} orphaned espeak temp dir(s)")


def warm():
    """Load the Kokoro pipeline (first call downloads the model to the
    HF cache). Called at startup while the greeting text is composed."""
    global _pipe
    with _pipe_lock:
        if _pipe is None:
            _ensure_espeak()
            # Before kokoro makes this run's scratch dirs, clear the ones
            # earlier runs could not clean up on their way out.
            _sweep_orphan_espeak_tempdirs()
            from kokoro import KPipeline
            # The voice name's first letter IS the language pipeline:
            # a=American English, b=British English, e/f/h/i/j/p/z = the
            # other shipped languages. bm_lewis -> 'b'.
            lang = (CFG["voice"] or "bm_lewis")[0]
            log(f"[mouth] loading kokoro (lang '{lang}', "
                f"voice {CFG['voice']})...")
            _pipe = KPipeline(lang_code=lang)
            log("[mouth] voice ready")
    return _pipe


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text.strip()) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _stream_kokoro(text: str, voice: str | None = None):
    """One sentence -> int16 PCM chunks at 24kHz, in-process."""
    pipe = warm()
    try:
        speed = float(CFG.get("speed") or 1.0)
    except (TypeError, ValueError):
        speed = 1.0
    for _, _, audio in pipe(text, voice=voice or CFG["voice"], speed=speed):
        a = np.asarray(audio, dtype=np.float32)
        if a.size:
            yield (np.clip(a, -1.0, 1.0) * 32767).astype(np.int16)


def _stream_elevenlabs(text: str, timeout: float):
    """ElevenLabs -> ffmpeg streaming decode -> int16 PCM at 44.1kHz.

    THE ELEVENLABS DOCTRINE, learned the expensive way:
    - fetch mp3_44100_128 and decode locally (raw 44.1k PCM needs their
      Pro tier; the mp3 decode hides inside network wait anyway)
    - turbo model, stability 0.5, similarity 0.75
    - never the multilingual model for English, never style above 0 —
      both make delivery slow and dull
    - their site previews are MASTERED demo clips; raw API output never
      matches them, so master locally (the ffmpeg chain in config)
    ffmpeg reads stdin as we feed it, so playback still starts before
    synthesis finishes."""
    import subprocess

    import httpx

    el = CFG["elevenlabs"]
    key = _get_elevenlabs_key()
    url = (f"https://api.elevenlabs.io/v1/text-to-speech/"
           f"{el['voice_id']}/stream?output_format=mp3_44100_128")
    proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "quiet", "-i", "pipe:0",
         "-af", el["master"],
         "-f", "s16le", "-ar", str(EL_RATE), "-ac", "1", "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    feed_error: list = []

    def _feed():
        try:
            with httpx.stream("POST", url, headers={"xi-api-key": key},
                              json={"text": text, "model_id": el["model"],
                                    "voice_settings": {
                                        "stability": 0.5,
                                        "similarity_boost": 0.75}},
                              timeout=timeout) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes(chunk_size=4096):
                    proc.stdin.write(chunk)
        except Exception as e:
            feed_error.append(e)
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    t = threading.Thread(target=_feed, daemon=True)
    t.start()
    carry = b""
    got_audio = False
    while True:
        data = proc.stdout.read(8820)
        if not data:
            break
        data = carry + data
        usable = len(data) - (len(data) % 2)
        carry = data[usable:]
        if usable:
            got_audio = True
            yield np.frombuffer(data[:usable], dtype=np.int16)
    proc.wait(timeout=10)
    if feed_error and not got_audio:
        raise feed_error[0]


_el_key_cache: str | None = None
_el_key_trail = ""        # where the key was looked for and not found
_el_explained = False     # the reason for not using ElevenLabs is logged once


def _key_slot() -> str:
    """The credential-store entry name, so someone who already keeps a key
    under their own name points at it instead of storing a second copy."""
    return str(CFG["elevenlabs"].get("key_slot") or "backtalk-elevenlabs")


def _get_elevenlabs_key() -> str:
    """The API key, from the most secure store available — NEVER from a
    file in this repo. Lookup order:
      1. macOS Keychain, item `backtalk-elevenlabs` by default (change it
         with elevenlabs.key_slot) — seed it once with:
         security add-generic-password -a "$USER" -s backtalk-elevenlabs -T /usr/bin/security -w
         (it prompts for the secret; -T lets this code read it without a
         GUI prompt every launch)
      2. Linux secret-tool (libsecret):
         secret-tool store --label backtalk service backtalk-elevenlabs
      3. the ELEVENLABS_API_KEY environment variable — the last-resort
         fallback, and the only option on Windows for now. Know the
         tradeoff: an export line in a shell profile is a plaintext key
         on disk, which is exactly what the keychain path avoids."""
    global _el_key_cache, _el_key_trail
    if _el_key_cache is not None:
        return _el_key_cache
    import subprocess
    key = ""
    # What each store answered, for the log. Exit codes and error names
    # only: nothing a store printed is ever kept.
    trail = []
    try:
        if sys.platform == "darwin":
            r = subprocess.run(["security", "find-generic-password",
                                "-s", _key_slot(), "-w"],
                               capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                key = r.stdout.strip()
            if not key:
                trail.append(f"the macOS Keychain item {_key_slot()!r} "
                             + ("is empty" if r.returncode == 0 else
                                f"could not be read (the security tool "
                                f"exited {r.returncode})"))
        elif sys.platform.startswith("linux"):
            from shutil import which
            if which("secret-tool"):
                r = subprocess.run(["secret-tool", "lookup", "service",
                                    _key_slot()],
                                   capture_output=True, text=True, timeout=5)
                if r.returncode == 0:
                    key = r.stdout.strip()
                if not key:
                    trail.append(f"secret-tool has nothing under "
                                 f"{_key_slot()!r}")
    except Exception as e:
        trail.append(f"the system credential store could not be asked "
                     f"({type(e).__name__})")
    env = os.environ.get("ELEVENLABS_API_KEY", "")
    if not env:
        trail.append("the ELEVENLABS_API_KEY environment variable is not set")
    _el_key_cache = key or env
    _el_key_trail = ", and ".join(trail)
    return _el_key_cache


def _elevenlabs_ready() -> bool:
    """True when ElevenLabs is switched on and has what it needs.

    Switched on and missing something, it says which thing in the log,
    once: this runs for every piece of every reply, and the answer does
    not change until the voice line is restarted."""
    global _el_explained
    el = CFG["elevenlabs"]
    if not el.get("enabled"):
        return False
    if not el.get("voice_id"):
        why = "it is switched on but \"voice_id\" is empty"
    elif not _get_elevenlabs_key():
        why = f"it is switched on but no API key was found: {_el_key_trail}"
    else:
        return True
    if not _el_explained:
        _el_explained = True
        log(f"[mouth] elevenlabs failed before it could start: {why}. "
            f"Speaking with {CFG['voice']} until the voice line is "
            f"restarted.")
    return False


def synth_stream(text: str, timeout: float = 30.0,
                 voice: str | None = None):
    """One sentence -> yields (sample_rate, pcm_chunk) as the TTS
    renders. ElevenLabs when configured, Kokoro otherwise — and Kokoro
    as the fallback on ANY ElevenLabs failure. Degrade, never mute."""
    if _elevenlabs_ready():
        try:
            for pcm in _stream_elevenlabs(text, timeout):
                yield EL_RATE, pcm
            return
        except Exception as e:
            log(f"[mouth] elevenlabs failed ({str(e)[:60]}) — "
                f"falling back to {CFG['voice']}")
    for pcm in _stream_kokoro(text, voice):
        yield KOKORO_RATE, pcm


_speaker_warned = False
_rate_warned: set = set()


def _speaker_index():
    """Resolve speaker_device (a device NAME) to an index, or None for the
    system default, which is also what an empty setting means.

    The same rules as ears._mic_index, for the same reason: a name and
    never an index, looked up again every time the stream opens, exact
    name first and then the first case-insensitive substring.
    """
    global _speaker_warned
    want = str(CFG.get("speaker_device", "") or "").strip()
    if not want:
        return None
    try:
        devices = sd.query_devices()
    except Exception as e:
        log(f"[mouth] could not list audio devices ({e}), so the default "
            f"speaker is used")
        return None
    outs = [(i, d) for i, d in enumerate(devices)
            if d.get("max_output_channels", 0) > 0]
    for i, d in outs:
        if d["name"] == want:
            _speaker_warned = False
            return i
    low = want.lower()
    for i, d in outs:
        if low in d["name"].lower():
            _speaker_warned = False
            return i
    if not _speaker_warned:         # once per disappearance, not per sentence
        _speaker_warned = True
        log(f"[mouth] speaker_device {want!r} not found, so the system "
            f"default is used. Outputs I can see: "
            f"{[d['name'] for _, d in outs]}")
    return None


def _speaker_format(rate: int) -> tuple[int, int]:
    """(times each sample is repeated, channels) for the output stream.

    (1, 1) unless backtalk.json says otherwise: the engine's own rate in
    one channel. speaker_channels 2 sends the same audio to both
    channels. speaker_rate opens the device at that rate and repeats each
    sample to fill it, which is exact and leaves no seam between blocks,
    and is only possible when the rate is a whole multiple of the
    engine's (24000 -> 48000). Any other rate is left alone and said so
    once, because honouring it would take a real resampler.
    """
    try:
        channels = int(CFG.get("speaker_channels") or 1)
    except (TypeError, ValueError):
        channels = 1
    channels = 2 if channels == 2 else 1
    try:
        want = int(CFG.get("speaker_rate") or 0)
    except (TypeError, ValueError):
        want = 0
    repeat = 1
    if want > 0 and want != rate:
        if want % rate == 0 and want // rate <= 8:
            repeat = want // rate
        elif (want, rate) not in _rate_warned:
            _rate_warned.add((want, rate))
            log(f"[mouth] speaker_rate {want} is not a whole multiple of "
                f"this voice's {rate} Hz, so it is not applied and the "
                f"voice plays at {rate} Hz")
    return repeat, channels


def _audio_epoch() -> int:
    """How many times the ears have rebuilt the audio system.

    Read through sys.modules, so that speaking by itself
    (python -m backtalk.mouth) does not load the listening side. With no
    ears loaded nothing can have rebuilt anything."""
    return getattr(sys.modules.get("backtalk.ears"), "audio_epoch", 0)


_mouths: list = []    # every Mouth made in this process, for speaking_now()


def speaking_now() -> bool:
    """True while any Mouth has a reply on the speaker.

    The ears ask before they rebuild the audio system after a silent
    hold (ears._dead_hold): the rebuild closes every open stream, and it
    must not land under a reply that is playing."""
    return any(m.speaking for m in list(_mouths))


_END = object()       # closes a piece's audio queue: nothing more is coming


class _Piece:
    """One queued chunk of speech on its way from text to the speaker."""
    __slots__ = ("gen", "text", "directions", "audio", "picked", "started",
                 "played", "voice")

    def __init__(self, gen: int, text: str, directions, started=None,
                 played=None, voice=None):
        self.voice = voice               # None = the configured voice
        self.gen = gen                   # Mouth._gen when it was queued
        self.text = text                 # "" when it carries only directions
        self.directions = directions
        # Called once, when the first of this piece has gone to the
        # speaker, or never if it is interrupted before that.
        self.started = started
        # An event that is set once the whole of this piece has gone to
        # the speaker, or never if it is interrupted or fails before
        # that. None when nobody asked.
        self.played = played
        # (rate, pcm) blocks as they render, then _END or the exception
        # that ended the rendering.
        self.audio: queue.Queue = queue.Queue()
        self.picked = threading.Event()  # the speaker thread has taken it


class Mouth:
    def __init__(self):
        from backtalk.ducking import Ducker
        self._q: queue.Queue = queue.Queue()     # pieces waiting to render
        # The one piece the renderer is allowed to be ahead of the speaker.
        self._ready: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        # THE INTERRUPT IS A COUNTER, NOT A FLAG. shut_up() bumps it, and
        # every piece carries the value it was queued under, so a piece
        # from before the bump is dead wherever it is: waiting, rendering,
        # rendered ahead, or halfway through playing. Nothing ever clears
        # it, so speech queued straight after an interrupt cannot cancel
        # the interrupt before the speaker has obeyed it.
        self._gen = 0
        # Pieces accepted by say() and not yet finished. "Finished" is
        # played, failed or thrown away, whichever thread did it.
        self._owed = 0
        self._closing = 0    # end-of-reply signals being written right now
        self._speaking = threading.Event()
        self._voiced = False   # speaker thread only: this reply has had words
        # The one persistent output stream (audio law #1).
        # Worker-thread-only — never touch from other threads.
        self._out: sd.OutputStream | None = None
        self._out_rate: int | None = None
        self._out_repeat = 1             # see _speaker_format
        self._out_channels = 1
        self._out_epoch = 0              # _audio_epoch() when it was opened
        self._out_said = None            # the last "speaker:" line logged
        self.ducker = Ducker()  # public: PTT ducks for the USER's voice too
        _mouths.append(self)
        self._renderer = threading.Thread(target=self._render_run, daemon=True)
        self._renderer.start()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @property
    def speaking(self) -> bool:
        return self._speaking.is_set()

    def _accept(self, text: str, directions=None, started=None,
                played=None, voice=None):
        with self._lock:
            self._owed += 1
            self._q.put(_Piece(self._gen, text, directions, started,
                               played, voice))

    def say(self, text: str, started=None, voice: str | None = None):
        """Queue text (split to sentences) for speech.

        `started`, when given, is called once, with no arguments, at the
        moment the first block of the text's first sentence has gone to
        the speaker. It is never called for text that is interrupted
        before that. It runs on the speaker thread, between two blocks
        of audio, so it must do next to nothing: the permission gate
        uses it to note the time a sentence began to play.

        Returns an event that is set once the last sentence of the text
        has gone to the speaker whole. It stays clear for text that is
        interrupted, or fails, before that. None when there was nothing
        to say."""
        from backtalk import signals
        # Every line of the voice line's own is captioned for the chat
        # window. Silent mode: captioned only, never spoken.
        speaker = (CFG.get("local_llm", {}).get("name") if voice
                   else CFG.get("name"))
        signals.transcript(speaker or "agent", text)
        if signals.is_silent_mode():
            return None
        sentences = split_sentences(text)
        played = threading.Event() if sentences else None
        for i, s in enumerate(sentences):
            self._accept(s, started=started, voice=voice,
                         played=played if i == len(sentences) - 1 else None)
            started = None
        return played

    def say_chunk(self, text: str, directions=None):
        """Queue text as ONE TTS request, no sentence splitting — fuller
        chunks get livelier prosody (single short sentences come out
        dull).

        `directions` are the stage directions this chunk carried. They are
        published on the signal bus when this chunk's audio STARTS, which
        is why they travel with it instead of firing at parse time.

        Directions with no text are queued as well, as a piece that plays
        nothing. They are published when the speaker thread reaches that
        piece, which is after everything queued before it has played, and
        an interrupt drops it like any other piece."""
        from backtalk import signals
        text = text.strip()
        if signals.is_silent_mode():
            text = ""          # directions still publish; no audio
        if text or directions:
            self._accept(text, directions or None)

    def shut_up(self):
        """Barge-in: stop current playback and flush everything queued,
        the piece rendered ahead included."""
        dropped = 0
        with self._lock:
            self._gen += 1
            try:
                while True:
                    self._q.get_nowait()
                    dropped += 1
            except queue.Empty:
                pass
        if dropped:
            self._finished(dropped)

    def shutdown(self):
        """Exit path: stop playback and restore the music SYNCHRONOUSLY
        (the debounced restore timer dies with the process otherwise)."""
        self.shut_up()
        self.ducker.restore_now()

    def wait_done(self, timeout: float | None = None):
        """Block until everything queued has been spoken and the signal
        bus has been told so. A piece counts from the moment say()
        accepts it, so there is no instant between queueing a line and it
        starting in which this returns early."""
        import time
        deadline = None if timeout is None else time.time() + timeout
        while self._owed > 0 or self._speaking.is_set() or self._closing:
            time.sleep(0.05)
            if deadline and time.time() > deadline:
                return

    def _finished(self, n: int = 1):
        """n accepted pieces are done with. Whichever thread brings the
        count to zero is the one that says the reply has stopped, which
        is why this is the only place that clears "speaking": a piece can
        be thrown away by the renderer or by shut_up() as well as played
        out by the speaker thread, and the flag must clear in every case."""
        from backtalk import signals
        with self._lock:
            self._owed -= n
            quiet = self._owed <= 0 and self._speaking.is_set()
            if quiet:
                # In this order: wait_done reads the three without the
                # lock, and must never find all of them clear before the
                # signals below are written.
                self._closing += 1
                self._speaking.clear()
        if quiet:
            # The reply has genuinely stopped talking, as opposed to
            # the gap between two sentences of the same reply.
            try:
                signals.reply_done()
                self.ducker.speech_end()
                signals.set_state("idle")
            finally:
                with self._lock:
                    self._closing -= 1

    def _render_run(self):
        """The renderer thread: text in, audio out, one piece at a time.

        It never touches the speaker. A piece is handed to the speaker
        thread BEFORE it is rendered, so playback can start on the first
        audio; the hand-over blocks while the speaker still has a piece
        waiting, which is what keeps this one piece ahead and no more
        (and, for ElevenLabs, caps what an interrupted reply can waste
        at one paid piece)."""
        while True:
            piece = self._q.get()
            try:
                while piece.gen == self._gen:
                    try:
                        self._ready.put(piece, timeout=0.05)
                        break
                    except queue.Full:
                        pass
                else:
                    self._finished()     # interrupted before the hand-over
                    continue
                self._render(piece)
            except Exception as e:       # this thread outlives any one piece
                log(f"[mouth] render error: {e}")

    def _render(self, piece: _Piece):
        """Render one piece into its own queue. Never raises, and always
        closes the queue, with _END or with the exception that stopped
        it: the speaker thread is waiting on it, and a piece left open
        would hold the voice until the next interrupt."""
        try:
            if not CFG.get("prepare_ahead", True):
                # One at a time: render only once the piece before it has
                # finished playing and the speaker has taken this one.
                while not piece.picked.wait(0.05) and piece.gen == self._gen:
                    pass
            # A piece interrupted before its rendering began is never
            # sent to the engine: nobody will hear it, and with
            # ElevenLabs it is a paid request. Nor is a piece with no
            # words: there is nothing to render.
            if piece.text and piece.gen == self._gen:
                gen = synth_stream(piece.text, voice=piece.voice)
                try:
                    for item in gen:
                        if piece.gen != self._gen:
                            break        # nobody will hear the rest
                        piece.audio.put(item)
                finally:
                    gen.close()
        except Exception as e:
            piece.audio.put(e)
        else:
            piece.audio.put(_END)

    def _next_audio(self, piece: _Piece):
        """The piece's next (rate, pcm), _END once it is complete, or None
        when an interrupt lands while waiting for the renderer. Raises
        what the renderer raised."""
        while piece.gen == self._gen:
            try:
                item = piece.audio.get(timeout=0.05)
            except queue.Empty:
                continue
            if isinstance(item, Exception):
                raise item
            return item
        return None

    def _run(self):
        """The speaker thread: the only one that touches the stream."""
        from backtalk import signals
        while True:
            piece = self._ready.get()
            piece.picked.set()
            try:
                if piece.gen != self._gen:
                    continue             # interrupted while it waited
                starting = not self._speaking.is_set()
                if starting:
                    self._speaking.set()
                    self._voiced = False
                # The first piece of a reply that has words in it. A piece
                # with no words makes no sound, so the music is not dipped
                # for it and the bus is not told "speaking".
                voice = bool(piece.text) and not self._voiced
                if voice:
                    self._voiced = True
                    # Once per reply, not once per piece: on a Mac each
                    # ask starts a helper process, and with no music
                    # playing that is a pause between two pieces of the
                    # same reply.
                    self.ducker.speech_start()
                signals.static_stop()     # thinking sound dies when speech starts
                if voice:
                    # Once per reply as well. Between two pieces of one
                    # reply this thread is between two blocks of audio,
                    # and a slow disk there is a tick in the speaker. The
                    # waveform writer re-asserts "speaking" many times a
                    # second for as long as audio plays.
                    signals.set_state("speaking")
                self._play_piece(piece)
            except Exception as e:
                log(f"[mouth] synth/play error: {e}")
            finally:
                self._finished()

    def _get_out(self, rate: int) -> sd.OutputStream:
        """The long-lived stream (audio law #1). Reopened only when the
        sample rate changes (ElevenLabs 44.1k <-> Kokoro 24k fallback:
        rare, costs at most one blip on the switch)."""
        if self._out is not None and self._out_epoch != _audio_epoch():
            self._drop_out()
        if self._out is not None and self._out_rate == rate:
            # Guarded, because the stream can die UNDER us: the ears
            # rebuild the whole audio system to recover from a device
            # change (see ears._reopen_after_device_change), and that
            # closes every open stream including this one. Touching a
            # dead stream raises rather than returning False, so the
            # check has to be the try, not an `if`. Falling through
            # rebuilds it, which is what the rest of this method does.
            try:
                if not self._out.active:
                    self._out.start()
                return self._out
            except Exception:
                log("[mouth] the output stream went away, reopening")
        self._drop_out()
        self._out = self._open_out(rate)
        self._out_rate = rate
        self._out.start()
        return self._out

    def _open_out(self, rate: int) -> sd.OutputStream:
        """Open the output stream for an engine rate.

        With no speaker setting in backtalk.json this is the system
        default device at the engine's own rate, one channel. A setting
        that will not open falls back to exactly that and says so: the
        voice ends up on the wrong speaker, never on none."""
        dev = _speaker_index()
        repeat, channels = _speaker_format(rate)
        if dev is None and repeat == 1 and channels == 1:
            out = sd.OutputStream(samplerate=rate, channels=1, dtype="int16")
        else:
            try:
                out = sd.OutputStream(device=dev, samplerate=rate * repeat,
                                      channels=channels, dtype="int16")
            except Exception as e:
                log(f"[mouth] could not open the speaker the way "
                    f"backtalk.json asks ({e}). Using the system default "
                    f"at {rate} Hz, one channel.")
                repeat = channels = 1
                out = sd.OutputStream(samplerate=rate, channels=1,
                                      dtype="int16")
        self._out_repeat, self._out_channels = repeat, channels
        self._out_epoch = _audio_epoch()
        self._log_out(out, rate * repeat, channels)
        return out

    def _log_out(self, out, rate: int, channels: int):
        """Say which device the voice is on and in what format, whenever
        that changes. A device that accepts the audio and plays nothing
        looks exactly like a working one from in here, so the log has to
        carry what was opened."""
        try:
            info = sd.query_devices(out.device)
            name = info["name"]
            own = int(info.get("default_samplerate") or 0)
        except Exception:
            name, own = "the system default", 0
        line = (f"[mouth] speaker: {name}, {rate} Hz, "
                f"{'two channels' if channels == 2 else 'one channel'}")
        if own and own != rate:
            line += f" (the device's own rate is {own} Hz)"
        if line != self._out_said:
            self._out_said = line
            log(line)

    def _put(self, out, pcm):
        """Write one block of engine audio in the stream's format."""
        if self._out_repeat > 1:
            pcm = np.repeat(pcm, self._out_repeat)
        if self._out_channels > 1:
            pcm = np.repeat(pcm[:, None], self._out_channels, axis=1)
        out.write(pcm)

    def _cut(self):
        """Barge-in cut: stop feeding audio and pad the line with a beat
        of silence — the stream itself NEVER stops (an abort+restart here
        re-triggers the onset blip on latch-happy audio setups). Cost:
        the device buffer (~0.1s) plays out after the kill order — half a
        syllable of tail."""
        try:
            zeros = np.zeros(2205, dtype=np.int16)
            for _ in range(3):
                self._put(self._out, zeros)
        except Exception:
            self._drop_out()

    def _drop_out(self):
        """Close and forget the stream — the next sentence reopens
        fresh. The self-heal path for device errors (interface
        unplugged, audio mixer restarted).

        A stream from before the ears rebuilt the audio system is only
        forgotten. The rebuild closed it, and the library may have given
        its handle to a newer stream since, the microphone's included,
        so closing it again could close that one."""
        if self._out is not None and self._out_epoch == _audio_epoch():
            try:
                self._out.close(ignore_errors=True)
            except Exception:
                pass
        self._out = None
        self._out_rate = None

    def _play_piece(self, piece: _Piece, block: int = 2205,
                    prebuffer_s: float = 0.75):
        """Play one piece as it renders, with the head-start buffer (audio
        law #2). An interrupt is noticed within one block (~50ms). The
        sample rate comes from whichever engine actually answered."""
        from backtalk import signals
        head: list = []
        banked = 0
        rate = None
        more = True
        while more:
            item = self._next_audio(piece)
            if item is None:
                return                   # interrupted before any sound
            if item is _END:
                more = False
                break
            rate, pcm = item
            head.append(pcm)
            banked += len(pcm)
            if banked >= int(rate * prebuffer_s):
                break
        if rate is None:
            # Nothing to play: the piece has no words, or the engine made
            # no audio of them. Its turn has come all the same, so its
            # directions are published here. The interrupt counter is
            # read and the directions are handed over under the lock
            # shut_up() takes to move it: once shut_up() has returned,
            # nothing queued before it can reach the bus this way.
            with self._lock:
                live = piece.gen == self._gen
                if live and piece.directions:
                    signals.direction(piece.directions)
            if live and not piece.text and piece.played is not None:
                # With no words in it, the whole of it has gone out.
                piece.played.set()
            return
        try:
            out = self._get_out(rate)
            # AUDIO STARTS HERE: the head buffer is full and the first write
            # is next. Publishing now is what puts a screen cue on the spoken
            # word rather than seconds ahead of it.
            if piece.directions:
                signals.direction(piece.directions)

            def _write(pcm):
                for i in range(0, len(pcm), block):
                    if piece.gen != self._gen:
                        return False
                    self._put(out, pcm[i:i + block])
                    # Re-check after the blocking write: a barge-in
                    # landing mid-block must not let feed_waveform
                    # re-assert "speaking" over a fresh "listening".
                    if piece.gen != self._gen:
                        return False
                    if piece.started is not None:
                        # The first block has gone to the speaker and no
                        # interrupt landed under it. That is all that is
                        # known here: what the device does with it, and
                        # when, is not.
                        note, piece.started = piece.started, None
                        try:
                            note()
                        except Exception as e:
                            log(f"[mouth] a start-of-speech note "
                                f"failed: {e}")
                    signals.feed_waveform(pcm[i:i + block])
                return True
            for pcm in head:
                if not _write(pcm):
                    self._cut()
                    return
            while more:
                item = self._next_audio(piece)
                if item is None:
                    self._cut()
                    return
                if item is _END:
                    break
                if not _write(item[1]):
                    self._cut()
                    return
            if piece.played is not None:
                # The whole piece went out, with no interrupt on the way.
                piece.played.set()
        except Exception:
            self._drop_out()
            raise


if __name__ == "__main__":
    m = Mouth()
    m.say(sys.argv[1] if len(sys.argv) > 1 else
          "Voice check. The mouth is alive, and it is very good to be heard.")
    m.wait_done(timeout=60)
