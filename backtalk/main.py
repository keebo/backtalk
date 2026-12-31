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
"""backtalk — talk to your Claude Code agent out loud.

Flow: hold the key and speak -> local transcription -> your agent's warm
Claude session streams the reply -> sentences go to the mouth the moment
they complete (~1-2s to first audio on warm turns). The greeting plays
over a hidden warmup query so the first real turn is already hot.

Typing in this terminal is a first-class turn too: same conversation,
spoken reply, and typing while it talks interrupts it.

THE VOICE CONSOLE: exact phrases, spoken (or typed) alone, control the
session itself so you never go back to the keyboard: "clear the
session" / "compact the session" / "switch to the deep model" / "switch
to fable" / "switch to haiku" / "back to the fast model" / "set effort to low" (or medium,
high, max) / "usage report" / "go hands free" and "push to talk mode"
(the MIC) / "stop asking for permission" and "start asking again"
(permissions, called auto-approve, a different axis than the
microphone on purpose).
And with permission_mode "ask" (the default), gated tool calls ASK OUT
LOUD and your spoken yes or no decides them; any other answer is
passed back to the agent as the reason.

Flags:
  --open-mic   start in hands-free listening for this session (the
               config key mic_mode makes it the standing default, and
               the voice can switch live either way: "go hands free" /
               "push to talk mode"). Know the tradeoff: room audio (a
               video, music, another voice assistant) can trigger
               replies to speech never meant for the agent. The talk
               key keeps working: it interrupts, and holding it always
               gets you heard.
  --barge-in   with --open-mic: keep listening WHILE speaking.
               HEADPHONES REQUIRED — with open speakers the mic hears
               the reply and the agent interrupts itself.
  --model X    override the model for this session (full id).

Say "goodbye <name>" / "end voice mode" to hang up. Ctrl-C works.
"""
import asyncio
import json
import os
import queue
import re
import signal
import socket
import sys
import threading
import time

# Eager, synchronous, main-thread-only — before anything spawns a
# worker thread. Kokoro (via mouth's own worker thread) and mlx-lm
# (via local_llm.warm's executor thread) both trigger transformers'
# lazy-submodule loading on first touch, and doing that from two
# threads at once is a real, reproduced race: transformers' internal
# lazy-import machinery isn't thread-safe on its OWN first call,
# throwing a spurious "cannot import name 'AlbertModel' from
# 'transformers'" — confirmed 3/3 reproductions when kokoro, mlx_lm,
# and mlx_whisper import concurrently, 0/5 with this line first, 0/5
# even in the original two-way (kokoro + ears) case. This one import
# forces transformers to finish its lazy setup here, in the main
# thread, before mouth's worker thread or any run_in_executor warmup
# call can touch it — every later "import" from another thread is then
# just a fast, safe sys.modules cache hit instead of a fresh init race.
import transformers  # noqa: F401

from backtalk import router, signals
from backtalk.brain import BrainDisconnected, WarmBrain
from backtalk.config import CFG
from backtalk.ears import (Ears, PTTCapture, explain_audio_failure,
                           record_held, warm as warm_ears)
from backtalk.mouth import Mouth
from backtalk.ptt import PTTListener
from backtalk.vlog import log

NAME = CFG["name"]
QUIT_PHRASES = CFG["quit_phrases"]

# ---- THE SPOKEN PERMISSION GATE (permission_mode "ask", the default).
# When the agent wants a gated tool, the SDK routes the decision here:
# the ask is spoken, the turn pauses (the SDK waits indefinitely; the
# timeout below is ours), and the NEXT utterance or typed line is the
# answer. "yes" approves; anything else denies, with the user's own
# words passed back as the reason. Silence means no.
PERM_TIMEOUT_S = 75
_PERM = {"fut": None, "asked_at": 0.0,   # pending ask + when it was posed
         "hinted": False}                # escape-hatch hint said yet?
_CONFIRM = {"verb": None, "at": 0.0}     # pending "say confirm" + when
# The router has no memory of the conversation, so a short reply to a
# question CIPHER (either path) just asked ("yes", "no, I did") often
# carries no keyword the router can catch — and the local model, with
# zero context, answers it as a generic non-sequitur. Confirmed live,
# repeatedly: Kevin's plain "yes" to a direct question, and his
# correction "no, I did get the greeting correctly," both misrouted
# local. Fix: whenever a reply (either path) ends in "?", the very
# next utterance is forced to cloud regardless of what the router
# would have picked — a real answer needs the memory that posed the
# question in the first place.
_ROUTER_STATE = {"awaiting_answer": False, "pending_forward": None,
                  "last_local_question": None}
_INTERRUPT_ANSWER = "\x00interrupt"      # sentinel: turn is being killed
# Live AUTO-APPROVE is OUR flag, not an SDK mode flip: the CLI refuses
# a live switch INTO bypassPermissions unless it was launched with the
# danger flag, so instead the gate below auto-approves silently while
# this is on. Same behavior, no reconnect, conversation intact. A
# session that BOOTS in bypassPermissions never consults the gate at
# all; saying "start asking again" flips the SDK side live (that
# direction is allowed) and turns this off. ONLY the explicit
# bypassPermissions value arms this: any other mode (acceptEdits, plan)
# passes through to the SDK and keeps the spoken gate for whatever the
# SDK routes here. (Auto-approve is about PERMISSIONS; hands-free
# LISTENING is about the microphone: see _MIC below. Two different
# axes, deliberately never sharing a name.)
_AUTOAPPROVE = {"on": False}
# The microphone mode, switchable live by voice. "ptt" = mic closed
# except while the key is held. "open" = hands-free listening (VAD).
# The key keeps working in open mode: it interrupts, and holding it
# always gets you heard. gen bumps on every switch so an in-flight
# open-mic capture from before the switch gets discarded, never
# processed.
_MIC = {"mode": "ptt", "gen": 0, "btn": False}

# Approvals are EXACT matches after normalization, never prefixes:
# "yesterday", "yes or no", and "yes, but do not overwrite" must all
# fail. Anything that is not an exact yes DENIES, with the words passed
# back to the agent as the reason. Deny is always the default.
# Exact matches only, and the reason is in the comment on _norm_speech:
# prefix matching turns "yesterday" and "yes or no" into consent. So the
# set has to actually CONTAIN what people say -- and the phrase somebody
# reaches for is the one the prompt just put in their head. Asking for
# PERMISSION and then denying "permission granted" is the system tripping
# a user with its own vocabulary, and it quotes their words back as the
# reason for the refusal.
_YES = {"yes", "yeah", "yep", "yup", "sure", "approve", "approved",
        "go ahead", "do it", "yes please", "yes sir", "yes boss",
        "yes go ahead", "go for it", "green light", "okay", "ok", "y",
        "permission granted", "granted", "you have permission",
        "you may", "allowed", "allow it", "confirmed", "affirmative"}
_CHAIN_MARKS = ("&&", "||", ";", "|", "$(", "`", "\n")


def _norm_speech(text):
    """Lowercase, every non-letter to space, collapse. Whisper loves
    interior commas ("yes, confirm"); end-stripping alone misses them."""
    out = []
    for ch in text.lower():
        out.append(ch if "a" <= ch <= "z" else " ")
    return " ".join("".join(out).split())


def _is_quit(text: str) -> bool:
    """A quit phrase only counts when it OPENS the utterance. Real
    incident 2026-09-03: a substring check anywhere in the sentence
    disconnected the session mid-instruction because a quit phrase
    happened to appear in the middle of a long, unrelated request.
    Prefix-checked with a word-boundary guard so "hang up" doesn't also
    fire on "hang uptown"."""
    norm = _norm_speech(text)
    for q in QUIT_PHRASES:
        nq = _norm_speech(q)
        if norm == nq or norm.startswith(nq + " "):
            return True
    return False


def _deny_pending(reason=_INTERRUPT_ANSWER):
    """Resolve a pending spoken ask as a deny. Called whenever the turn
    that posed it is being interrupted, so the ask can never outlive its
    turn and hijack a later utterance (or stall the pipe drain)."""
    f = _PERM["fut"]
    if f is not None and not f.done():
        f.set_result(reason)


def _human_what(tool, tool_input, ctx):
    """The SHORT spoken form, built for a person who has never seen a
    terminal: plain words, no paths, no syntax. Built by code, never by
    the model, so it cannot understate; and every ask offers "details",
    which reads the full literal form below. (Field case: the gate read
    whole file paths and command syntax at a brand-new user.)"""
    d = tool_input or {}
    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = str(d.get("file_path") or d.get("notebook_path")
                   or "a file").replace("\\", "/")
        name = path.rsplit("/", 1)[-1]
        import os as _os
        homes = [CFG.get("agent_dir", "")] + list(CFG.get("extra_dirs")
                                                  or [])
        in_vault = any(h and path.startswith(str(h).rstrip("/") + "/")
                       for h in (CFG.get("extra_dirs") or []))
        verb = "edit" if "Edit" in tool else "create or change"
        if in_vault and name.endswith(".md"):
            return f"{verb} a note in your vault called {name[:-3]}"
        return f"{verb} a file called {name}"
    if tool == "Bash":
        cmd = " ".join(str(d.get("command", "")).split())
        first = (cmd.split() or ["a"])[0].rsplit("/", 1)[-1]
        chained = any(m in cmd for m in _CHAIN_MARKS)
        return (f"run a {first} command in the terminal"
                + (", with several chained parts" if chained else ""))
    if tool == "WebFetch":
        url = str(d.get("url", ""))
        host = url.split("//", 1)[-1].split("/", 1)[0] or "a site"
        return f"read a web page at {host}"
    name = getattr(ctx, "display_name", None) or tool
    return f"use the {name} tool"


_DETAILS = {"details", "the details", "give me details",
            "give me the details", "what command", "what is it",
            "say more", "more", "what exactly", "the exact command"}


def _full_detail(tool, tool_input, ctx):
    """The full literal form, spoken only when the person asks for
    "details". Never lets a long command hide its tail: truncation is
    DISCLOSED and shell chaining is called out (the agent composes
    tool_input itself, so this line must not be steerable into
    understatement)."""
    d = tool_input or {}
    if tool == "Bash":
        cmd = " ".join(str(d.get("command", "")).split())
        chained = any(m in cmd for m in _CHAIN_MARKS)
        line = ("a chained command: " if chained else
                "run a command: ") + cmd[:90]
        if len(cmd) > 90:
            line += (f", and {len(cmd) - 90} more characters. "
                     "Check the log before approving")
        return line
    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = str(d.get("file_path") or d.get("notebook_path")
                   or "a file").replace("\\", "/")
        bits = path.rsplit("/", 2)
        name = "/".join(bits[-2:]) if len(bits) >= 2 else path
        return f"{'edit' if 'Edit' in tool else 'write'} the file {name}"
    if tool == "WebFetch":
        return f"fetch a web page: {str(d.get('url', ''))[:70]}"
    desc = (getattr(ctx, "description", None) or "").strip()
    name = getattr(ctx, "display_name", None) or tool
    return f"use {name}" + (f", {desc[:70]}" if desc else "")


def make_permission_gate(mouth):
    from claude_agent_sdk import (PermissionResultAllow,
                                  PermissionResultDeny)

    async def gate(tool, tool_input, ctx):
        if _AUTOAPPROVE["on"]:
            return PermissionResultAllow(behavior="allow")
        what = _human_what(tool, tool_input, ctx)
        detail = _full_detail(tool, tool_input, ctx)
        loop = asyncio.get_running_loop()
        signals.static_stop()
        log(f"[perm]   asking: {what}")
        log(f"[perm]   detail: {detail}")
        if tool == "Bash":   # the FULL command always reaches the log
            log(f"[perm]   full command: {str((tool_input or {}).get('command', ''))[:2000]}")
        ask = f"Permission check. I want to {what}. Yes, no, or details?"
        if not _PERM["hinted"]:
            # the escape hatch announces itself exactly once, at the
            # moment it becomes relevant (a field case: a new user
            # couldn't find the phrase to turn the checks off)
            _PERM["hinted"] = True
            ask += (" And any time you're done with these checks, say "
                    "stop asking for permission.")
        mouth.say(ask)
        answer = None
        try:
            deadline = loop.time() + PERM_TIMEOUT_S
            while answer is None:
                fut = loop.create_future()
                _PERM["fut"] = fut
                _PERM["asked_at"] = time.monotonic()
                while True:
                    try:
                        got = await asyncio.wait_for(
                            asyncio.shield(fut), 1.0)
                        break
                    except asyncio.TimeoutError:
                        if loop.time() >= deadline:
                            fut.cancel()
                            mouth.say("No answer, so I didn't do it.")
                            log("[perm]   timed out, denied")
                            return PermissionResultDeny(
                                behavior="deny",
                                message="No spoken answer within the "
                                        "timeout; the action was not "
                                        "approved.",
                                interrupt=False)
                        # keep the ring honest while we wait
                        if not mouth.speaking:
                            signals.set_state("listening")
                if (got != _INTERRUPT_ANSWER
                        and _norm_speech(got) in _DETAILS):
                    # read the full literal form, then ask again with a
                    # fresh clock: asking for details is engagement,
                    # not silence
                    log("[perm]   details requested")
                    mouth.say(f"The details: I want to {detail}. "
                              "Yes or no?")
                    deadline = loop.time() + PERM_TIMEOUT_S
                    continue
                answer = got
        finally:
            _PERM["fut"] = None
        if answer == _INTERRUPT_ANSWER:
            log("[perm]   turn interrupted, denied silently")
            return PermissionResultDeny(
                behavior="deny",
                message="Interrupted by the user; the turn is being "
                        "cancelled.",
                interrupt=False)
        approved = _norm_speech(answer) in _YES
        # the model keeps working either way: restore the working state
        signals.set_state("working")
        signals.static_start()
        if approved:
            log("[perm]   approved by voice")
            return PermissionResultAllow(behavior="allow")
        log(f"[perm]   denied: {answer!r}")
        return PermissionResultDeny(
            behavior="deny",
            message=f'Denied by voice. The user said: "{answer[:500]}"',
            interrupt=False)
    return gate


# ---- THE VOICE CONSOLE: session verbs, spoken. Exact phrases only,
# spoken alone, so ordinary sentences can never trigger them. (Grown
# from a community member's own build shared in the Discord.)
CONSOLE_VERBS = {
    "clear":     ("clear the session", "clear the context",
                  "clear context", "fresh slate", "slash clear"),
    "compact":   ("compact the session", "compact the context",
                  "compact context", "slash compact"),
    "deep":      ("switch to the deep model", "use the deep model",
                  "slash model deep"),
    "fable":     ("switch to fable", "switch to the fable model",
                  "use fable", "use the fable model", "slash model fable"),
    "haiku":     ("switch to haiku", "switch to the haiku model",
                  "use haiku", "use the haiku model", "slash model haiku"),
    "fast":      ("switch to the fast model", "use the fast model",
                  "back to the fast model", "slash model fast"),
    "usage":     ("usage report", "slash usage"),
    "micopen":   ("go hands free", "hands free mode",
                  "hands free listening", "open mic", "open the mic"),
    "micptt":    ("push to talk", "push to talk mode",
                  "back to push to talk", "back to the button"),
    "noask":     ("stop asking for permission",
                  "stop asking permission",
                  "stop asking me for permission",
                  "turn off the permission prompt",
                  "turn off the permission prompts",
                  "turn off the permissions prompt",
                  "turn off the permissions prompts",
                  "turn off permissions", "turn off permission checks",
                  "disable the permission checks",
                  "disable permission checks", "auto approve",
                  "auto approve mode"),
    "ask":       ("start asking again", "ask before acting",
                  "ask for permission again"),
}
_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def console_match(text):
    norm = " ".join(text.lower().replace("-", " ").split()).strip(" .,!?")
    for verb, phrases in CONSOLE_VERBS.items():
        if norm in phrases:
            return verb
    for lvl in _EFFORTS:
        if norm in (f"set effort to {lvl}", f"effort {lvl}",
                    f"slash effort {lvl}"):
            return f"effort:{lvl}"
    return None


def _write_config_key(key, value):
    """The agent rewrites the config; the person never hand-edits it.
    Returns True on a persisted write. A file that fails to PARSE is
    left untouched (rewriting from {} would wipe every other setting);
    the in-memory CFG updates either way so the session behaves."""
    from backtalk.config import CONFIG_PATH
    CFG[key] = value
    try:
        data = json.loads(CONFIG_PATH.read_text())
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError) as e:
        log(f"[console] config not writable/parsable, session-only: {e}")
        return False
    data[key] = value
    try:
        CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n")
    except OSError as e:
        log(f"[console] config write failed, session-only: {e}")
        return False
    return True


def _fmt_tokens(n):
    if n >= 1_000_000:
        return f"about {round(n / 1_000_000, 1):g} million tokens"
    if n >= 1000:
        return f"about {round(n / 1000)} thousand tokens"
    return f"{n} tokens"


def _spoken_usage(sess, ctx_usage):
    """A short CFO brief of the session, written for the ear: plain
    numerals only (the TTS reads "40" fine; symbols come out garbled)."""
    turns = sess["turns"]
    parts = [f"{turns} turn{'s' if turns != 1 else ''} this session",
             _fmt_tokens(sess["out_tokens"]) + " spoken out"]
    cents = round(sess["cost"] * 100)
    if cents >= 1:
        parts.append(f"roughly {cents} cents" if cents < 100
                     else f"roughly {round(cents / 100)} dollars")
    try:
        cats = (getattr(ctx_usage, "categories", None)
                or (ctx_usage or {}).get("categories") or [])
        # the breakdown includes "Free space" and the autocompact
        # buffer; only OCCUPIED categories belong in the spoken number
        total = sum(int(c.get("tokens") or 0) for c in cats
                    if isinstance(c, dict)
                    and "free" not in str(c.get("name", "")).lower()
                    and "buffer" not in str(c.get("name", "")).lower())
        if total:
            parts.append(_fmt_tokens(total)
                         + " sitting in the context window")
    except Exception:
        pass
    return ". ".join(parts) + "."

_PASTE_ON = "\x1b[200~"    # bracketed-paste markers (we enable the mode below)
_PASTE_OFF = "\x1b[201~"


# <<anything>> is a stage direction: lifted out, never spoken, published on
# the bus when the audio carrying it starts. Bounded so a runaway model cannot
# swallow a paragraph into one "tag".
_DIRECTION_TAG = re.compile(r"<<([^<>]{1,80})>>")


def _clean_typed(line: str) -> str:
    """Scrub terminal-copy artifacts: blockquote gutter glyphs and stray
    whitespace (copying from a CLI chat render drags bars along)."""
    line = line.strip()
    while line[:1] in ("▎", "│", ">"):
        line = line[1:].lstrip()
    return line


def _join_paste(body: str) -> str:
    """Pasted blob -> one clean message (gutters scrubbed, lines joined)."""
    parts = [_clean_typed(l) for l in body.split("\n")]
    return " ".join(" ".join(p for p in parts if p).split())


def _typed_reader_pipe(q: "queue.Queue[str]", fd: int):
    """Non-tty stdin (pipes/tests): line assembly with paste markers."""
    import os
    pend = ""
    while True:
        try:
            b = os.read(fd, 65536)
        except OSError:
            return
        if not b:
            return
        pend += b.decode("utf-8", "replace")
        while True:
            if _PASTE_ON in pend:
                if _PASTE_OFF not in pend:
                    break
                head, rest = pend.split(_PASTE_ON, 1)
                body, pend = rest.split(_PASTE_OFF, 1)
                *hlines, hpart = head.split("\n")
                for l in hlines:
                    l = _clean_typed(l)
                    if l:
                        q.put(l)
                text = _join_paste(hpart + body)
                if text:
                    q.put(text)
                continue
            if "\n" in pend:
                line, pend = pend.split("\n", 1)
                line = _clean_typed(line)
                if line:
                    q.put(line)
                continue
            break


def _typed_reader_simple(q: "queue.Queue[str]"):
    """Windows (no termios): plain line input on a thread. Pastes work;
    they just echo normally instead of collapsing to a count."""
    while True:
        try:
            line = _clean_typed(input())
        except (EOFError, OSError):
            return
        if line:
            q.put(line)


def _typed_reader(q: "queue.Queue[str]"):
    """Terminal stdin -> typed messages (daemon thread). Typed lines are
    first-class turns: same pipeline as a spoken utterance, spoken reply.

    On a POSIX tty we OWN the input line (cbreak: no kernel echo, no
    canonical buffering — the little line editor below echoes keys,
    handles backspace, and assembles bracketed pastes invisibly). The
    kernel's canonical mode is unfixable for pastes: it echoes the
    markers as visible junk and holds unfinished marker lines hostage.
    Pastes show as `[pasted N chars]`; Enter sends everything as ONE
    message. Ctrl-C still works (ISIG stays on); termios restored at
    exit."""
    import atexit
    import os
    fd = sys.stdin.fileno()
    if not os.isatty(fd):
        _typed_reader_pipe(q, fd)
        return
    try:
        import termios
        import tty as _tty
    except ImportError:            # Windows: no termios — simple reader
        _typed_reader_simple(q)
        return
    old = termios.tcgetattr(fd)
    _tty.setcbreak(fd)                      # ECHO+ICANON off, ISIG kept
    sys.stdout.write("\x1b[?2004h")         # bracket pastes, please
    sys.stdout.flush()

    def _restore():
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:
            pass
        sys.stdout.write("\x1b[?2004l")
        sys.stdout.flush()
    atexit.register(_restore)

    MARKS = (_PASTE_ON, _PASTE_OFF)

    def _partial_tail(s: str) -> int:
        """Length of a trailing partial paste-marker (hold it for the
        next read)."""
        for m in MARKS:
            for k in range(min(len(s), len(m) - 1), 0, -1):
                if m.startswith(s[-k:]):
                    return k
        return 0

    buf = ""          # the input line being composed
    paste = None      # accumulating paste body, or None
    pend = ""
    while True:
        try:
            b = os.read(fd, 4096)
        except OSError:
            _restore()
            return
        if not b:
            _restore()
            return
        pend += b.decode("utf-8", "replace")
        keep = _partial_tail(pend)
        proc = pend[:len(pend) - keep] if keep else pend
        pend = pend[len(pend) - keep:] if keep else ""
        i = 0
        while i < len(proc):
            if paste is not None:
                j = proc.find(_PASTE_OFF, i)
                if j < 0:
                    paste += proc[i:]
                    break
                paste += proc[i:j]
                i = j + len(_PASTE_OFF)
                text = _join_paste(paste)
                paste = None
                if text:
                    if buf and not buf.endswith(" "):
                        buf += " "
                    buf += text
                    sys.stdout.write(text if len(text) <= 60
                                     else f"[pasted {len(text)} chars]")
                    sys.stdout.flush()
                continue
            if proc.startswith(_PASTE_ON, i):
                paste = ""
                i += len(_PASTE_ON)
                continue
            ch = proc[i]
            i += 1
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                line = buf.strip()
                buf = ""
                if line:
                    q.put(line)
            elif ch in ("\x7f", "\x08"):     # backspace
                if buf:
                    buf = buf[:-1]
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch >= " " or ch == "\t":    # printable: echo + collect
                buf += ch
                sys.stdout.write(ch)
                sys.stdout.flush()


def _browser_typed_reader(q: "queue.Queue[str]"):
    """Silent mode's chat box (ai-visualizer's /type endpoint) -> typed
    messages (daemon thread), feeding the SAME queue _typed_reader does
    for terminal typing. A submitted line is a first-class turn either
    way -- same pipeline as a spoken utterance, just captioned instead
    of spoken (mouth.py refuses to enqueue any audio while silent)."""
    while True:
        text = signals.get_typed_input()
        if text:
            q.put(text)
        time.sleep(0.25)


# Raised 2026-09-07 after Kevin's real first job (a 12,693-char HTML
# deck) tripped the original 12,000 cap, which turned out to be an
# overly conservative guess sized against edit_max_tokens (1200, the
# OUTPUT budget) rather than checked against Rosa's actual INPUT
# capacity. Confirmed directly: mlx_lm's loaded ModelArgs reports
# max_position_embeddings=32768 for Qwen2.5-7B-Instruct-4bit -- 40,000
# chars leaves comfortable headroom under that real ceiling (prompt +
# system text + the 1200-token output all have to fit inside it) while
# staying well clear of the point where a quantized 7B model's
# summarization quality would start to degrade on an overlong context.
ROSA_QUEUE_MAX_CHARS = 40000


def _rosa_queue_loop():
    """Drains the Rosa job queue (ai-visualizer's /rosa_submit writes to
    it; the reactor face's queue/outbox pop-outs poll it) -- Kevin's ask
    2026-09-07: hand Rosa a specific file or pasted text plus an
    instruction from the face itself, no live conversation turn needed.

    Runs as its own daemon thread, independent of any live turn, since
    MLX generation is blocking work anyway and this has nothing to do
    with the async event loop driving actual conversation. One job at a
    time, oldest pending first -- local_llm's model/lock is a single
    shared instance, so there is no real parallelism to gain by doing
    otherwise, only contention to avoid.

    Same boundary as every other Rosa feature: THIS function (deterministic
    backtalk code) does every file read and write. Rosa never touches the
    filesystem herself -- delegate() just gets a prompt string, same as
    when Cipher calls it directly via scripts/rosa_ask.py. Kevin building
    a UI that hands her jobs directly, bypassing Cipher, is a deliberate
    expansion of delegate()'s original "Cipher decides it's self-contained"
    framing -- Kevin's own call to make for his own tool.

    KNOWN LIMITATION: only runs while backtalk itself is running -- there
    is no separate watcher process, so a job submitted while backtalk is
    down just waits in the queue until the next launch."""
    from pathlib import Path

    from backtalk import local_llm

    while True:
        try:
            jobs = signals.rosa_read_queue()
            job = next((j for j in jobs if j.get("status") == "pending"), None)
            if job is None:
                time.sleep(2.0)
                continue
            job["status"] = "running"
            signals.rosa_write_queue(jobs)
            try:
                if job.get("file_path"):
                    content = Path(job["file_path"]).expanduser().read_text(
                        encoding="utf-8", errors="replace")
                else:
                    content = job.get("text") or ""
                if len(content) > ROSA_QUEUE_MAX_CHARS:
                    raise ValueError(
                        f"input is {len(content)} chars, over the "
                        f"{ROSA_QUEUE_MAX_CHARS}-char cap for a single job")
                prompt = f"{job['instruction']}\n\n{content}"
                result = local_llm.delegate_job(prompt)
                out_dir = Path(CFG.get("local_llm", {}).get("edit_output_dir")
                               or "/Users/brown/Documents/Rosa")
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"job-{job['id']}.txt"
                out_path.write_text(result or "", encoding="utf-8")
                job["status"] = "done"
                job["result_path"] = str(out_path)
            except Exception as e:
                job["status"] = "error"
                job["error"] = str(e)[:200]
                log(f"[rosa-queue] job {job['id']} failed: {e!r}")
            signals.rosa_write_queue(jobs)
        except Exception as e:
            log(f"[rosa-queue] loop error: {e!r}")
            time.sleep(2.0)


def _thread_monitor_loop():
    """Watches this process's own OS thread count for the rest of its
    life -- added 2026-11-24 after a real crash (TROUBLESHOOTING.md's
    2026-11-24 entry) where a backtalk process up for ~5d21h died with
    800 OS threads, 755 of them leaked MLX `StreamThread` scheduler
    workers, aborting with a Metal GPU assertion failure. The exact
    leaking call site (which of mouth/ears/local_llm, under what
    trigger) is still unknown -- the short synthetic repro scripts
    (repro_mlx_stream_leak*.py) never ran long enough to surface it.

    This doesn't fix the leak -- it logs a real growth curve into
    backtalk.log so the NEXT crash can be correlated against this same
    log's own activity (state transitions, which subsystem was talking
    when the count ticked up) instead of needing another blind multi-
    day wait for a fresh crash-reporter dump to even confirm the shape
    of the problem again.

    `ps -M <pid>` (not `threading.active_count()`, which only sees
    Python-level Thread objects, not MLX's native scheduler threads) --
    the same tool the crash reporter itself counts with, and what
    repro_mlx_stream_leak.py already used for the same reason.

    Every 15 minutes: frequent enough to build a real curve over a
    multi-day run (roughly 100-500 data points for any realistic
    uptime before the next crash) without flooding backtalk.log."""
    import subprocess

    pid = os.getpid()
    while True:
        try:
            out = subprocess.run(
                ["ps", "-M", str(pid)], capture_output=True, text=True, timeout=10
            ).stdout
            count = max(0, len([line for line in out.strip().split("\n") if line.strip()]) - 1)
            log(f"[thread-monitor] os_threads={count}")
        except Exception as e:
            log(f"[thread-monitor] failed: {e!r}")
        time.sleep(15 * 60)


async def speak_reply_local(mouth: Mouth, text: str) -> bool:
    """Answers entirely with the local model — no Claude turn at all,
    so zero tokens spent. Returns True once spoken; False if local
    generation failed, telling the caller to fall back to the normal
    cloud path rather than going silent (degrade, never mute — same
    rule mouth.py's ElevenLabs->Kokoro fallback follows).

    KNOWN LIMITATION: a barge-in cancels the awaiting task, but MLX
    generation itself has no cancellation hook, so a stray generation
    can keep running in its executor thread for a second or two after
    a cut — harmless (nothing is spoken from it, no side effects), just
    not instantly reclaimed."""
    from backtalk import local_llm

    signals.set_source("local")
    signals.set_state("thinking")
    signals.static_start()
    t0 = time.time()
    loop = asyncio.get_event_loop()
    try:
        reply = await loop.run_in_executor(None, local_llm.generate, text)
    except Exception as e:
        log(f"[local] generation failed ({e}) — falling back to cloud")
        return False
    if not reply:
        log("[local] empty reply — falling back to cloud")
        return False
    local_name = CFG.get("local_llm", {}).get("name") or "local"
    log(f"[{local_name}] ({time.time() - t0:.1f}s) {reply}")
    # Remembered unconditionally (not just when she offers to forward)
    # so "Rosa, send that to Cipher" works any time Kevin decides he'd
    # rather have Cipher's take, not just when she flags herself as
    # out of scope.
    _ROUTER_STATE["last_local_question"] = text
    if router.is_forward_offer(reply):
        # She's offering to escalate — remember the ORIGINAL question,
        # not just that an answer is pending, so a plain "yes" next
        # turn can actually resend something Cipher can act on instead
        # of arriving with zero context. Mutually exclusive with the
        # generic awaiting_answer flag below.
        _ROUTER_STATE["pending_forward"] = text
        _ROUTER_STATE["awaiting_answer"] = False
    else:
        _ROUTER_STATE["pending_forward"] = None
        _ROUTER_STATE["awaiting_answer"] = router.is_awaiting_answer(reply)
    # Written unconditionally, same as the cloud path's emit() -- found
    # 2026-09-06 while wiring silent mode that Rosa's replies never
    # reached the transcript at all, which would make silent mode go
    # completely dark for any locally-routed question.
    signals.transcript(local_name, reply)
    mouth.say(reply, voice=CFG.get("local_llm", {}).get("voice") or None)
    signals.static_stop()
    if mouth.nothing_queued():
        signals.set_state("idle")
    return True


async def speak_reply_proofread(mouth: Mouth, text: str) -> bool:
    """Proofread/tone-edit mode ("proofread this: ..."), Kevin's ask
    2026-08-31: local_llm.edit() on the given text, written to a plain
    text file he can open and copy from — never spoken aloud in full,
    since reading paragraphs back out loud is a poor way to proofread.
    Rosa has no file-write tool or agency here; this function
    (deterministic backtalk code) does the writing itself, same trust
    model as the existing log() calls — this does NOT reopen the
    no-vault-access boundary, it's a fixed, hardcoded output path with
    no LLM-directed file access at all. Returns True once handled;
    False on failure, so the caller falls back to cloud rather than
    going silent."""
    import subprocess
    from datetime import datetime
    from pathlib import Path

    from backtalk import local_llm

    signals.set_source("local")
    signals.set_state("thinking")
    signals.static_start()
    t0 = time.time()
    loop = asyncio.get_event_loop()
    try:
        edited = await loop.run_in_executor(None, local_llm.edit, text)
    except Exception as e:
        log(f"[local] edit generation failed ({e}) — falling back to cloud")
        return False
    if not edited:
        log("[local] empty edit reply — falling back to cloud")
        return False

    out_dir = Path(CFG.get("local_llm", {}).get("edit_output_dir")
                   or "/Users/brown/Documents/Rosa")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"proofread-{datetime.now():%Y-%m-%d-%H%M%S}.txt"
    out_path.write_text(edited)
    # Deterministic, not Rosa's doing — backtalk opens the one file it
    # just wrote in the default text editor. No new capability for
    # her: same fixed-path trust model as the write itself, just one
    # more step so Kevin isn't hunting for it in the folder.
    try:
        subprocess.run(["open", str(out_path)], check=False)
    except Exception as e:
        log(f"[local] couldn't auto-open {out_path}: {e}")

    local_name = CFG.get("local_llm", {}).get("name") or "local"
    log(f"[{local_name}] (edit, {time.time() - t0:.1f}s) saved to {out_path}")
    _ROUTER_STATE["awaiting_answer"] = False
    signals.static_stop()
    confirmation = (f"Done — saved the edited version to your {local_name} "
                    "folder.")
    signals.transcript(local_name, confirmation)
    mouth.say(confirmation, voice=CFG.get("local_llm", {}).get("voice") or None)
    if mouth.nothing_queued():
        signals.set_state("idle")
    return True


async def speak_reply(brain: WarmBrain, mouth: Mouth, text: str,
                       interrupted_reply: bool = False):
    """First sentence ships alone (fast start); the rest go in
    2-sentence breaths — fuller chunks get livelier prosody (single
    short sentences come out flat).

    Defaults to cloud (see router.py, changed 2026-11-13) — local only
    runs when Kevin explicitly addresses Rosa by name (strip_force_local)
    or asks for a proofread. See speak_reply_local for that path.

    interrupted_reply carries the mouth.shut_up() finding from handle()
    -- deliberately NOT baked into `text` before this point. Every
    router check below (is_affirmative, is_resend_last,
    strip_force_local, the pending_forward substitution) matches
    against the RAW utterance; prepending a warning sentence first
    broke that matching outright (found live 2026-09-10: a plain "yes"
    confirming Rosa's "forward this to Cipher?" stopped being recognized
    as affirmative once the warning text came before it, silently
    losing Kevin's original question). The warning is applied once,
    below, only to whatever text actually ends up cloud-bound -- after
    every routing decision has already run on the clean original."""
    local_on = CFG.get("local_llm", {}).get("enabled")
    if local_on and router.is_resend_last(text) and \
            _ROUTER_STATE.get("last_local_question"):
        # Kevin explicitly asking to replay his last local question
        # through Cipher instead, unprompted by any offer from Rosa —
        # checked before every other branch since it's a command about
        # routing itself, not a new question to answer (so it must not
        # fall into strip_force_local and get treated as something to
        # ask Rosa just because he said her name first).
        text = _ROUTER_STATE["last_local_question"]
        _ROUTER_STATE["last_local_question"] = None
        _ROUTER_STATE["pending_forward"] = None
        _ROUTER_STATE["awaiting_answer"] = False
        signals.set_source("cloud")
    elif local_on:
        proofread_text, is_proofread = router.strip_proofread(text)
        if is_proofread:
            # An explicit, deliberate request for a specific capability
            # — wins over everything else, same priority as the
            # force-local name check below and for the same reason.
            _ROUTER_STATE["awaiting_answer"] = False
            _ROUTER_STATE["pending_forward"] = None
            if await speak_reply_proofread(mouth, proofread_text):
                return
            # Local generation itself failed — fall through to the
            # normal cloud path below instead of going silent.
            signals.set_source("cloud")
        else:
            local_text, forced_local = router.strip_force_local(text)
            if forced_local:
                # Addressing her by name ("Rosa, ...") is the most
                # explicit signal there is — it wins even over a
                # pending awaiting_answer flag, unlike the keyword
                # router below.
                _ROUTER_STATE["awaiting_answer"] = False
                _ROUTER_STATE["pending_forward"] = None
                if await speak_reply_local(mouth, local_text):
                    return
                # Local generation itself failed — fall through to the
                # normal cloud path below instead of going silent.
                signals.set_source("cloud")
            elif _ROUTER_STATE["pending_forward"]:
                # Rosa just offered to escalate the last question — a
                # plain "yes" here means "actually send it," so replay
                # the ORIGINAL question to Cipher, not this one-word
                # reply (Cipher never sees Rosa's own exchanges, so a
                # bare "yes" would arrive with no context to act on).
                # Anything else clears the offer and is treated as a
                # normal fresh utterance, not forced either direction.
                original = _ROUTER_STATE["pending_forward"]
                _ROUTER_STATE["pending_forward"] = None
                if router.is_affirmative(text):
                    text = original
                    signals.set_source("cloud")
                else:
                    text, forced = router.strip_force_cloud(text)
                    if not forced and router.route(text) == "local":
                        if await speak_reply_local(mouth, text):
                            return
                    signals.set_source("cloud")
            elif _ROUTER_STATE["awaiting_answer"]:
                # This utterance is very likely answering a question
                # CIPHER just asked (either path) — the router has no
                # conversation memory to catch that on keywords alone,
                # so skip it outright rather than risk the local model
                # getting a context-free non-sequitur.
                _ROUTER_STATE["awaiting_answer"] = False
                signals.set_source("cloud")
            else:
                text, forced = router.strip_force_cloud(text)
                if not forced and router.route(text) == "local":
                    if await speak_reply_local(mouth, text):
                        return
                    # Local generation itself failed — fall through to
                    # the normal cloud path below instead of going
                    # silent.
                signals.set_source("cloud")

    if interrupted_reply:
        # mouth.shut_up() discarded real audio -- mid-playback or still
        # queued unplayed -- so the model's own prior reply, still
        # sitting in its own conversation history, may never have
        # actually reached Kevin. Applied here, not earlier: every
        # routing decision above has already run on the clean text, so
        # this can't break is_affirmative/pending_forward matching the
        # way prepending it before routing did (see the docstring).
        text = (
            "[Your previous reply's audio was interrupted by this "
            "new message before Kevin finished hearing it -- some "
            "or all of it may never have reached him. Don't assume "
            "he heard it; if he's asking about it, answer as if "
            "he's hearing it for the first time.] " + text
        )

    t0 = time.time()
    first = True
    batch: list[str] = []
    pending: list[str] = []          # directions waiting for their chunk
    full_reply: list[str] = []       # accumulated for the question-ending check below

    def emit(raw: str):
        nonlocal first, batch, pending
        # STAGE DIRECTIONS: your agent may write <<anything>> inline. It is
        # lifted out here, never spoken, and published on the signal bus when
        # this chunk's audio starts (signals.direction). backtalk has no
        # opinion on what a direction means; something watching the bus does.
        #
        # This used to strip only the ANGLE BRACKETS, which left the tag body
        # in the sentence and the TTS read it aloud.
        found = _DIRECTION_TAG.findall(raw)
        if found:
            pending += [d.strip() for d in found if d.strip()]
        raw = _DIRECTION_TAG.sub(" ", raw)
        # TTS hygiene: backticks and markdown fences are never speakable.
        s = " ".join(raw.replace("`", "").split()).strip()
        if not s:
            return
        full_reply.append(s)
        # Every sentence gets captioned, not just the ones after the
        # first -- the first branch below used to skip this call
        # entirely, silently dropping the opening sentence of every
        # reply (and the whole thing, for a one-sentence reply) from
        # the transcript panel.
        signals.transcript(NAME, s)
        if first:
            log(f"[{NAME}] ({time.time()-t0:.1f}s to first) {s}"
                + (f"  <directions: {pending}>" if pending else ""))
            mouth.say_chunk(s, pending)
            pending = []
            first = False
        else:
            log(f"[{NAME}] {s}" + (f"  <directions: {pending}>" if pending else ""))
            batch.append(s)
            if len(batch) >= 2:
                mouth.say_chunk(" ".join(batch), pending)
                pending = []
                batch = []

    try:
        async for sentence in brain.ask_stream(text):
            emit(sentence)
        # Generation is done: no more sentences are coming, so the queue
        # emptying from here on is the reply actually finishing, not a
        # gap while the agent is still working on the next chunk.
        signals.set_turn_active(False)
        if batch:
            mouth.say_chunk(" ".join(batch), pending)
            pending = []
        # ask_stream only returns after its ResultMessage, so the SDK-side
        # turn is fully over here. If nothing is left queued or playing —
        # whether because zero sentences were ever spoken, or because the
        # very last thing that happened was a silent tool call — nothing
        # else is coming to reset the bus, so settle it now. Otherwise the
        # mouth's own worker will settle it once playback actually drains.
        signals.static_stop()
        if local_on:
            _ROUTER_STATE["awaiting_answer"] = (
                bool(full_reply) and router.is_awaiting_answer(full_reply[-1]))
        if mouth.nothing_queued():
            signals.set_state("idle")
    except asyncio.CancelledError:
        signals.set_turn_active(False)
        try:
            await brain.interrupt()
        except Exception:
            pass
        raise
    except BrainDisconnected:
        # The connection died mid-turn and brain.py already rebuilt it
        # (see BrainDisconnected's docstring). Say so instead of going
        # silently stale — this used to be the failure that needed a
        # full app restart to clear.
        signals.static_stop()
        signals.set_state("idle")
        mouth.say("I lost my connection there for a second — reconnected, "
                   "go ahead and ask again.")


async def amain():
    # Clear the face's transcript and activity panels before anything else
    # runs. resume_last_session (below) reattaches the actual Claude
    # conversation — the model remembers everything — but the screen
    # starts clean on every launch regardless: what shows on load should
    # be this session only, never a previous one's leftovers.
    signals.clear_visual_history()
    open_mic = "--open-mic" in sys.argv
    barge_in = "--barge-in" in sys.argv
    model = None
    if "--model" in sys.argv:
        try:
            model = sys.argv[sys.argv.index("--model") + 1]
        except IndexError:
            pass

    CFG_BOOT_MODE = CFG["permission_mode"]
    _AUTOAPPROVE["on"] = CFG_BOOT_MODE == "bypassPermissions"
    _MIC["mode"] = "open" if (open_mic
                              or CFG.get("mic_mode") == "open") else "ptt"
    # resume_last_session: reattach to the saved conversation, if any
    resume_id = None
    if CFG.get("resume_last_session"):
        try:
            from backtalk.brain import SESSION_FILE
            with open(SESSION_FILE) as f:
                resume_id = f.read().strip() or None
        except OSError:
            resume_id = None

    mouth = Mouth()
    ears = Ears()
    brain = WarmBrain(model=model,
                      can_use_tool=make_permission_gate(mouth),
                      resume_id=resume_id)
    # Armed here, before warmup/greeting, not after -- PTTListener's
    # __init__ attaches the real OS-level key hook immediately
    # (self._listener.start()). Built this late used to leave a real
    # window where the greeting had already finished speaking (so it
    # sounded ready) but the key hook plain didn't exist yet -- a press
    # during that window did nothing, silently, at the OS level, never
    # even reaching Python to log. Confirmed live 2026-09-10: Kevin
    # spoke right after the warmup ping finished and it was never
    # captured at all. Root-caused, not guessed -- PTTListener's own
    # docstring already says __init__ starts the listener immediately.
    ptt = PTTListener(CFG["ptt_key"])
    mouth._turn_active = lambda: brain.turn_active
    mouth._turn_state = lambda: brain.current_state
    # A tool call can start (and with it, the thinking sound) while a
    # sentence from an EARLIER part of the same reply is still audibly
    # playing — static_stop() only fires at the next sentence boundary,
    # so without this the thinking sound plays right over live speech
    # until that boundary arrives. Refusing to start it at all while
    # already speaking is simpler than chasing that boundary.
    signals.is_speaking = lambda: mouth.speaking

    mode = ("hands-free listening (the talk key still works)"
            if _MIC["mode"] == "open"
            else f"push-to-talk ({CFG['ptt_key']})")
    log(f"[backtalk] up — agent={NAME} dir={CFG['agent_dir']} "
        f"model={brain.model} mic={mode} "
        f"(say 'goodbye {NAME.lower()}' to hang up)")

    # A face's page-load mic-priming (core.js's micPrime(), see
    # ai-visualizer) holds an open mic stream for the round-trip of a
    # getUserMedia() call -- macOS ducks other apps' output volume for
    # as long as anything holds one open. If that overlaps the greeting
    # (the loudest single thing this session says, and the first),
    # confirmed live 2026-09-08 as anywhere from a quiet start to the
    # whole greeting getting ducked, depending on exactly how the
    # timing landed. Two earlier attempts here both relied on ONE
    # bounded wait for the "done" signal alone -- first gated in the
    # launching shell script, then moved here (this IS the right layer:
    # launcher-agnostic, protects the greeting regardless of how
    # backtalk was started) -- but a single blind bound still isn't
    # reliable: confirmed live a real priming round-trip can take 10s+
    # under heavy system load, well past any timeout small enough to
    # not needlessly delay every greeting.
    #
    # Two-phase fix instead of a bigger guess: core.js now signals
    # BOTH when priming STARTS (before the getUserMedia() round-trip)
    # and when it's DONE. That turns this into an evidence-based
    # decision rather than one timer -- "started" never showing up
    # within a short window means priming isn't happening this session
    # at all (nothing to wait for); "started" showing up is real proof
    # it's in progress, which justifies waiting much longer for "done",
    # however long that actually takes.
    #
    # Only worth checking at all if a visualizer server is actually up
    # -- a cheap local socket probe, not either poll below, so a plain
    # restart with no face involved pays close to zero cost.
    def _visualizer_reachable() -> bool:
        try:
            with socket.create_connection(("127.0.0.1", 8790), timeout=0.3):
                return True
        except OSError:
            return False

    if await asyncio.get_running_loop().run_in_executor(None, _visualizer_reachable):
        if not signals.mic_recently_primed(3.0):
            started = False
            for _ in range(20):  # 20 * 0.25s = 5s bound: is priming even happening?
                if signals.mic_priming_recently_started(6.0):
                    started = True
                    break
                await asyncio.sleep(0.25)
            if started:
                for _ in range(80):  # 80 * 0.25s = 20s bound: real evidence it's coming
                    if signals.mic_recently_primed(3.0):
                        break
                    await asyncio.sleep(0.25)
    # The greeting is always Cipher's own voice, never Rosa's -- but
    # .voice_source is a plain file on disk with no reset-on-startup, so
    # if the PREVIOUS session's last routed turn was local (Rosa) and it
    # crashed/restarted before anything re-routed, that stale "rosa" tag
    # sits there through this entire startup and the greeting itself,
    # showing the wrong name on the face. Found live 2026-11-10 right
    # after a restart. Same root cause, different code path, as the
    # 2026-09-06 console-command fix below (_run_console_inner) --
    # explicitly stamp the source before anything that speaks as Cipher.
    signals.set_source("cloud")
    mouth.say(CFG["greeting"])

    loop = asyncio.get_event_loop()

    # External graceful hangup: a Stream Deck button (or any other
    # script) that wants to replace a running session sends SIGUSR1
    # instead of pkill's default SIGTERM, so it gets the same clean
    # goodbye as speaking the quit phrase -- signoff spoken, visualizer
    # tab closed, music restored -- rather than an unceremonious kill
    # that skips all of that. Not available on Windows (no POSIX
    # signals), so this is a silent no-op there; pkill still works, it
    # just goes back to being an abrupt kill on that platform.
    hangup_event = asyncio.Event()
    try:
        loop.add_signal_handler(signal.SIGUSR1, hangup_event.set)
    except (NotImplementedError, AttributeError):
        pass

    async def _delayed_warmup():
        # Give Kokoro's own first synthesis call (the greeting itself,
        # its slowest call all session -- see the MLX-Audio prototype
        # note's "first sentence pays a one-time compile cost" finding)
        # a clear run at the GPU before piling on two more MLX model
        # loads. Found 2026-09-01: all three landing at once was
        # stuttering the greeting specifically -- staggered instead of
        # simultaneous still hides both behind the spoken line (it's a
        # few seconds long), just not fighting Kokoro for the GPU at
        # its single most contention-sensitive moment.
        #
        # A fixed 1.5s stagger isn't actually reliable, though --
        # confirmed live 2026-09-08: under real system load, "up" to
        # local_llm actually loading measured 6s, not 1.5, and the
        # greeting was still audibly mid-speech (two underflow hits
        # logged right in that window). A blind timer can't adapt to
        # how long the greeting or this task's own scheduling actually
        # takes under current load. Wait for the real condition instead
        # -- mouth.wait_done() returns the moment the greeting's queue
        # is actually empty and playback has stopped, whatever that
        # takes -- bounded by a generous timeout so a genuinely wedged
        # mouth can't stall these warmups forever.
        await loop.run_in_executor(None, mouth.wait_done, 15.0)
        loop.run_in_executor(None, warm_ears)
        if CFG.get("local_llm", {}).get("enabled"):
            from backtalk import local_llm
            loop.run_in_executor(None, local_llm.warm)

    # Reference kept in amain()'s own frame (alive for the whole
    # session) rather than discarded -- asyncio only holds a WEAK
    # reference to a task otherwise, which risks it being garbage
    # collected mid-sleep before ever firing the warmups.
    _warmup_task = asyncio.create_task(_delayed_warmup())
    # Give Kokoro's own compile-heavy first synthesis call (queued via
    # mouth.say(greeting) just above, already running on the mouth's own
    # worker thread) a brief head start before brain.start()'s CPU-heavy,
    # deliberately-unthrottled subprocess spawn begins. This is the
    # residual contention the 2026-09-01 ears/Rosa stagger above didn't
    # cover -- confirmed by real evidence that same day: underflow
    # events clustered in a 5-second window right where Kokoro finished
    # loading and started speaking while brain connect was still running
    # underneath it. Deliberately much smaller than the 1.5s ears/Rosa
    # stagger: brain connect routinely takes several seconds on its own
    # (subprocess spawn, Claude Code init, MCP handshakes), so this
    # rounds to nothing against "Cipher ready ASAP" while still giving
    # Kokoro's specific compile window room to clear first.
    await asyncio.sleep(0.4)

    # THE BRAIN CONNECT, guarded. This is the one startup step that
    # needs a signed-in Claude Code, internet, and available usage.
    # When it fails or hangs, the mouth still works, so SAY SO instead
    # of dying silently with the face stuck on idle (a real field
    # case: the greeting played, then nothing, and on Windows the
    # window closed before anyone could read the error).
    log("[backtalk] connecting the brain...")
    try:
        await asyncio.wait_for(brain.start(), 120)

        async def _warmup():
            raw_chunks: list[str] = []
            async for chunk in brain.ask_stream(
                    "Warmup ping - reply with the single word: ready"):
                raw_chunks.append(chunk)
            reply = _DIRECTION_TAG.sub(" ", "".join(raw_chunks))
            reply = " ".join(reply.replace("`", "").split()).strip()
            # A resumed session (restart mid-conversation) can treat this
            # hidden plumbing ping as a cue to finish a real, still-pending
            # answer instead of just saying "ready" -- confirmed live
            # 2026-10-18, when a genuine troubleshooting reply was
            # generated here and silently discarded, never reaching Kevin
            # as speech or in the transcript. A short, ready-shaped reply
            # is still thrown away as pure plumbing; anything longer is a
            # real answer that has to get through.
            is_trivial = len(reply) <= 10 and "ready" in reply.lower()
            if reply and not is_trivial:
                log("[backtalk] warmup ping got a real reply, not just "
                    "'ready' -- speaking it instead of discarding it")
                signals.transcript(NAME, reply)
                mouth.say(reply)
        await asyncio.wait_for(_warmup(), 180)
    except (Exception, asyncio.TimeoutError) as e:
        kind = ("timed out" if isinstance(e, asyncio.TimeoutError)
                else f"failed: {e!r}"[:220])
        log(f"[backtalk] BRAIN CONNECT {kind}")
        mouth.say("Bad news. The voice and the face are fine, but I "
                  "couldn't reach my brain, the Claude Code session. "
                  "Check this window for the error. The usual causes: "
                  "Claude Code isn't signed in, the internet is down, "
                  "or the plan is out of usage.")
        mouth.wait_done(timeout=30)
        raise SystemExit(1)
    log("[backtalk] brain warm")
    # the hidden warmup ping is plumbing, not conversation — undo both
    # of its side effects: the tally it left behind, and the "thinking"
    # state ask_stream set on the face for a question Kevin never asked.
    brain.session.update(turns=0, out_tokens=0, in_tokens=0, cost=0.0)
    signals.set_state("idle")

    _IDLE_DRAIN_INTERVAL_S = 4.0

    async def _idle_drain_loop():
        """Safety net confirmed necessary 2026-10-02: a reply generated
        off a background task_notification, with no active ask_stream()
        call listening for it, used to sit unheard until the next real
        question's drain swept it up as discarded leftovers. Only runs
        while genuinely idle -- a real turn in flight owns the stream,
        this leaves it alone entirely while one is active."""
        while True:
            await asyncio.sleep(_IDLE_DRAIN_INTERVAL_S)
            if signals.turn_active() or mouth.speaking:
                continue
            try:
                async for sentence in brain.drain_pending():
                    s = " ".join(_DIRECTION_TAG.sub(" ", sentence)
                                  .replace("`", "").split()).strip()
                    if not s:
                        continue
                    signals.transcript(NAME, s)
                    log(f"[{NAME}] (idle-drain) {s}")
                    mouth.say_chunk(s)
            except Exception as e:
                log(f"[backtalk] idle-drain failed: {e}")

    # Reference kept alive in amain()'s own frame, same reason as
    # _warmup_task above -- asyncio only holds a weak reference otherwise.
    _idle_drain_task = asyncio.create_task(_idle_drain_loop())
    # a configured effort level applies at launch (saved by the spoken
    # "set effort to X", or written by the person's agent on request)
    boot_effort = str(CFG.get("effort") or "").strip().lower()
    if boot_effort in _EFFORTS:
        await brain.command(f"/effort {boot_effort}")
        log(f"[backtalk] effort set to {boot_effort} (from config)")
    elif boot_effort:
        log(f"[backtalk] ignoring unknown effort {boot_effort!r} in config")
    # Every session boots on CFG["model"] (the fast tier); publish that
    # so a face's model selector starts correct instead of stale from
    # the previous session's last switch.
    signals.set_model("fast")

    speak_task: asyncio.Task | None = None
    typed_q: "queue.Queue[str]" = queue.Queue()
    threading.Thread(target=_typed_reader, args=(typed_q,), daemon=True).start()
    threading.Thread(target=_browser_typed_reader, args=(typed_q,), daemon=True).start()
    threading.Thread(target=_rosa_queue_loop, daemon=True).start()
    threading.Thread(target=_thread_monitor_loop, daemon=True).start()
    typed_fut: asyncio.Future | None = None

    async def run_console(verb):
        """One voice-console verb. The current reply was already
        cancelled and awaited by handle(); the pipe gets drained here
        before the command goes out. A verb that blows up must never
        take the whole voice session down with it."""
        try:
            await _run_console_inner(verb)
        except Exception as e:
            log(f"[console] {verb} failed: {e}")
            mouth.say("That command hit an error. Check the log.")
            signals.set_state("idle")

    async def _run_console_inner(verb):
        _deny_pending()
        await brain.reset_turn()
        # Console verbs (compact, clear, model switch, effort) are always
        # handled by the main cloud agent, never Rosa -- but the stream
        # loop that drives the face's thinking/working state has no idea
        # who's asking, so without this the source tag left over from
        # whatever answered the LAST real turn (possibly "local") bleeds
        # into these commands and mislabels the face as Rosa.
        signals.set_source("cloud")
        say_after = None
        if verb == "clear":
            resp = await brain.command("/clear")
            say_after = "Cleared. Fresh slate."
        elif verb == "compact":
            mouth.say("Compacting. One moment.")
            resp = await brain.command("/compact", timeout=300)
            say_after = "Compacted. Same conversation, smaller footprint."
        elif verb == "deep":
            mouth.say("Switching to the deep model. Heads up, replies "
                      "get slower. Say back to the fast model when "
                      "you're done.")
            resp = await brain.command(f"/model {CFG['deep_model']}")
            signals.set_model("deep")
            say_after = "Deep model online, for this session only."
        elif verb == "fable":
            mouth.say("Switching to Fable. Say back to the fast model "
                      "when you're done.")
            resp = await brain.command(f"/model {CFG['fable_model']}")
            signals.set_model("fable")
            say_after = "Fable online, for this session only."
        elif verb == "haiku":
            mouth.say("Switching to Haiku. Say back to the fast model "
                      "when you're done.")
            resp = await brain.command(f"/model {CFG['haiku_model']}")
            signals.set_model("haiku")
            say_after = "Haiku online, for this session only."
        elif verb == "fast":
            resp = await brain.command(f"/model {CFG['model']}")
            signals.set_model("fast")
            say_after = "Back on the fast model."
        elif verb.startswith("effort:"):
            lvl = verb.split(":", 1)[1]
            resp = await brain.command(f"/effort {lvl}")
            saved = _write_config_key("effort", lvl)
            say_after = (f"Effort set to {lvl}, and saved as your "
                         "default." if saved else
                         f"Effort set to {lvl} for this session. The "
                         "config file couldn't be written, so it won't "
                         "stick past a restart.")
        elif verb == "usage":
            resp = ""
            mouth.say(_spoken_usage(brain.session,
                                    await brain.context_usage()))
        elif verb == "micopen":
            resp = ""
            if _MIC["mode"] == "open":
                mouth.say("Already in hands-free listening.")
            else:
                _MIC["mode"] = "open"
                _MIC["gen"] += 1
                _write_config_key("mic_mode", "open")
                log("[console] mic_mode -> open (hands-free listening)")
                mouth.say("Hands-free listening on. I'm always "
                          "listening now, so anything said in the room "
                          "can reach me. The talk key still works, and "
                          "holding it always gets you heard. Say push "
                          "to talk mode to bring the button back.")
        elif verb == "micptt":
            resp = ""
            if _MIC["mode"] == "ptt":
                mouth.say("Already on push to talk.")
            else:
                _MIC["mode"] = "ptt"
                _MIC["gen"] += 1
                _write_config_key("mic_mode", "ptt")
                log("[console] mic_mode -> ptt")
                key = str(CFG.get("ptt_key", "home")).replace("_", " ")
                mouth.say(f"Push to talk. Hold the {key} key and "
                          "talk; the mic stays closed otherwise.")
        elif verb == "noask":
            resp = ""
            _CONFIRM["verb"] = "noask"
            _CONFIRM["at"] = time.monotonic()
            mouth.say("Auto-approve means I act without asking "
                      "permission, and it becomes your saved default. "
                      "Say confirm to switch.")
        elif verb == "noask:confirmed":
            resp = ""
            saved = _write_config_key("permission_mode",
                                      "bypassPermissions")
            _AUTOAPPROVE["on"] = True
            log("[console] permission_mode -> bypassPermissions"
                + (" (saved)" if saved else " (session only)"))
            mouth.say(("Auto-approve on, and saved as your default. "
                       if saved else
                       "Auto-approve on for this session. The config "
                       "file couldn't be written, so it won't stick "
                       "past a restart. ")
                      + "Say start asking again any time to flip it "
                        "back.")
        elif verb == "ask":
            resp = ""
            saved = _write_config_key("permission_mode", "ask")
            _AUTOAPPROVE["on"] = False
            flipped = True
            if CFG_BOOT_MODE == "bypassPermissions":
                # a bypass-booted session never consults the gate, so
                # the SDK itself must flip (the safe direction is
                # allowed live). If that fails, saying "done" would be
                # a lie: the agent would keep acting silently.
                try:
                    await brain.set_permission_mode("ask")
                except Exception as e:
                    flipped = False
                    log(f"[console] live flip to ask FAILED: {e}")
            log("[console] permission_mode -> ask"
                + (" (saved)" if saved else " (session only)"))
            if flipped:
                mouth.say("Done. I'll ask out loud before real "
                          "actions"
                          + (", and that's saved as your default."
                             if saved else
                             ". The config file couldn't be written, "
                             "so tell me again after a restart."))
            else:
                mouth.say("I saved asking as your default, but this "
                          "session couldn't switch over. Restart the "
                          "voice line to get asking back.")
        else:
            resp = ""
        if say_after:
            # the CLI answers slash commands with its own text
            # (confirmations, API errors); an error outranks our line
            low = (resp or "").lower()
            if resp and ("error" in low or "invalid" in low):
                mouth.say(resp[:160])
                log(f"[console] {verb} answered: {resp[:120]}")
            else:
                mouth.say(say_after)
        signals.set_state("idle")

    async def handle(text: str, spoke_from: float | None = None,
                      already_interrupted: bool = False) -> bool:
        """Process one utterance; returns False on quit. spoke_from is
        when the utterance STARTED (the PTT press), so an answer can be
        told apart from speech that began before the ask even existed.
        already_interrupted carries forward a mouth.shut_up() result
        from BEFORE this call (the PTT press path flushes immediately
        on press, well before this function ever runs) -- without it,
        this function's own shut_up() call below would find an already-
        drained queue and wrongly report nothing was interrupted."""
        nonlocal speak_task
        log(f"[you]    {text}")
        signals.transcript("you", text)
        # A pending spoken permission ask owns the next utterance IF
        # that utterance started after the ask was posed. Speech that
        # began earlier is the user interrupting the turn, not
        # answering a question they never heard: the ask resolves as a
        # silent deny and the utterance falls through as a normal
        # interrupt. Quit wins either way, but only as an EXACT phrase
        # here ("No! Don't hang up, skip it" must stay a deny reason,
        # not kill the session).
        if _PERM["fut"] is not None and not _PERM["fut"].done():
            started_after = (spoke_from is None
                             or spoke_from >= _PERM["asked_at"])
            if _norm_speech(text) in {_norm_speech(q)
                                      for q in QUIT_PHRASES}:
                _PERM["fut"].set_result("no")
                # falls through to the quit body below
            elif started_after:
                _PERM["fut"].set_result(text)
                return True
            else:
                _deny_pending()
        # A pending auto-approve confirm owns it too, for two minutes;
        # after that it expires and speech flows normally again.
        verb = None
        if _CONFIRM["verb"]:
            pend, _CONFIRM["verb"] = _CONFIRM["verb"], None
            expired = time.monotonic() - _CONFIRM["at"] > 120
            if not expired and _norm_speech(text) in (
                    "confirm", "confirmed", "yes confirm",
                    "yes confirmed"):
                verb = pend + ":confirmed"
            elif not expired and not _is_quit(text):
                mouth.say("Staying as we are.")
                return True
        if _is_quit(text):
            if speak_task and not speak_task.done():
                speak_task.cancel()
            mouth.shut_up()
            mouth.say(CFG["signoff"])
            # mouth.say() is a no-op in silent mode (no TTS at all), and
            # unlike every normal reply this text was never separately
            # written to the transcript -- so a typed goodbye in the chat
            # window used to vanish with zero confirmation. Every other
            # reply shows up in transcript regardless of mode; the
            # signoff should too. (Kevin's ask, 2026-09-07.)
            signals.transcript(NAME, CFG["signoff"])
            mouth.wait_done(timeout=15)
            return False
        if speak_task and not speak_task.done():
            log("[turn] interrupted mid-reply by new input")
            _deny_pending()          # an ask never outlives its turn
            speak_task.cancel()
        if speak_task:
            # Let the cancellation fully land (its brain.interrupt()
            # included) BEFORE anything else touches the brain —
            # otherwise the dead turn's stop signal can race in after
            # the new query and kill the new answer (half of the
            # off-by-one bug; see brain.reset_turn for the other half).
            try:
                await speak_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            speak_task = None
        # Unconditional, not gated on speak_task.done(): text generation
        # always finishes long before its audio finishes playing, so by
        # the time new input arrives the previous task is almost always
        # already "done" even though mouth._q still has its unplayed
        # sentences queued. Gating this on task-completion was the actual
        # cause of the backlog — a finished task can still leave stale
        # audio behind for the new reply to pile up behind instead of
        # replacing. Always flush here regardless of task state.
        interrupted_reply = mouth.shut_up() or already_interrupted
        verb = verb or console_match(text)
        if verb:
            await run_console(verb)
            return True
        signals.set_state("thinking")
        signals.set_turn_active(True)
        signals.static_start()
        # Clean the pipe: drain the interrupted turn's leftovers so the
        # new question can't pair with a stale ResultMessage. A gate
        # that fired in the meantime resolves first, or the drain would
        # wait on a ResultMessage the CLI is withholding for an answer.
        _deny_pending()
        await brain.reset_turn()
        speak_task = asyncio.create_task(
            speak_reply(brain, mouth, text, interrupted_reply=interrupted_reply))
        return True

    try:
        # ONE loop, two mic modes, switchable live (_MIC). The talk key
        # is honored in BOTH modes: in hands-free listening it is the
        # interrupt and the guaranteed way to be heard over room noise.
        # `ptt` itself is constructed much earlier now, before warmup --
        # see the comment there. The open mic joins the wait-set only
        # in "open" mode; a mode switch bumps _MIC["gen"], the abort
        # callable closes the in-flight open mic promptly, and any
        # capture born under an old gen is discarded unprocessed.
        press_fut: asyncio.Future | None = None
        mic_fut: asyncio.Future | None = None
        hangup_fut = asyncio.ensure_future(hangup_event.wait())
        mic_gen_seen = _MIC["gen"]
        # The open mic yields while the BUTTON records (or the double
        # capture would turn one held utterance into two turns), and,
        # without barge-in, while the mouth speaks.
        mic_gate = (lambda: _MIC["btn"]
                    or (not barge_in and mouth.speaking))
        mic_fails = 0
        while True:
            if _MIC["gen"] != mic_gen_seen:
                mic_gen_seen = _MIC["gen"]
                # consume futures that completed under the old mode so
                # a stale press or capture can't fire after a switch
                if press_fut is not None and press_fut.done():
                    press_fut.result(); press_fut = None
                if mic_fut is not None and mic_fut.done():
                    mic_fut.result(); mic_fut = None
            if typed_fut is None:
                typed_fut = loop.run_in_executor(None, typed_q.get)
            if press_fut is None:
                press_fut = loop.run_in_executor(None, ptt.wait_press)
            waiters = {press_fut, typed_fut, hangup_fut}
            if _MIC["mode"] == "open":
                if mic_fut is None:
                    g = _MIC["gen"]
                    mic_fut = loop.run_in_executor(
                        None, lambda g=g: (g, ears.listen_once(
                            gate=mic_gate,
                            abort=lambda: _MIC["gen"] != g)))
                waiters.add(mic_fut)
            done, _ = await asyncio.wait(
                waiters, return_when=asyncio.FIRST_COMPLETED)
            if hangup_fut in done:
                # Same shutdown the spoken quit phrase triggers (signoff,
                # visualizer tab close, music restore all happen in the
                # `finally` below and in mouth/signals' own cleanup) --
                # this is just a different way in.
                log("[backtalk] SIGUSR1 received — hanging up gracefully")
                if speak_task and not speak_task.done():
                    speak_task.cancel()
                mouth.shut_up()
                mouth.say(CFG["signoff"])
                # Same transcript gap as the typed/spoken quit path above --
                # silent mode drops mouth.say() with no fallback otherwise.
                signals.transcript(NAME, CFG["signoff"])
                mouth.wait_done(timeout=15)
                return
            if typed_fut in done:
                text = typed_fut.result(); typed_fut = None
                if text and not await handle(text):
                    return
                continue
            if mic_fut is not None and mic_fut in done:
                try:
                    g, text = mic_fut.result()
                except Exception as e:
                    mic_fut = None
                    mic_fails += 1
                    if not explain_audio_failure(e):
                        log(f"[ears] open mic failed ({mic_fails}): {e!r}")
                    if mic_fails >= 3:
                        _MIC["mode"] = "ptt"
                        _MIC["gen"] += 1
                        mic_fails = 0
                        mouth.say("The open microphone keeps failing, "
                                  "so I'm switching to push to talk. "
                                  "Hold the key to reach me, and "
                                  "check this window for the error.")
                    continue
                mic_fut = None
                if g != _MIC["gen"]:
                    continue             # captured before a switch
                if text and not await handle(text):
                    return
                continue
            if press_fut in done:
                press_fut.result(); press_fut = None
                if signals.is_silent_mode():
                    # Silent mode: typed input replaces the button
                    # entirely. The key hook keeps running (so nothing
                    # breaks flipping back to voice mode mid-press), it
                    # just does nothing while silent.
                    log("[ptt] press ignored — silent mode is on")
                    continue
                # Opened HERE, first, before any of the interrupt/ducking
                # handling below -- root-caused 2026-10-11: that handling
                # (mouth.shut_up(), static_stop(), ducker.speech_start())
                # used to run BEFORE record_held() ever opened the mic,
                # and that gap -- plus the mic's own open latency on top
                # of it -- was silently eating the first word of every
                # utterance, "Cipher" included. Starting capture on this
                # line means everything said from now on is actually
                # recorded, not just whatever's left after the handling
                # below finishes.
                try:
                    capture = PTTCapture()
                except Exception as e:
                    capture = None
                    log(f"[ears] could not open mic on press: {e!r}")
                press_t = time.monotonic()
                perm_wait = (_PERM["fut"] is not None
                             and not _PERM["fut"].done())
                if speak_task and not speak_task.done() and not perm_wait:
                    log("[turn] interrupted mid-reply — key pressed")
                    speak_task.cancel()          # the button = interrupt
                # During a permission ask the TURN stays alive; the
                # press only silences playback and records the answer.
                pre_interrupted = mouth.shut_up()
                signals.static_stop()            # button kills the static too
                signals.set_state("listening")
                mouth.ducker.speech_start()      # duck NOW, while you talk
                print("[ptt] recording (release to send)...", flush=True)
                _MIC["btn"] = True               # open mic yields to the button
                try:
                    text = await loop.run_in_executor(
                        None, lambda: record_held(ptt.is_held,
                                                   capture=capture))
                except Exception as e:
                    # A device-level failure gets plain words instead of a
                    # raw exception. The pre-flight at startup cannot catch
                    # a microphone unplugged mid-session, and that is the
                    # case where the old message was worst: jargon, on
                    # every press, with the key hook still working so it
                    # looked like it was listening.
                    if explain_audio_failure(e):
                        mouth.say("I can't hear you. There's no working "
                                  "microphone I can use.")
                    else:
                        log(f"[ears] record/transcribe failed: {e!r}")
                        mouth.say("My ears hit an error. Check this "
                                  "window for the details.")
                    text = None
                finally:
                    _MIC["btn"] = False
                mouth.ducker.speech_end(0.2)     # snap back fast on release
                if not text:
                    log("[ptt] (tap or empty — ignored)")
                    signals.set_state("idle")
                    continue
                if not await handle(text, spoke_from=press_t,
                                     already_interrupted=pre_interrupted):
                    return
    except KeyboardInterrupt:
        pass
    finally:
        _MIC["gen"] += 1     # abort any live open-mic capture promptly
        if speak_task and not speak_task.done():
            speak_task.cancel()
        mouth.shutdown()  # restores the music on Ctrl-C / crash paths too
        signals.static_stop()
        signals.close_visualizer_tab()
        signals.set_state("idle")
        await brain.stop()
        log("[backtalk] hung up")


# Loopback port used purely as a mutex. Nothing is ever served on it.
_INSTANCE_PORT = 8791
_instance_lock = None


def _claim_single_instance() -> bool:
    """Refuse to be the second voice line on this machine, out loud.

    Two instances both hold the keyboard hook and both open the
    microphone, and the result looks EXACTLY like a broken talk key:
    presses register, the audio goes to whichever process won the
    device, and the loser reports an ignored tap. Nothing warned about
    it, so a user who double-clicks the Talk icon twice concludes the
    product is broken. The tell, when it was finally caught, was the
    same sentence transcribed twice at an identical timestamp.

    A bound socket is the mutex rather than a pid file, because the
    operating system releases it when this process dies HOWEVER it dies.
    A pid file outlives a crash or a force-kill and then lies about a
    process that is long gone, which is the failure it would exist to
    prevent.
    """
    global _instance_lock
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # No SO_REUSEADDR here on purpose: reuse is exactly what would let a
    # second instance bind alongside the first and defeat the whole point.
    try:
        s.bind(("127.0.0.1", _INSTANCE_PORT))
        s.listen(1)
    except OSError:
        s.close()
        return False
    _instance_lock = s
    return True


def main():
    if not _claim_single_instance():
        print("[backtalk] ANOTHER VOICE LINE IS ALREADY RUNNING on this "
              "machine, so this one is stopping.", flush=True)
        print("[backtalk] Two of them fight over the microphone and the "
              "talk key, which looks exactly like the talk key being "
              "broken. Use the window that is already open, or close it "
              "and start again.", flush=True)
        sys.exit(1)
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        print("\n[backtalk] interrupted — hanging up", flush=True)


if __name__ == "__main__":
    main()
