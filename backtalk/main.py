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
to fable" / "switch to haiku" / "back to the fast model" / "set effort
to low" (or medium, high, max) / "usage report" / "go hands free" and
"push to talk mode" (the MIC) / "stop asking for permission" and
"start asking again" (permissions, called auto-approve, a different
axis than the microphone on purpose).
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

Say "goodbye <name>" / "end voice mode", alone, to hang up. Ctrl-C works.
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
import traceback
import unicodedata

# Eager, main-thread import: mlx-lm and kokoro first touching
# transformers' lazy loader from two threads at once is a real race.
import transformers  # noqa: F401

from backtalk import router, signals
from backtalk.brain import (DIRECTION_MAX, ConnectionLost, OwnTurnStalled,
                            TurnFailed, WarmBrain)
from backtalk.config import CFG
from backtalk.ears import (Ears, MicSilent, explain_audio_failure,
                           record_held, warm as warm_ears)
from backtalk.mouth import Mouth, warm as warm_mouth
from backtalk.ptt import PTTListener
from backtalk.vlog import log

NAME = CFG["name"]
QUIT_PHRASES = CFG["quit_phrases"]

# ---- THE SPOKEN PERMISSION GATE (permission_mode "ask", the default).
# When the agent wants a gated tool, the SDK routes the decision here:
# the ask is spoken, the turn pauses (the SDK waits indefinitely; the
# timeout below is ours), and the NEXT utterance or typed line is the
# answer. "yes" approves; anything else denies, with the user's own
# words passed back as the reason. Silence means no. Two things said
# during an ask are not answers to it, and leave it open: "details", and
# the auto-approve phrase (which never approves the action that is
# waiting). A hold of the key that no words came out of (a quiet
# microphone, a mumble, a cough) is not an answer either: the person is
# told and tries again, and only the first few such holds restart the
# clock, so they cannot keep one question open for ever.
#
# A SPOKEN ANSWER COUNTS ONLY IF IT BEGAN AFTER THE VOICE STARTED TO SAY
# WHAT THE ACTION IS. The question opens with "Permission check." and
# then names the action, and the mark is the first sound of that second
# sentence. A hold of the key is timed by the key going down, and an
# utterance from the open microphone by the first sound kept of it.
# Anything that began sooner is a reply to something else, or to a
# question the person had not been asked yet. It is never the answer and
# it is not a no: the question is asked again, a few times at most, and
# then refused. (One case is a no: a hold of the key that began before
# the question was even posed refuses it and interrupts the turn.) An
# utterance from the open microphone that comes with no
# start time is treated the same way. A typed line is not held to this:
# the question is written in this window the moment it is posed, which
# is where a person typing is looking.
#
# Every press of the key silences the voice and throws away what it had
# queued. So a press that no words came of (a tap, a hold with nothing
# in it), and that cut the question off before the sentence naming the
# action had played out, has the question asked again as well, on the
# same count.
#
# NONE OF THE VOICE LINE'S OWN WORDS, SAID WHILE A QUESTION IS OPEN, IS
# A WORD ON _YES. A press that cuts the voice off mid-sentence records
# the next tenth of a second of it from open speakers, and a yes in that
# scrap would be taken for the person's. So the question asks without
# saying the word, and so does every line of the gate's own that can
# follow it: each one is spoken through _say_ours, which reads it
# against _YES first. The console's tied-up line, the usage report and
# the restart lines go to the mouth directly; none names a word on _YES.
# The
# rule stops at the voice line's own words. The agent's words are read
# out inside the question (a file's name, the first word of a command),
# and they can be a word on _YES.
PERM_TIMEOUT_S = 75
PERM_UNHEARD_RETRIES = 3                 # restarts of the clock per ask
PERM_UNSPOKEN_RETRIES = 3                # times an ask is said over again
# A hold of the key that is under way when the clock runs out is heard
# out before the refusal, for at most this much longer. A hold records
# for sixty seconds at most and is then transcribed, so this covers the
# longest one. Past it the ask is refused whatever the key is doing.
PERM_HOLD_GRACE_S = 70
_PERM = {"fut": None, "asked_at": 0.0,   # pending ask + when it was posed
         "spoken": None,                 # see _spoken_before
         "played": None,                 # see put_question
         "hinted": False,                # escape-hatch hint said yet?
         "gen": 0}                       # bumps when a turn is interrupted
# What a pending ask is handed for a hold with no words in it, and for
# anything that came too soon to be its answer or cut it off before the
# action had been read out. Objects and not strings, so nothing said or
# typed can ever be equal to either.
_UNHEARD = object()
_UNSPOKEN = object()
# One spoken question at a time. There is one slot for a pending ask, so
# a second one posed over the first would take its answer and leave the
# first to time out and be refused.
_PERM_LOCK = asyncio.Lock()
_ROUTER_STATE = {"pending_forward": None, "last_local_question": None}
ROSA_QUEUE_MAX_CHARS = 40000
_CONFIRM = {"verb": None, "at": 0.0}     # pending "say confirm" + when
# What counts as the confirm, wherever the auto-approve question is asked.
_CONFIRM_WORDS = ("confirm", "confirmed", "yes confirm", "yes confirmed")
_AUTOAPPROVE_WARNING = ("That means I act without asking permission, "
                        "and it becomes your saved default. Say confirm "
                        "to switch.")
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
        "you may", "allowed", "allow it", "confirmed", "affirmative",
        "please do"}
_CHAIN_MARKS = ("&&", "||", ";", "|", "$(", "`", "\n")


def _norm_speech(text):
    """Lowercase, every non-letter to space, collapse. Whisper loves
    interior commas ("yes, confirm"); end-stripping alone misses them."""
    out = []
    for ch in text.lower():
        out.append(ch if "a" <= ch <= "z" else " ")
    return " ".join("".join(out).split())


def _norm_phrase(text):
    """Lowercase, accents folded, everything that is not a letter or a
    digit to space, collapse. The hang-up phrases carry the agent's name,
    which can hold a digit or an accent that _norm_speech would erase,
    and Whisper spells an accented name either way."""
    out = []
    for ch in unicodedata.normalize("NFKD", str(text)).casefold():
        if not unicodedata.combining(ch):
            out.append(ch if ch.isalnum() else " ")
    return " ".join("".join(out).split())


_QUIT = {p for p in (_norm_phrase(q) for q in QUIT_PHRASES) if p}


def _is_quit(text):
    """True when the utterance IS a hang-up phrase, said alone. Whisper
    writes "Goodbye, Jarvis." for "goodbye jarvis", so both sides are
    normalized; and a sentence that only CONTAINS one ("please don't
    hang up") is a sentence for the agent, never a hang-up."""
    return _norm_phrase(text) in _QUIT


def _spoken_before(began) -> bool:
    """True when the voice had started to say what the pending
    question's action is before `began`, a time.monotonic() reading of a
    key going down or of an utterance's first sound. False when `began`
    is None.

    _PERM["spoken"] is a list the mouth adds one reading to, at the
    moment the first of the sentence that names the action has gone to
    the speaker. It stays empty for a question that is still waiting
    behind other speech, still being prepared, or was thrown away before
    that sentence. The two readings are of one clock, which on Windows
    moves in steps of about 16 thousandths of a second: equal readings
    may be in either order, so they do not count as after."""
    at = _PERM["spoken"]
    return began is not None and bool(at) and began > at[0]


def _names_a_yes(text):
    """The first run of whole words in `text` that is on _YES, read the
    way an answer is read, or None."""
    words = _norm_speech(text).split()
    longest = max(len(y.split()) for y in _YES)
    for i in range(len(words)):
        for j in range(i + 1, min(i + longest, len(words)) + 1):
            if " ".join(words[i:j]) in _YES:
                return " ".join(words[i:j])
    return None


def _say_ours(mouth, text, theirs="", **how):
    """Say a line of the voice line's own that can be on the speaker
    while a permission question is open: the question itself, what the
    gate says after it, and what the key loop says about a microphone.

    This is where the rule that none of these lines names a word on _YES
    is applied, to the line as it is about to be spoken, so it holds
    however the line was put together. `theirs` is the part of the line
    the agent chose (the action, in its short or its full form): that is
    not the voice line's to word, and it is left out of the reading. A
    line that names a word on _YES is not said, and the log says which
    word. Returns what mouth.say returns, or None for a line that was
    not said."""
    word = _names_a_yes(text.replace(theirs, " ") if theirs else text)
    if word:
        log(f"[perm]   NOT SAID: this line names {word!r}, which approves "
            f"a permission question, and a press that cut it off could "
            f"record that word: {text[:160]!r}")
        return None
    return mouth.say(text, **how)


def _deny_pending(reason=_INTERRUPT_ANSWER):
    """Resolve a pending spoken ask as a deny. Called whenever the turn
    that posed it is being interrupted, so the ask can never outlive its
    turn and hijack a later utterance (or stall the pipe drain). An ask
    still waiting its turn to be spoken dies with the turn too: the
    bump is how it finds out."""
    _PERM["gen"] += 1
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
        # Both sides in forward slashes, because a Windows folder setting
        # keeps its backslashes; and Windows paths ignore case.
        fold = str.lower if sys.platform == "win32" else str
        in_vault = any(
            h and fold(path).startswith(
                fold(str(h).replace("\\", "/").rstrip("/")) + "/")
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
                     "Check the log before you answer")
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


def _auto_approve_on(mouth):
    """Turn live auto-approve on, save it as the default, and say so.
    Reached only by the spoken phrase followed by an exact confirm."""
    saved = _write_config_key("permission_mode", "bypassPermissions")
    _AUTOAPPROVE["on"] = True
    log("[console] permission_mode -> bypassPermissions"
        + (" (saved)" if saved else " (session only)"))
    _say_ours(mouth,
              ("Done. I'll act without asking, and that's saved as "
               "your default. "
               if saved else
               "Done. I'll act without asking for this session. The "
               "config file couldn't be written, so it won't stick "
               "past a restart. ")
              + "Say start asking again any time to flip it "
                "back.")


def make_permission_gate(mouth):
    from claude_agent_sdk import (PermissionResultAllow,
                                  PermissionResultDeny)

    async def gate(tool, tool_input, ctx):
        if _AUTOAPPROVE["on"]:
            return PermissionResultAllow(behavior="allow")
        # An ask that arrives while another is being answered waits its
        # turn, and its own clock starts when it is finally spoken. If
        # the turn that wanted it is interrupted meanwhile, it is refused
        # without a word instead of being put to the person afterwards.
        gen = _PERM["gen"]
        async with _PERM_LOCK:
            if _PERM["gen"] != gen:
                log("[perm]   turn interrupted before the ask was "
                    "spoken, denied silently")
                return PermissionResultDeny(
                    behavior="deny",
                    message="Interrupted by the user; the turn is being "
                            "cancelled.",
                    interrupt=False)
            return await ask_aloud(tool, tool_input, ctx)

    async def ask_aloud(tool, tool_input, ctx):
        what = _human_what(tool, tool_input, ctx)
        detail = _full_detail(tool, tool_input, ctx)
        loop = asyncio.get_running_loop()
        signals.static_stop()
        log(f"[perm]   asking: {what}")
        log(f"[perm]   detail: {detail}")
        if tool == "Bash":   # the FULL command always reaches the log
            log(f"[perm]   full command: {str((tool_input or {}).get('command', ''))[:2000]}")
        # The question is three things said one after another: its
        # opening, the sentence that names the action, and its close.
        naming = f"I want to {what}."
        close = "Should I? Or say details."
        if not _PERM["hinted"]:
            # the escape hatch announces itself exactly once, at the
            # moment it becomes relevant (a field case: a new user
            # couldn't find the phrase to turn the checks off)
            _PERM["hinted"] = True
            close += (" And any time you're done with these checks, say "
                      "stop asking for permission.")
        answer = None
        confirming = False       # the auto-approve question is on the table
        unheard = 0              # holds with no words in them, this ask
        unspoken = 0             # times this ask had to be said over again

        def put_question():
            """Say the question from its first word.

            The mouth notes the moment the sentence that names the
            action starts on the speaker, in _PERM["spoken"]: a spoken
            answer has to have begun after that, and "Permission check."
            is said by itself so that it comes before it. What the mouth
            hands back for that sentence is kept in _PERM["played"]: an
            event that is set once the sentence has played out whole,
            and stays clear when a press cuts it off. A mouth that hands
            back nothing leaves it None, and then no asking is known to
            have been cut short."""
            spoken = []
            _PERM["spoken"] = spoken
            _say_ours(mouth, "Permission check.")
            played = _say_ours(
                mouth, naming, theirs=what,
                started=lambda: spoken.append(time.monotonic()))
            _PERM["played"] = (played if isinstance(played, threading.Event)
                               else None)
            _say_ours(mouth, close)

        def out_of_time():
            """The refusal for a question whose clock has run out."""
            _say_ours(mouth,
                      "I couldn't make out an answer, so I left it alone."
                      if unheard else "No answer, so I left it alone.")
            log("[perm]   timed out, denied")
            return PermissionResultDeny(
                behavior="deny",
                message="No spoken answer within the timeout; the action "
                        "was not approved.",
                interrupt=False)

        try:
            put_question()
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
                        # The clock does not run out under a hold of the
                        # key. The person is in the middle of answering,
                        # and a refusal spoken over them would also send
                        # their answer to the agent as a new message.
                        # What comes of the hold is judged like any other
                        # answer, and a key that stays down is not waited
                        # on past PERM_HOLD_GRACE_S.
                        late = loop.time() - deadline
                        if late >= 0 and not (
                                _MIC["btn"] and late < PERM_HOLD_GRACE_S):
                            # An answer handed over in the very instant
                            # the wait gives up is out of time too: the
                            # limit refuses, it never approves.
                            fut.cancel()
                            return out_of_time()
                        # keep the ring honest while we wait
                        if not mouth.speaking:
                            signals.set_state("listening")
                if got is _UNSPOKEN:
                    # The person has not been asked yet, or not in full:
                    # something was said before the voice had started to
                    # name the action, or a press with no words in it
                    # cut the question off before the action had been
                    # read out. Nothing in that is an answer. Like the
                    # branch below, this one never falls through to the
                    # code that reads an answer. It is asked again from
                    # its first word with a fresh clock, a few times at
                    # most: a question that keeps being cut off is
                    # refused, never left open. What is asked next is
                    # the action, so that is what is on the table.
                    unspoken += 1
                    confirming = False
                    if unspoken > PERM_UNSPOKEN_RETRIES:
                        _say_ours(mouth,
                                  "That question kept getting cut off, "
                                  "so I left it alone.")
                        log("[perm]   not heard out, or answered too "
                            f"soon, {unspoken} times; denied")
                        return PermissionResultDeny(
                            behavior="deny",
                            message="The spoken question was cut off "
                                    "before the user heard it, several "
                                    "times; the action was not approved.",
                            interrupt=False)
                    log("[perm]   not heard out, or answered too soon; "
                        "asking again")
                    put_question()
                    deadline = loop.time() + PERM_TIMEOUT_S
                    continue
                if got is _UNHEARD:
                    # The key was held and no words came of it. That is
                    # not a yes and not a no, and it settles nothing
                    # else that is on the table either: whatever was
                    # being asked is still being asked. This branch
                    # comes first and never falls through, so it cannot
                    # reach the code below that reads an answer.
                    #
                    # Neither line below names a word that answers
                    # anything on the table, the auto-approve question
                    # included.
                    unheard += 1
                    if unheard <= PERM_UNHEARD_RETRIES:
                        log("[perm]   a hold with no words in it; asking "
                            "again")
                        _say_ours(mouth,
                                  "I didn't catch that. Say it again.")
                        deadline = loop.time() + PERM_TIMEOUT_S
                    elif loop.time() >= deadline:
                        # Holds less than a second apart never let the
                        # wait above run out, so the clock is read here
                        # as well.
                        return out_of_time()
                    else:
                        # Said, so the hold is never met with silence,
                        # but the clock is left where it is.
                        log("[perm]   another hold with no words in it; "
                            "the clock is not restarted")
                        _say_ours(mouth,
                                  "I still can't make out an answer. Try "
                                  "again, or type it in this window.")
                    continue
                if confirming and got != _INTERRUPT_ANSWER:
                    # This answers the auto-approve question and nothing
                    # else. The action that was waiting is asked about
                    # again either way: it needs a yes of its own.
                    confirming = False
                    if _norm_speech(got) in _CONFIRM_WORDS:
                        _auto_approve_on(mouth)
                        _say_ours(mouth,
                                  "This one was already waiting, so it "
                                  "still needs your answer. I want to "
                                  f"{what}. Should I?", theirs=what)
                    else:
                        log("[perm]   auto-approve not confirmed")
                        _say_ours(mouth,
                                  "Staying as we are. I still need an "
                                  f"answer on this one: I want to {what}. "
                                  "Should I? Or say details.", theirs=what)
                    deadline = loop.time() + PERM_TIMEOUT_S
                    continue
                if (got != _INTERRUPT_ANSWER
                        and console_match(got) == "noask"):
                    # "Stop asking for permission" said during an ask is
                    # not a no to the action and not a yes to it: the ask
                    # stays open while the switch gets its usual confirm.
                    log("[perm]   auto-approve phrase heard during the "
                        "ask; the ask stays open")
                    confirming = True
                    _say_ours(mouth, _AUTOAPPROVE_WARNING)
                    deadline = loop.time() + PERM_TIMEOUT_S
                    continue
                if (got != _INTERRUPT_ANSWER
                        and _norm_speech(got) in _DETAILS):
                    # read the full literal form, then ask again with a
                    # fresh clock: asking for details is engagement,
                    # not silence
                    log("[perm]   details requested")
                    _say_ours(mouth,
                              f"The details: I want to {detail}. "
                              "Should I?", theirs=detail)
                    deadline = loop.time() + PERM_TIMEOUT_S
                    continue
                answer = got
        finally:
            _PERM["fut"] = None
            _PERM["spoken"] = None
            _PERM["played"] = None
        if answer == _INTERRUPT_ANSWER:
            log("[perm]   turn interrupted, denied silently")
            return PermissionResultDeny(
                behavior="deny",
                message="Interrupted by the user; the turn is being "
                        "cancelled.",
                interrupt=False)
        approved = _norm_speech(answer) in _YES
        # the model keeps working either way: restore the working state
        signals.set_state("thinking")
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
# the bus when the audio carrying it starts, or, when no words are left to
# carry it, once the words before it have played. Bounded so a runaway model
# cannot swallow a paragraph into one "tag": a direction is at most
# DIRECTION_MAX characters, which holds a title and a sentence or two. A
# longer one is not a direction and is spoken like any other text.
_DIRECTION_TAG = re.compile(r"<<([^<>]{1,%d})>>" % DIRECTION_MAX)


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


def _browser_typed_reader(q: "queue.Queue[str]"):
    """The face's chat box and model buttons (ai-visualizer's /type) feed
    the same queue as terminal typing (daemon thread)."""
    while True:
        text = signals.get_typed_input()
        if text:
            q.put(text)
        time.sleep(0.25)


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


# What the person hears when the session behind the voice had to be
# rebuilt, keyed by how brain.reset_turn says it ended.
_REBUILT_LINES = {
    "rejoined": "I had to restart my session. I picked our conversation "
                "back up, but anything I was in the middle of did not "
                "finish.",
    "fresh": "I had to restart my session, and this is a new "
             "conversation, so I don't have what we said before. "
             "Anything I was in the middle of did not finish.",
    "down": "I lost my connection to Claude Code and could not get it "
            "back. Check this window for the error, then try me again.",
}


def _failure_line(e):
    """The one sentence spoken when a turn ends in an error instead of
    an answer. A cause is named only when Claude Code named it: its own
    status code, or its own instruction to sign in. Anything else gets
    the plain version, because a wrong cause said with confidence sends
    the person off to fix the wrong thing."""
    if isinstance(e, ConnectionLost):
        return ("I lost my connection to Claude Code. Say that again and "
                "I'll reconnect.")
    if isinstance(e, OwnTurnStalled):
        return ("I'm still tied up with something of my own. Give me a "
                "moment, then ask me again.")
    if isinstance(e, TurnFailed):
        if e.status == 401 or "/login" in str(e):
            return ("I'm signed out of Claude Code. Open a terminal, run "
                    "claude, sign in, and then ask me again.")
        if e.status == 429:
            return ("I've hit a usage limit with Claude. Give it some "
                    "time, then ask me again.")
        if e.status and e.status >= 500:
            return ("Claude is having trouble on its end right now. Ask "
                    "me again in a minute.")
        return "That one failed. The reason is in the log."
    return "I hit an error on that one. The details are in the log."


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
    _ROUTER_STATE["pending_forward"] = (
        text if router.is_forward_offer(reply) else None)
    mouth.say(reply, voice=CFG.get("local_llm", {}).get("voice") or None)
    signals.static_stop()
    if not reply or signals.is_silent_mode():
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
    signals.static_stop()
    confirmation = (f"Done — saved the edited version to your {local_name} "
                    "folder.")
    mouth.say(confirmation, voice=CFG.get("local_llm", {}).get("voice") or None)
    if signals.is_silent_mode():
        signals.set_state("idle")
    return True


async def speak_reply(brain: WarmBrain, mouth: Mouth, text: str):
    """First sentence ships alone (fast start); the rest go in
    2-sentence breaths — fuller chunks get livelier prosody (single
    short sentences come out flat)."""
    t0 = time.time()
    first = True
    batch: list[str] = []
    pending: list[str] = []          # directions waiting for their chunk
    late: list[str] = []             # written after the sentence in batch

    def emit(raw: str):
        nonlocal first, batch, pending, late
        # STAGE DIRECTIONS: your agent may write <<anything>> inline. It is
        # lifted out here, never spoken, and handed to the mouth with the
        # next chunk of speech, which publishes it on the signal bus
        # (signals.direction) when that chunk's audio starts. backtalk has no
        # opinion on what a direction means; something watching the bus does.
        #
        # The whole tag comes out, body included: with only the angle
        # brackets stripped the body stays in the sentence and the TTS
        # reads it aloud.
        found = [d.strip() for d in _DIRECTION_TAG.findall(raw) if d.strip()]
        raw = _DIRECTION_TAG.sub(" ", raw)
        # TTS hygiene: backticks and markdown fences are never speakable.
        s = " ".join(raw.replace("`", "").split()).strip()
        if not s:
            # Directions with no words of their own. With a sentence held
            # back in batch they are written after it, so they do not ride
            # on it: they wait for the words that follow, or for the end.
            if batch:
                late += found
            else:
                pending += found
            return
        pending += late + found
        late = []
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
        settled = False
        while True:
            try:
                async for sentence in brain.ask_stream(text):
                    if sentence is not None:
                        emit(sentence)
                    elif batch:
                        # The agent may be off to run a tool: do not sit
                        # on a lone sentence until it gets back.
                        mouth.say_chunk(" ".join(batch), pending)
                        pending, batch = [], []
                break
            except OwnTurnStalled:
                # The question has not gone out: the agent is on a turn
                # of its own that has shown no sign of work for a while.
                # The brain does not say so while a tool call of that
                # turn is running or a permission request is being
                # decided, so nothing the person approved is stopped
                # from here.
                if _PERM_LOCK.locked():
                    # A second guard on the same thing. A spoken
                    # permission question is open, so that turn is
                    # waiting on the person: it is left exactly as it
                    # is, and the question behind it goes on waiting.
                    continue
                if settled:
                    raise
                settled = True
                # What a second press of the key does, done for the
                # person: the turn is told to stop, the pipe is settled,
                # and the question is asked.
                log("[turn] stopping the agent's own turn so the question "
                    "can be asked. Whatever it had running in the "
                    "background stops with it, and is named below")
                _deny_pending()      # an ask never outlives its turn
                rebuilt = await brain.reset_turn(own_turn=True)
                if rebuilt:
                    mouth.say(_REBUILT_LINES[rebuilt])
                    if rebuilt == "down":
                        return
        if batch:
            mouth.say_chunk(" ".join(batch), pending)
            pending = []
        pending += late
        if pending:
            # Directions written after the reply's last spoken words, or in
            # a reply with no words at all, have no audio to ride on. They
            # go to the mouth as a piece with no words, which publishes
            # them when its turn comes: after the words queued before it
            # have played, and never if an interrupt comes first. The mouth
            # resets the bus when it gets there, as it does after speech.
            log(f"[{NAME}]   <directions: {pending}>")
            mouth.say_chunk("", pending)
            pending = []
            first = False
        if first:
            # Zero sentences yielded (an empty turn): nothing will ever
            # dequeue, so nothing resets the bus — park it here.
            log("[turn] the reply came back empty; nothing to say")
            signals.static_stop()
            signals.set_state("idle")
    except asyncio.CancelledError:
        try:
            await brain.interrupt()
        except Exception:
            pass
        raise
    except Exception as e:
        # A turn that failed or crashed still ends in a spoken sentence
        # and a log line. Left alone it is dead air: this task dies with
        # nobody watching, and the face stays on "thinking". The brain
        # has already logged its own two failures; anything else is a
        # crash and gets its traceback.
        if not isinstance(e, (TurnFailed, ConnectionLost, OwnTurnStalled)):
            log(f"[turn] the reply crashed: {type(e).__name__}: {e}\n"
                + traceback.format_exc().rstrip())
        _deny_pending()              # an ask never outlives its turn
        if batch or pending:
            mouth.say_chunk(" ".join(batch), pending)
        if late:
            mouth.say_chunk("", late)
        signals.static_stop()
        mouth.say(_failure_line(e))


async def route_turn(brain: WarmBrain, mouth: Mouth, text: str):
    """Decide who answers. Everything goes to the agent unless the local
    model is addressed by name, asked to proofread, or the person is
    saying yes to her offer to forward a question (router.py)."""
    local_on = CFG.get("local_llm", {}).get("enabled")
    if local_on:
        pending = _ROUTER_STATE["pending_forward"]
        _ROUTER_STATE["pending_forward"] = None
        last = _ROUTER_STATE["last_local_question"]
        if router.is_resend_last(text) and last:
            _ROUTER_STATE["last_local_question"] = None
            text = last
        else:
            proof, is_proof = router.strip_proofread(text)
            local, forced = router.strip_force_local(text)
            try:
                if is_proof:
                    if await speak_reply_proofread(mouth, proof):
                        return
                elif forced:
                    if await speak_reply_local(mouth, local):
                        return
                elif pending and router.is_affirmative(text):
                    text = pending
                else:
                    text, _ = router.strip_force_cloud(text)
            except asyncio.CancelledError:
                signals.static_stop()
                raise
    signals.set_source("cloud")
    await speak_reply(brain, mouth, text)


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


async def amain():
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

    mode = ("hands-free listening (the talk key still works)"
            if _MIC["mode"] == "open"
            else f"push-to-talk ({CFG['ptt_key']})")
    log(f"[backtalk] up — agent={NAME} dir={CFG['agent_dir']} "
        f"model={brain.model} mic={mode} "
        f"(say 'goodbye {NAME.lower()}' to hang up)")
    signals.set_model("fast")
    signals.set_source("cloud")
    signals.clear_visual_history()
    signals.get_typed_input()      # drop a line typed while we were off
    mouth.say(CFG["greeting"])

    loop = asyncio.get_event_loop()
    # Warm the engines while the greeting plays: the STT model load and
    # the brain's prompt-cache toll both hide behind the spoken line.
    def _warm_models():
        warm_ears()
        if CFG.get("local_llm", {}).get("enabled"):
            from backtalk import local_llm
            try:
                local_llm.warm()
            except Exception as e:
                log(f"[local_llm] warmup failed: {e!r}")

    loop.run_in_executor(None, _warm_models)
    # THE BRAIN CONNECT, guarded. This is the one startup step that
    # needs a signed-in Claude Code, internet, and available usage.
    # When it fails or hangs, the mouth still works, so SAY SO instead
    # of dying silently with the face stuck on idle (a real field
    # case: the greeting played, then nothing, and on Windows the
    # window closed before anyone could read the error).
    log("[backtalk] connecting the brain...")
    warm_error = None

    async def _connect():
        nonlocal warm_error
        warm_error = None
        await asyncio.wait_for(brain.start(), 120)

        async def _warmup():
            async for _ in brain.ask_stream(
                    "Warmup ping - reply with the single word: ready"):
                pass
        try:
            await asyncio.wait_for(_warmup(), 180)
        except TurnFailed as e:
            # Claude Code is there and it answered, with an error. That
            # is not a failed connect: the voice line stays up, says
            # what is wrong, and the next question tries again.
            warm_error = e
    try:
        try:
            await _connect()
        except ConnectionLost as e:
            # A saved conversation whose connection dies in its first
            # exchange would die the same way at every launch. One try
            # on a new conversation keeps the launch alive, and the log
            # keeps the id of the one that was left behind.
            if not brain.resumed:
                raise
            log(f"[backtalk] the saved conversation {resume_id} connected "
                f"and then dropped ({str(e)[:160]}). Starting a new one; "
                f"the old one is still on this machine under that id.")
            await brain.stop()
            await _connect()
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
    if warm_error is None:
        log("[backtalk] brain warm")
    else:
        log("[backtalk] brain connected, but its first exchange came back "
            "as an error. Staying up")
        mouth.say(_failure_line(warm_error))
    if resume_id and not brain.resumed:
        mouth.say("I could not pick up our last conversation, so this "
                  "is a new one.")
    # the hidden warmup ping is plumbing, not conversation
    brain.session.update(turns=0, out_tokens=0, in_tokens=0, cost=0.0)
    # a configured effort level applies at launch (saved by the spoken
    # "set effort to X", or written by the person's agent on request)
    boot_effort = str(CFG.get("effort") or "").strip().lower()
    if boot_effort in _EFFORTS:
        try:
            await brain.command(f"/effort {boot_effort}")
            log(f"[backtalk] effort set to {boot_effort} (from config)")
        except OwnTurnStalled:
            # Not worth the launch. The level is applied the next time
            # it is asked for by voice.
            log(f"[backtalk] effort {boot_effort} (from config) was not "
                f"set: the agent was busy with a turn of its own")
    elif boot_effort:
        log(f"[backtalk] ignoring unknown effort {boot_effort!r} in config")

    speak_task: asyncio.Task | None = None
    typed_q: "queue.Queue[str]" = queue.Queue()
    threading.Thread(target=_typed_reader, args=(typed_q,), daemon=True).start()
    if CFG.get("local_llm", {}).get("enabled"):
        threading.Thread(target=_rosa_queue_loop, daemon=True).start()
    threading.Thread(target=_thread_monitor_loop, daemon=True).start()
    threading.Thread(target=_browser_typed_reader, args=(typed_q,),
                     daemon=True).start()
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
            mouth.say(_failure_line(e) if isinstance(e, OwnTurnStalled)
                      else "That command hit an error. Check the log.")
            signals.set_state("idle")

    async def _run_console_inner(verb):
        _deny_pending()
        rebuilt = await brain.reset_turn()
        if rebuilt:
            mouth.say(_REBUILT_LINES[rebuilt])
            # With no connection, the verbs that are slash commands have
            # nowhere to go. The rest (the permission and microphone
            # switches above all) are ours to apply and still are.
            if rebuilt == "down" and (
                    verb in ("clear", "compact", "deep", "fast")
                    or verb.startswith("effort:")):
                return
        say_after = None
        if verb == "clear":
            resp = await brain.command("/clear")
            say_after = "Cleared. Fresh slate."
        elif verb == "compact":
            mouth.say("Compacting. One moment.")
            resp = await brain.command("/compact")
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
            mouth.say(_AUTOAPPROVE_WARNING)
        elif verb == "noask:confirmed":
            resp = ""
            _auto_approve_on(mouth)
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
                     by: str = "mic") -> bool:
        """Process one utterance; returns False on quit. `by` is how it
        arrived: "key" (a hold of the talk key), "mic" (the open
        microphone) or "typed". spoke_from is when a spoken one STARTED,
        on the time.monotonic() clock: the key going down, or the first
        sound the open microphone kept of it. With it an answer can be
        told apart from speech that began before the person had been
        asked."""
        nonlocal speak_task
        log(f"[you]    {text}")
        signals.transcript("you", text)
        # A pending spoken permission ask owns the next utterance. Quit
        # wins, but only as an EXACT phrase here ("No! Don't hang up,
        # skip it" must stay a deny reason, not kill the session).
        #
        # A hold of the key has two tests to pass. It must have begun
        # after the ask was posed: a hold that began earlier is the user
        # interrupting the turn, not answering a question they never
        # heard, so the ask resolves as a silent deny and the utterance
        # falls through as a normal interrupt. And the voice must have
        # started to name the action before the key went down: a press
        # made sooner cut the question off before the person knew what
        # it was about, so what was said in that hold answers something
        # else. It is dropped, and the question is asked again.
        #
        # An utterance from the open microphone is held to the second
        # test, by the time its first sound was kept. One that began
        # sooner, or comes with no time at all, is dropped the same way,
        # and the voice is silenced first, as a press would have
        # silenced it, so that the question is not said twice over. It
        # is not held to the first test: it interrupted nothing when it
        # began, so it is not a refusal either.
        #
        # A typed line is held to neither. The question is written in
        # this window the moment it is posed, which is where a person
        # typing is looking.
        if _PERM["fut"] is not None and not _PERM["fut"].done():
            started_after = (by != "key" or (
                spoke_from is not None
                and spoke_from > _PERM["asked_at"]))
            if _is_quit(text):
                _deny_pending()
                # falls through to the quit body below
            elif brain.connection_lost:
                # The connection that asked is gone, so no answer can
                # reach it. The question is refused and this utterance
                # goes on below as a new thing said.
                _deny_pending()
            elif started_after:
                if by != "typed" and not _spoken_before(spoke_from):
                    if spoke_from is None:
                        log("[perm]   that came with no start time, so "
                            "it is not taken as the answer")
                    else:
                        log("[perm]   said before the voice had started "
                            "to name the action, so it is not taken as "
                            "the answer")
                    if by != "key":
                        mouth.shut_up()
                    _PERM["fut"].set_result(_UNSPOKEN)
                    return True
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
            if not expired and _norm_speech(text) in _CONFIRM_WORDS:
                verb = pend + ":confirmed"
            elif not expired and not _is_quit(text):
                mouth.say("Staying as we are.")
                return True
        if _is_quit(text):
            if speak_task and not speak_task.done():
                speak_task.cancel()
            mouth.shut_up()
            mouth.say(CFG["signoff"])
            mouth.wait_done(timeout=15)
            return False
        if speak_task and not speak_task.done():
            log("[turn] interrupted mid-reply by new input")
            _deny_pending()          # an ask never outlives its turn
            speak_task.cancel()
            mouth.shut_up()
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
            except Exception as e:
                log(f"[turn] the last reply ended in an error: {e!r}")
            speak_task = None
        verb = verb or console_match(text)
        if verb:
            await run_console(verb)
            return True
        signals.set_state("thinking")
        signals.static_start()
        # Clean the pipe: drain the interrupted turn's leftovers so the
        # new question can't pair with a stale ResultMessage. A gate
        # that fired in the meantime resolves first, or the drain would
        # wait on a ResultMessage the CLI is withholding for an answer.
        _deny_pending()
        rebuilt = await brain.reset_turn()
        if rebuilt:
            # Never silent: a rebuild costs the turn that was in flight,
            # and the person hears that before anything else.
            mouth.say(_REBUILT_LINES[rebuilt])
            if rebuilt == "down":
                return True
        speak_task = asyncio.create_task(route_turn(brain, mouth, text))
        return True

    ptt = None
    try:
        # The talk key is armed only once the built-in voice has loaded.
        # A press flushes whatever the mouth is holding, and one that
        # lands while the voice is still loading would flush the
        # greeting before a word of it was heard. If the load was still
        # running when the brain came up, nothing has been heard yet, so
        # the greeting plays out first; a voice that was already loaded
        # is not waited on, and a press cuts its greeting short. A cloud
        # voice speaks without that load.
        if not CFG["elevenlabs"].get("enabled"):
            voice_ready = asyncio.Event()

            def _wait_for_voice():
                t_load = time.monotonic()
                try:
                    warm_mouth()
                    if time.monotonic() - t_load > 0.25:
                        mouth.wait_done(timeout=30)
                except Exception:
                    pass         # the mouth logs its own load failure
                try:
                    loop.call_soon_threadsafe(voice_ready.set)
                except RuntimeError:
                    pass         # the session ended while it waited
            # A daemon thread and a limit: a load that stalls (a first
            # download on a bad connection) must not keep typed input and
            # the key dead for ever, nor hold the process open at exit.
            threading.Thread(target=_wait_for_voice, daemon=True).start()
            try:
                await asyncio.wait_for(voice_ready.wait(), 90)
            except asyncio.TimeoutError:
                log("[backtalk] the voice is still loading. The talk key "
                    "and typing work; speech starts when it is ready")
        # ONE loop, two mic modes, switchable live (_MIC). The talk key
        # is constructed and honored in BOTH modes: in hands-free
        # listening it is the interrupt and the guaranteed way to be
        # heard over room noise. The open mic joins the wait-set only
        # in "open" mode; a mode switch bumps _MIC["gen"], the abort
        # callable closes the in-flight open mic promptly, and any
        # capture born under an old gen is discarded unprocessed.
        ptt = PTTListener(CFG["ptt_key"])
        press_fut: asyncio.Future | None = None
        mic_fut: asyncio.Future | None = None
        mic_gen_seen = _MIC["gen"]
        # The open mic yields while the BUTTON records (or the double
        # capture would turn one held utterance into two turns), and,
        # without barge-in, while the mouth speaks.
        mic_gate = (lambda: _MIC["btn"]
                    or signals.is_silent_mode()
                    or (not barge_in and mouth.speaking))
        mic_fails = 0
        # Graceful hangup from outside: the Stream Deck's Talk button
        # (fullstack-agent/start.sh) sends SIGUSR1 before starting a new
        # session. Same goodbye as the quit phrase. No such signal on
        # Windows.
        hangup = asyncio.Event()
        try:
            loop.add_signal_handler(signal.SIGUSR1, hangup.set)
        except (NotImplementedError, AttributeError):
            pass
        hangup_fut = asyncio.ensure_future(hangup.wait())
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

                    def _listen(g=g):
                        # The listener notes when the utterance it hands
                        # back began, for the permission question's test.
                        heard = {}
                        text = ears.listen_once(
                            gate=mic_gate,
                            abort=lambda: _MIC["gen"] != g, outcome=heard)
                        return g, text, heard.get("began")
                    mic_fut = loop.run_in_executor(None, _listen)
                waiters.add(mic_fut)
            done, _ = await asyncio.wait(
                waiters, return_when=asyncio.FIRST_COMPLETED)
            if hangup_fut in done:
                log("[backtalk] SIGUSR1: hanging up gracefully")
                if speak_task and not speak_task.done():
                    speak_task.cancel()
                _deny_pending()
                mouth.shut_up()
                mouth.say(CFG["signoff"])
                mouth.wait_done(timeout=15)
                return
            if typed_fut in done:
                text = typed_fut.result(); typed_fut = None
                if text and not await handle(text, by="typed"):
                    return
                continue
            if mic_fut is not None and mic_fut in done:
                try:
                    g, text, began = mic_fut.result()
                except Exception as e:
                    mic_fut = None
                    mic_fails += 1
                    if not explain_audio_failure(e):
                        log(f"[ears] open mic failed ({mic_fails}): {e!r}")
                    if mic_fails >= 3:
                        _MIC["mode"] = "ptt"
                        _MIC["gen"] += 1
                        mic_fails = 0
                        _say_ours(mouth,
                                  "The open microphone keeps failing, "
                                  "so I'm switching to push to talk. "
                                  "Hold the key to reach me, and "
                                  "check this window for the error.")
                    continue
                mic_fut = None
                if g != _MIC["gen"]:
                    continue             # captured before a switch
                if text and not await handle(text, spoke_from=began,
                                             by="mic"):
                    return
                continue
            if press_fut in done:
                down_t = press_fut.result(); press_fut = None
                if signals.is_silent_mode():
                    log("[ptt] press ignored: silent mode is on")
                    continue
                press_t = time.monotonic()
                # When the key went down, for the permission question's
                # two tests. The key listener's own reading is used when
                # it is the earlier one: this loop can be busy with the
                # last thing said when a press arrives, and a late
                # reading would count a press made before a question was
                # spoken as one made after.
                press_from = (press_t if down_t is None
                              else min(press_t, down_t))
                perm_wait = (_PERM["fut"] is not None
                             and not _PERM["fut"].done())
                if speak_task and not speak_task.done() and not perm_wait:
                    log("[turn] interrupted mid-reply — key pressed")
                    speak_task.cancel()          # the button = interrupt
                # During a permission ask the TURN stays alive; the
                # press only silences playback and records the answer.
                # Which asking it silences is noted, for a press that
                # no words come of (below).
                cut = _PERM["played"] if perm_wait else None
                mouth.shut_up()
                signals.static_stop()            # button kills the static too
                signals.set_state("listening")
                print("[ptt] recording (release to send)...", flush=True)
                _MIC["btn"] = True               # open mic yields to the button
                hold = {}        # record_held notes here why it sent nothing
                dropped = None
                try:
                    # The recorder starts before the music player is
                    # asked anything. Asking it runs a helper program
                    # that takes up to a tenth of a second on a Mac, with
                    # the key already down: the microphone opens during
                    # that time, not after it.
                    recording = loop.run_in_executor(
                        None, lambda: record_held(
                            ptt.is_held, pressed_at=press_t, outcome=hold,
                            released_at=lambda: ptt.released_at))
                    mouth.ducker.speech_start()  # duck NOW, while you talk
                    text = await recording
                    dropped = hold.get("dropped")
                except MicSilent:
                    # Two silent holds in a row. True of a microphone
                    # that is muted, blocked or gone, and of one that
                    # mutes itself while nobody speaks.
                    _say_ours(mouth,
                              "I'm getting nothing at all from the "
                              "microphone. Check it isn't muted, then try "
                              "again.")
                    text = None
                except Exception as e:
                    # A device-level failure gets plain words instead of a
                    # raw exception. The pre-flight at startup cannot catch
                    # a microphone unplugged mid-session, and that is the
                    # case where the old message was worst: jargon, on
                    # every press, with the key hook still working so it
                    # looked like it was listening.
                    if explain_audio_failure(e):
                        _say_ours(mouth,
                                  "I can't hear you. There's no working "
                                  "microphone I can use.")
                    else:
                        log(f"[ears] record/transcribe failed: {e!r}")
                        _say_ours(mouth,
                                  "My ears hit an error. Check this "
                                  "window for the details.")
                    text = None
                finally:
                    _MIC["btn"] = False
                mouth.ducker.speech_end(0.2)     # snap back fast on release
                if not text:
                    # A real hold that no words came out of, made after a
                    # spoken permission question was posed, was an
                    # attempt to answer it. The question is told, so the
                    # person hears that nothing was caught; it is never
                    # handed any words, so it cannot be settled by this.
                    # A tap stays silent, and so does a hold that began
                    # before the question existed or whose question can
                    # no longer be answered.
                    #
                    # Two presses are met with the question itself, said
                    # over again. The first, whatever came of it, a tap
                    # included; the second only when no words came of it.
                    # One began after the question was posed and before
                    # the voice had started to name the action. The
                    # other silenced the voice before the sentence that
                    # names the action had played out, whenever the key
                    # went down. Either way the person has not heard
                    # what is being asked, and left alone the question
                    # would wait out its clock in silence. A press that
                    # lands once that sentence has played out is not one
                    # of these, and a tap then is silent.
                    waiting = _PERM["fut"]
                    live = (waiting is not None and not waiting.done()
                            and not brain.connection_lost)
                    answerable = live and press_from > _PERM["asked_at"]
                    cut_short = (live and cut is not None
                                 and cut is _PERM["played"]
                                 and not cut.is_set())
                    if answerable and not _spoken_before(press_from):
                        log("[ptt] (that press came before the voice had "
                            "started to name the action; the permission "
                            "question is asked again)")
                        waiting.set_result(_UNSPOKEN)
                    elif cut_short:
                        log("[ptt] (that press cut the permission question "
                            "off before the action had been read out; it "
                            "is asked again)")
                        waiting.set_result(_UNSPOKEN)
                    elif answerable and dropped in ("silent", "unheard"):
                        log("[ptt] (no words in that hold; the permission "
                            "question is asked again)")
                        waiting.set_result(_UNHEARD)
                    else:
                        log("[ptt] (tap or empty, ignored)")
                    signals.set_state("idle")
                    continue
                if not await handle(text, spoke_from=press_from, by="key"):
                    return
    except KeyboardInterrupt:
        pass
    finally:
        _MIC["gen"] += 1     # abort any live open-mic capture promptly
        # Two waits are parked on worker threads, one for the talk key
        # and one for a typed line, and Python does not exit while a
        # worker thread is blocked. Wake both, or the process outlives
        # "hung up" until someone kills it.
        if ptt is not None:
            ptt.stop()
        typed_q.put("")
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
    except Exception:
        # The crash goes in the log file as well as this window. A
        # window can close and take the only copy with it, and the log
        # would then end at "hung up" as if nothing had gone wrong.
        log("[backtalk] CRASHED. This is why:\n"
            + traceback.format_exc().rstrip())
        sys.exit(1)


if __name__ == "__main__":
    main()
