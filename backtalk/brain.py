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
"""The warm brain — a persistent Claude session via the Agent SDK,
streaming.

One ClaudeSDKClient lives for the whole voice session: no per-turn
process spawn, no per-turn context reload. Partial-message streaming
means sentences are yielded the moment they're complete, so the mouth
starts speaking while the rest of the thought is still forming.

The session's cwd is YOUR agent's folder (agent_dir in backtalk.json) —
whatever CLAUDE.md lives there defines who is speaking. backtalk adds
only the spoken-delivery discipline (config.DISCIPLINE): the medium,
never the character.
"""
import asyncio
import os
import re
import warnings
from datetime import datetime

from claude_agent_sdk import (ClaudeAgentOptions, ClaudeSDKClient,
                              ResultMessage)

try:
    from claude_agent_sdk import CanUseToolShadowedWarning
except ImportError:                       # older SDKs: nothing to silence
    CanUseToolShadowedWarning = None

from backtalk import signals
from backtalk.config import CFG, DISCIPLINE
from backtalk.vlog import log

_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
# A full stop that closes one of these belongs to the word, not to the
# sentence: a title, a.m. / p.m., e.g. / i.e., or a single initial. Cut
# there and "Dr." goes to the voice as a sentence of its own. The list is
# short on purpose: each entry also ends a real sentence now and then, and
# that sentence is then spoken together with the one after it.
_NOT_AN_END = re.compile(
    r"(?:\b(?:[Mm]r|[Mm]rs|[Mm]s|[Dd]r|[Pp]rof|a\.m|p\.m|e\.g|i\.e)"
    r"|(?:^|[\s.(])[A-HJ-Z])\.$")


# A stage direction (<<...>>, lifted out in main.py) is one piece of the
# reply however many sentences are written inside it. Between the brackets
# it is this many characters at most, none of them "<" or ">".
DIRECTION_MAX = 240
_ANGLE = re.compile(r"[<>]")


def _in_open_direction(buf: str, pos: int) -> bool:
    """True when the sentence end at pos is not to be cut: it sits inside
    a stage direction, or inside text that can still become one.

    Only an opening written the way a direction is written counts: "<<"
    with a character straight after it that is not a space. A "<<" with a
    space after it ("cout << total") holds nothing back, and neither does
    a single "<".

    The hold lasts while the text after the opening still allows a
    direction, and ends at the first thing that rules one out: another
    "<", a ">" that does not begin ">>", or more than DIRECTION_MAX
    characters with no ">>". Every sentence end held for that opening is
    then cut. So an opening that never closes delays the voice by
    DIRECTION_MAX characters at most, and a later "<<" ends the hold on
    the text before it; it cannot renew it."""
    # A direction has no "<" inside it, so only the last "<" before pos
    # can be the end of an opening that reaches pos.
    last = buf.rfind("<", max(0, pos - DIRECTION_MAX), pos)
    if last < 1 or buf[last - 1] != "<":
        return False
    body = last + 1
    if buf[body:body + 1].isspace() or buf.find(">", body, pos) != -1:
        return False
    after = _ANGLE.search(buf, pos)
    end = after.start() if after else len(buf)
    if end - body > DIRECTION_MAX:
        return False
    if after is None:
        return True                  # still open, and it can still close
    # Closed by ">>", or by a ">" whose next character has not arrived.
    return buf.startswith(">>", end) or buf[end:] == ">"


def _sentence_end(buf: str):
    """Where the first complete sentence in buf ends, or None."""
    for m in _SENTENCE_END.finditer(buf):
        if _NOT_AN_END.search(buf, 0, m.start()):
            continue
        if _in_open_direction(buf, m.start()):
            continue
        return m.end()
    return None


SESSION_FILE = os.path.join(CFG["signals_dir"], ".backtalk_session")

# The SDK refuses any single message from Claude Code larger than its
# buffer, and a refused message ends the connection. Its own default is
# 1 MB, which one screenshot or one long file read exceeds. "max_buffer_size"
# (bytes) in backtalk.json overrides this.
MAX_BUFFER_SIZE = 32 * 1024 * 1024


def _max_buffer_size() -> int:
    try:
        n = int(CFG.get("max_buffer_size") or 0)
    except (TypeError, ValueError):
        n = 0
    return n if n >= 1024 * 1024 else MAX_BUFFER_SIZE


class ConnectionLost(Exception):
    """The connection to Claude Code ended. The message says why."""


class TurnFailed(Exception):
    """A turn came back as an error instead of an answer: signed out, out
    of usage, an API failure. The message is Claude Code's own reason and
    status is the HTTP status of the failed call when there was one."""

    def __init__(self, why: str, status: int | None = None):
        super().__init__(why)
        self.status = status


class OwnTurnStalled(Exception):
    """A question was waiting for a turn the agent was taking by itself,
    and that turn then showed no sign of work for OWN_TURN_SILENCE_S:
    nothing at all from Claude Code, no tool call of its own running and
    no permission request being decided. The question was NOT sent.
    reset_turn(own_turn=True) settles the pipe, as a second press of the
    key would, and then it can be asked.

    command() raises it in one more case, with the command not sent
    either: its own time ran out behind such a turn before the turn had
    been silent for that long. That turn is left running."""


# Put on a turn's queue in place of a message when the connection ends
# under it.
_GONE = object()

# HOW A TURN NOBODY ASKED FOR SHOWS ON THE PIPE. When background work
# ends, Claude Code sends a task notification, opens the agent's turn
# about it a few thousandths of a second later with the same "init"
# notice every turn opens with, and the agent's first word follows about
# a second after that. The end of that turn carries a label.
#
# HERALD_S is how long a turn that is due has to show that first sign of
# itself. A notification that no turn has followed by then opened none
# (a job that belonged to a helper agent reports to the helper), and a
# question held back for it goes out. And when a turn labelled as the
# agent's own ends while a question is waiting, the question's own turn
# has this long to begin behind it. If nothing does, that turn was all
# the answer there is going to be.
HERALD_S = 2.0
# A question waits for a turn the agent is taking by itself for as long
# as that turn shows it is working. Three things show it: any message at
# all from Claude Code, a tool call of that turn that has not returned,
# and a permission request that is being decided. After this many
# seconds with none of the three, that turn will not end in any time a
# person sits through, or was never a turn, and the wait is given up
# (OwnTurnStalled).
#
# THE CLOCK NEVER RUNS UNDER A TOOL CALL, because a running command is
# silent for as long as it runs. Measured on Claude Code 2.1.358 through
# SDK 0.2.205: a 40-second command sent one notice 3 seconds in and
# then nothing this reader was handed for 37 seconds, until it ended.
# Claude Code does write a heartbeat for a running command every 30
# seconds, and the SDK does not pass it on. With no tool call running,
# the longest silence in sixteen test sessions on that Claude Code was
# 10 seconds, the model's own, between a tool's result and its next
# word, so there the limit is six times the longest wait measured. An
# older Claude Code is another matter: 2.1.176, the one SDK 0.2.100
# carries, keeps a turn open for as long as a helper agent it started
# is running, and in one test session such a turn sent nothing for 31
# seconds with no tool call of its own out. A turn of the agent's own
# in that state is given up on at this limit like any other silent one.
OWN_TURN_SILENCE_S = 60.0


def _took_by_itself(rm) -> bool:
    """True when Claude Code labels this end of turn as one the agent
    took by itself because background work reported in.

    The label is ResultMessage.origin, which an SDK older than 0.2.205
    drops. With no label nothing is claimed, and whose turn it was is
    decided by order alone."""
    origin = getattr(rm, "origin", None)
    kind = (origin.get("kind") if isinstance(origin, dict)
            else getattr(origin, "kind", None))
    return kind == "task-notification"


def _words(msg) -> str:
    """The words one message adds to the agent's own live speech."""
    if type(msg).__name__ != "StreamEvent" or \
            getattr(msg, "parent_tool_use_id", None) is not None:
        return ""
    ev = getattr(msg, "event", {}) or {}
    delta = ev.get("delta", {}) or {}
    if ev.get("type") == "content_block_delta" and \
            delta.get("type") == "text_delta":
        return delta.get("text", "")
    return ""


# Told to the agent, once, ahead of the first thing the person says after a
# rebuild. Without it a session that lost its last turn answers as if
# nothing happened and reports itself ready. The first one says outright
# that nothing said earlier is gone, because an agent told only that its
# session restarted can take the whole conversation for lost and say so,
# with all of it in front of it.
_REJOINED_NOTE = (
    "(Voice line notice, not the person speaking: the voice line had to "
    "reconnect to you just now. This is the same conversation, and "
    "everything said in it before this notice is still here, exactly as "
    "it was. Nothing said earlier was lost. The only thing that did not "
    "survive is whatever action was in progress at the moment of the "
    "reconnect: that action did not finish, so check before you call it "
    "done.) ")
_FRESH_NOTE = (
    "(Voice line notice, not the person speaking: the earlier session was "
    "lost and this is a new one with no memory of it. Work that was in "
    "progress did not finish. Say so plainly if asked, and do not claim "
    "to be caught up.) ")


class WarmBrain:
    def __init__(self, model: str | None = None, can_use_tool=None,
                 resume_id: str | None = None):
        # Full model id ON PURPOSE — never a bare alias. The SDK
        # resolves aliases through its own bundled CLI and can silently
        # land on an older model.
        self.model = model or CFG["model"]
        # The spoken permission gate (main.py builds it). Wired at
        # connect in EVERY mode, so a live mode flip needs no reconnect;
        # bypass simply never consults it.
        self._can_use_tool = can_use_tool
        # Session usage, spoken on request ("usage report").
        self.session = {"turns": 0, "out_tokens": 0, "in_tokens": 0,
                        "cost": 0.0}
        self._client: ClaudeSDKClient | None = None
        # The session to reattach to at the next start: the saved one at
        # launch (config key resume_last_session), or the live one when a
        # rebuild follows a dead connection. Consumed on use. A rebuild
        # after a turn that would not end starts FRESH: that turn went
        # sideways mid-stream, the wrong moment to gamble on
        # reattaching. (Community proposal, issue #1.)
        self._resume_id = resume_id
        # True while a query of ours is in flight: sent, and its
        # ResultMessage not yet read.
        self._dirty = False
        # THE ONE READER (see _pump) and what it keeps.
        self._pump_task: asyncio.Task | None = None
        # Where the turn someone is waiting on gets delivered, or None.
        self._sink: asyncio.Queue | None = None
        # Set while no turn is in flight on the pipe, ours or the
        # agent's own.
        self._quiet = asyncio.Event()
        self._quiet.set()
        # Why the connection ended, once it has. None while it is alive.
        self._lost: str | None = None
        self._stale = 0          # messages read off a turn nobody awaits
        # True when _dirty stands for a wait on the agent's own turn that
        # was interrupted, with no query of ours behind it.
        self._only_waited = False
        # The words of a turn the agent is taking unasked, or None.
        self._unasked: list[str] | None = None
        # When Claude Code last sent anything at all (the loop's clock).
        self._heard = 0.0
        # WHAT THE TURN IN FLIGHT IS WAITING ON. The ids of its own tool
        # calls that have not returned, and the name of the last one it
        # made. The tasks Claude Code says that turn is running in its
        # foreground: their ending is the tool call's result, inside the
        # turn, and no turn of the agent's own follows it. And the
        # permission requests being decided right now, with when the
        # last one was settled.
        self._tools: set = set()
        self._last_tool: str | None = None
        self._fg_tasks: set = set()
        self._asking = 0
        self._answered = 0.0
        # Turns of the agent's own that a task notification has announced
        # and that have not ended yet, and the moment the next of them
        # could first have begun (see HERALD_S).
        self._heralds = 0
        self._herald_at = 0.0
        # True once the turn on _sink has shown a first sign of itself.
        self._begun = False
        # Messages kept back from _sink until the end of their turn says
        # whose turn it was, or None when nothing is kept back.
        self._held: list | None = None
        # A turn that ended with the label of one the agent took by
        # itself while a question was waiting: (its end, what was kept
        # back of it), with the timer that gives a turn behind it
        # HERALD_S to begin. None when no such end is waiting.
        self._own_end: tuple | None = None
        self._own_end_timer: asyncio.TimerHandle | None = None
        # The conversation this connection is in, for rejoining it.
        self._session_id: str | None = None
        # A rejoined conversation that has not completed a turn yet. If
        # the connection dies again first, the next rebuild starts fresh
        # instead of rejoining the same dead end for ever.
        self._unproven = False
        # True when the live connection reattached to a saved conversation.
        self.resumed = False
        # The SDK-side permission mode of the connection. Chosen once at
        # the first start, moved only by set_permission_mode.
        self._sdk_mode: str | None = None
        # What the agent is told ahead of the next utterance (see the
        # notes above), or None.
        self._restart_note: str | None = None

    async def start(self):
        mode = CFG["permission_mode"]
        if mode == "default":
            mode = "ask"     # legacy alias, see config.py
        if self._sdk_mode is None or mode == "ask":
            # backtalk's "ask" = the SDK's "default" mode with gated calls
            # routed to the spoken can_use_tool gate. The first connection
            # starts in the saved setting. A SAVED "ASK" ALSO WINS ON
            # EVERY LATER CONNECTION: "start asking again" saves it before
            # anything else, so the next connection asks whether or not
            # the live one could be switched, and whatever mode it booted
            # in.
            self._sdk_mode = "default" if mode == "ask" else mode
        # Otherwise a REBUILT connection keeps the mode the lost one had.
        # Reading any other saved setting again would start a session
        # that was switched to auto-approve BY VOICE in the SDK's own
        # bypass, where the gate is never consulted and "start asking
        # again" cannot reach.
        sdk_mode = self._sdk_mode
        if sdk_mode == "bypassPermissions" and self._can_use_tool \
                and CanUseToolShadowedWarning:
            # Deliberate auto-approve: the SDK warns that the callback is
            # shadowed. That IS the chosen behavior, so boot quietly.
            warnings.filterwarnings("ignore",
                                    category=CanUseToolShadowedWarning)
        resume, self._resume_id = self._resume_id, None   # consume once

        def _opts(rid):
            return ClaudeAgentOptions(
                cwd=CFG["agent_dir"],
                model=self.model,
                system_prompt={"type": "preset", "preset": "claude_code",
                               "append": DISCIPLINE},
                include_partial_messages=True,
                permission_mode=sdk_mode,
                can_use_tool=(self._gated if self._can_use_tool
                              else None),
                add_dirs=CFG["extra_dirs"],
                skills=CFG["visible_skills"],
                max_buffer_size=_max_buffer_size(),
                resume=rid,
            )
        self.resumed = False
        if resume:
            try:
                self._client = ClaudeSDKClient(options=_opts(resume))
                await self._client.connect()
                log(f"[brain] resumed session {resume[:8]}")
                self.resumed = True
                self._listen()
                return
            except Exception as e:
                # a stale or invalid saved session must never brick the
                # launch. Fall back to a fresh conversation and say so.
                log(f"[brain] resume failed ({str(e)[:80]}), "
                    f"starting fresh")
                try:
                    await self._client.disconnect()
                except Exception:
                    pass
        self._client = ClaudeSDKClient(options=_opts(None))
        await self._client.connect()
        self._listen()

    async def _gated(self, tool, tool_input, ctx):
        """The permission callback as the SDK is given it: the caller's
        own, unchanged in what it is asked and in what it answers. All
        that is added is a count of the requests being decided, because
        a turn waiting on one is waiting on the person, and is not a
        turn that has gone silent (see _own_turn_over)."""
        self._asking += 1
        try:
            return await self._can_use_tool(tool, tool_input, ctx)
        finally:
            self._asking -= 1
            self._answered = asyncio.get_running_loop().time()

    def _listen(self):
        """Start the one reader on a connection that has just opened."""
        self._sink = None
        self._dirty = False
        self._only_waited = False
        self._lost = None
        self._unasked = None
        self._stale = 0
        self._heard = asyncio.get_running_loop().time()
        self._tools.clear()
        self._last_tool = None
        self._fg_tasks.clear()
        self._heralds = 0
        self._begun = False
        self._held = None
        self._drop_own_end()
        self._quiet.set()
        self._pump_task = asyncio.create_task(self._pump(self._client))

    async def _pump(self, client):
        """THE ONE READER. Takes every message off the SDK's stream for
        the life of the connection and hands each to _route.

        The stream is shared and nothing in it ties a reply to the query
        it answers: a reader simply stops at the next ResultMessage. So
        the stream is never left unread. A turn the agent takes by
        itself (a background task reporting back, a scheduled check-in)
        is taken off the pipe as it arrives, and the next question
        cannot be paired with its reply. Read only while a question is
        being answered, and that turn sits there until the next question
        collects it, and every answer after is one question late.

        Claude Code does mark one kind of turn: the one the agent takes
        when background work reports in is announced before it starts
        and labelled at its end. _route uses both marks where they are
        present and goes by order alone where they are not.

        It is also the one place that learns the connection has ended,
        at the moment it ends and with the reason."""
        why = "Claude Code closed the connection"
        while True:
            try:
                async for msg in client.receive_messages():
                    self._route(msg)
                break
            except Exception as e:
                if type(e).__name__ != "MessageParseError":
                    why = f"{type(e).__name__}: {e}"
                    break
                # One message the SDK could not parse costs that message
                # and no more: the stream behind it is still good.
                log(f"[brain] skipped a message that could not be read "
                    f"({str(e)[:120]})")
                data = getattr(e, "data", None)
                if isinstance(data, dict) and data.get("type") == "result":
                    # That message was the end of a turn. The turn is
                    # over all the same, so a failed end marker stands
                    # in for it: without one, whoever is reading that
                    # turn waits for ever.
                    try:
                        self._route(ResultMessage(
                            subtype="unreadable", duration_ms=0,
                            duration_api_ms=0, is_error=True, num_turns=0,
                            session_id=str(data.get("session_id") or ""),
                            result="the end of the turn could not be "
                                   "read"))
                    except Exception as e2:
                        why = (f"the end of a turn could not be read "
                               f"({type(e2).__name__}: {e2})")
                        break
        self._lose(client, why)

    def _route(self, msg):
        """One message off the pipe goes to whoever it belongs to."""
        t = type(msg).__name__
        done = t == "ResultMessage"
        now = asyncio.get_running_loop().time()
        self._heard = now
        notice = None if done else getattr(msg, "subtype", None)
        if notice == "task_notification":
            self._task_notice(msg, now)
        elif notice == "task_started":
            self._task_started(msg)
        elif t in ("AssistantMessage", "UserMessage"):
            self._tool_calls(msg, t)
        # The agent's own live speech, as against a helper agent's
        # chatter, which carries the id of the tool call that started it.
        speech = t == "StreamEvent" and \
            getattr(msg, "parent_tool_use_id", None) is None
        if self._own_end is not None and \
                (done or speech or notice == "init"):
            # Another turn has begun behind the one labelled as the
            # agent's own, so that one was a turn by itself.
            end, held = self._drop_own_end()
            self._unasked_turn(end, None if held is None
                               else [_words(m) for m in held])
        if self._sink is not None:
            if done and _took_by_itself(msg):
                # Labelled as the end of a turn the agent took by itself,
                # so it is not passed on as the end of the answer the
                # listener is waiting for. That answer's own turn should
                # begin at once behind it. If none has within HERALD_S
                # there is no other answer to wait for, and this turn is
                # passed on after all (_nothing_followed).
                self._own_end = (msg, self._held)
                self._held = None
                self._own_end_timer = asyncio.get_running_loop().call_later(
                    HERALD_S, self._nothing_followed, msg)
                return
            if not done and (self._held is not None
                             or (self._heralds and not self._begun
                                 and self._own_end is None)):
                # A turn of the agent's own was announced before the
                # question's turn showed any sign of starting, so that
                # turn comes first and this is part of it. It is kept
                # from the listener until the end of the turn says whose
                # it was. Nothing new is kept back while a labelled end
                # is waiting: the announced turn it stands for is over,
                # and a notice that arrives before the next turn opens
                # is not part of any turn.
                if self._held is None:
                    self._held = []
                self._held.append(msg)
                return
            if self._held:
                # An end of turn with no label on it. By order alone it
                # is the answer's, and what was kept back goes with it.
                for m in self._held:
                    self._sink.put_nowait(m)
            self._held = None
            if speech or notice == "init":
                self._begun = True
            self._sink.put_nowait(msg)
        elif self._dirty:
            # The rest of a turn nobody is waiting on any more.
            self._stale += 1
            if done:
                log(f"[brain] interrupted turn drained ({self._stale} "
                    f"stale messages)")
                if self._only_waited and self._heralds and \
                        _took_by_itself(msg):
                    # No question of ours was on the pipe, and Claude
                    # Code labels this end as the turn it announced. So
                    # that turn is not still due, and the question does
                    # not wait for it to begin a second time.
                    self._heralds -= 1
        elif done:
            self._unasked_turn(msg, self._unasked)
        elif speech or (notice == "init" and self._expected(now)):
            # The agent is taking a turn and nobody asked. Its own live
            # speech opens one, and so does the notice Claude Code opens
            # every turn with when a task notification has just announced
            # it, a second before the first word. Nothing else does: a
            # helper agent's chatter and the CLI's other notices are not
            # turns and no ResultMessage follows them.
            if self._unasked is None:
                self._unasked = []
                self._quiet.clear()
            said = _words(msg)
            if said:
                self._unasked.append(said)
        if done:
            self._turn_over(msg, now)

    def _turn_over(self, rm, now: float):
        """The turn in flight has ended: the pipe is free again."""
        sid = getattr(rm, "session_id", None)
        if sid:
            self._session_id = sid
        self._unproven = False
        self._sink = None
        self._dirty = False
        self._only_waited = False
        self._unasked = None
        self._held = None
        self._tools.clear()
        self._last_tool = None
        self._fg_tasks.clear()
        if self._heralds:
            # An announced turn could not begin while this one was in
            # flight, so its time to begin starts here.
            self._herald_at = now
        self._quiet.set()

    def _drop_own_end(self):
        """Forget the labelled end that is waiting, and hand it back."""
        pending, self._own_end = self._own_end, None
        timer, self._own_end_timer = self._own_end_timer, None
        if timer is not None:
            timer.cancel()
        return pending

    def _nothing_followed(self, end):
        """HERALD_S after a turn labelled as the agent's own ended with a
        question waiting, and no other turn has begun behind it.

        So the question is not getting a turn of its own. Either Claude
        Code took it up inside that turn or it is not going to answer it
        at all, and both ways that turn is all the answer there is. What
        was kept back of it goes to the listener now, with its end, so
        nothing is discarded and the question does not wait for ever.
        With no listener left (the question was interrupted meanwhile)
        the turn is logged as one nobody asked for, and the pipe is
        free."""
        if self._own_end is None or self._own_end[0] is not end:
            return
        _, held = self._drop_own_end()
        if self._sink is not None:
            log("[brain] no turn followed the one Claude Code labelled as "
                "the agent's own, so it is taken as the answer to the "
                "question that was waiting")
            for m in held or []:
                self._sink.put_nowait(m)
            self._sink.put_nowait(end)
            if self._heralds:
                self._heralds -= 1
        else:
            self._unasked_turn(end, None if held is None
                               else [_words(m) for m in held])
        self._turn_over(end, asyncio.get_running_loop().time())

    def _tool_calls(self, msg, t: str):
        """Keep the list of the turn's own tool calls that are still
        out: one is added when the agent calls a tool and taken off when
        that call's result comes back. A helper agent's calls carry the
        id of the call that started the helper, and are the helper's.
        Ids are kept as text, so that no shape of id can raise in here:
        an error in the reader ends the connection."""
        if getattr(msg, "parent_tool_use_id", None) is not None:
            return
        content = getattr(msg, "content", None)
        if not isinstance(content, list):
            return
        for b in content:
            kind = type(b).__name__
            if t == "AssistantMessage" and kind == "ToolUseBlock":
                self._tools.add(str(getattr(b, "id", None)))
                self._last_tool = str(getattr(b, "name", None) or "a tool")
            elif t == "UserMessage" and kind == "ToolResultBlock":
                self._tools.discard(str(getattr(b, "tool_use_id", None)))

    def _task_started(self, msg):
        """Claude Code says a piece of work has been running for a few
        seconds. Work it marks as not in the background is a command the
        turn in flight is waiting on."""
        data = getattr(msg, "data", None)
        if isinstance(data, dict) and data.get("is_backgrounded") is False \
                and not data.get("owned_by_subagent"):
            self._fg_tasks.add(str(data.get("task_id")))

    def _task_notice(self, msg, now: float):
        """Claude Code says a piece of work it was keeping track of has
        ended.

        Work that was STOPPED will not report back, and the log says so
        here because nothing else does: an interrupt stops what the
        agent had running in the background along with its reply.

        Any other ending of BACKGROUND work is followed by a turn the
        agent takes by itself to report it, so that turn is expected
        from here on. Two endings open no turn. Work that belonged to a
        helper agent reports to the helper. And a command the turn in
        flight was waiting on (started in the foreground, and ended with
        no output file to go and read) hands its result back inside that
        turn, as the result of the tool call. Both marks are needed for
        the second: with either one missing the notice counts as a turn
        that is due, which costs a question at most HERALD_S."""
        data = getattr(msg, "data", None)
        if not isinstance(data, dict):
            data = {}
        task = str(data.get("task_id"))
        own = task in self._fg_tasks and not data.get("output_file")
        self._fg_tasks.discard(task)
        status = getattr(msg, "status", None) or data.get("status")
        if status == "stopped":
            what = " ".join(str(data.get("summary") or "").split())
            log(("[brain] a command the agent's turn was waiting on was "
                 "stopped before it finished" if own else
                 "[brain] background work was stopped before it finished, "
                 "and it will not report back")
                + (f': "{what[:200]}"' if what else ""))
            return
        if own or data.get("owned_by_subagent"):
            return
        self._heralds += 1
        self._herald_at = now

    def _expected(self, now: float) -> bool:
        """True while a turn of the agent's own has been announced and
        still has time to begin. Once HERALD_S has gone by with no turn,
        none is coming."""
        if self._heralds and now - self._herald_at > HERALD_S:
            self._heralds = 0
        return self._heralds > 0

    def _unasked_turn(self, rm, words: list[str] | None):
        """A turn the agent took with no question behind it has ended.

        `words` is its speech as this reader kept it, held back from any
        listener as it arrived. None means the turn was recognised only
        by its end: its speech was not held back here, and it may have
        gone out with a reply. The log line says which of the two it
        was, and it says "not spoken" only of words that never left this
        reader. This is the one place such a turn's words arrive whole,
        so speaking them starts here."""
        text = " ".join(("".join(words or [])
                         or str(getattr(rm, "result", None) or "")).split())
        self._tally(rm, count_turn=False)
        self._remember_session(rm)
        if self._heralds:
            self._heralds -= 1
            self._herald_at = asyncio.get_running_loop().time()
        quoted = f'"{text[:300]}"' if text else "(no words)"
        if words is not None:
            log("[brain] the agent took a turn nobody asked for, and it "
                "was not spoken: " + quoted)
        else:
            log("[brain] the agent took a turn nobody asked for. It was "
                "recognised only when it ended, so its words may have "
                "been spoken with a reply: " + quoted)

    def _lose(self, client, why: str):
        """The connection ended. Anyone waiting on it is told now. With
        nobody waiting, the log line below is all that happens until the
        next thing said, which reset_turn answers with a rebuild."""
        if client is not self._client:
            return               # a connection already let go of
        self._lost = why
        log(f"[brain] lost the connection to Claude Code: {why}")
        if self._sink is not None:
            self._sink.put_nowait(_GONE)
            self._sink = None
        self._dirty = self._only_waited = False
        self._unasked = None
        self._tools.clear()
        self._last_tool = None
        self._fg_tasks.clear()
        self._heralds = 0
        self._held = None
        self._drop_own_end()
        self._quiet.set()

    async def _own_turn_over(self):
        """Return once no turn of the agent's own is in flight or about
        to begin, so that the next ResultMessage on the pipe belongs to
        the prompt sent next.

        An announced turn has HERALD_S to begin, however many more are
        announced meanwhile. A turn in flight is waited on for as long
        as it shows it is working: a tool call of its own is out, a
        permission request is being decided, or Claude Code is sending
        anything at all. After OWN_TURN_SILENCE_S with none of those,
        OwnTurnStalled is raised, with the prompt not sent, and what
        happens to that turn is the caller's to decide. A tool call has
        no limit put on it here: a command that never returns is waited
        on until the person presses the key again, which cancels this
        wait and stops that turn."""
        loop = asyncio.get_running_loop()
        since = loop.time()      # nothing before this counts as silence
        told = False
        due = None               # when the wait on an announced turn began
        while self._lost is None:
            now = loop.time()
            if not self._quiet.is_set():
                due = None
                if not told:
                    told = True
                    log("[brain] the agent is busy with a turn of its "
                        "own; asking when it ends")
                if self._tools or self._asking:
                    # That turn is waiting on a tool call or on the
                    # person, and neither sends anything while it lasts.
                    # Silence is counted from when both are done.
                    since = now
                elif now - max(self._heard, self._answered, since) \
                        >= OWN_TURN_SILENCE_S:
                    said = " ".join("".join(self._unasked or []).split())
                    log(f"[brain] the agent's own turn has gone silent: "
                        f"Claude Code has sent nothing for "
                        f"{OWN_TURN_SILENCE_S:g} seconds, no tool call of "
                        f"that turn is running and no permission question "
                        f"is open, and a request is waiting behind it. "
                        + (f'That turn had said: "{said[:300]}"' if said
                           else "That turn had said nothing")
                        + (f". Its last tool call, {self._last_tool}, had "
                           f"returned" if self._last_tool else ""))
                    raise OwnTurnStalled(
                        "the agent's own turn went silent with a request "
                        "waiting behind it")
            elif self._expected(now):
                if due is None:
                    due = now
                    log("[brain] background work has just reported in; "
                        "giving the agent's turn about it a moment to "
                        "begin before asking")
                elif now - due >= HERALD_S:
                    self._heralds = 0        # announced, and none came
                    return
            else:
                return
            # A plain short sleep, not a timed wait on the event. A press
            # of the key cancels this wait, and a timed wait can swallow
            # a cancellation that lands in the instant it would have
            # ended anyway.
            await asyncio.sleep(0.02)

    async def _send(self, prompt: str) -> asyncio.Queue:
        """Put one prompt on the pipe. Returns the queue its turn arrives
        on, ResultMessage last."""
        if self._client is None or self._lost is not None:
            raise ConnectionLost(self._lost or "not connected")
        if not self._quiet.is_set() or self._heralds:
            # The agent is mid-turn on its own, or about to be. That
            # turn ends first, so the next ResultMessage on the pipe is
            # this prompt's.
            try:
                await self._own_turn_over()
            except asyncio.CancelledError:
                # Interrupted while waiting on a turn in flight:
                # reset_turn settles the pipe before anything else goes
                # out.
                if not self._quiet.is_set():
                    self._dirty = self._only_waited = True
                raise
            if self._lost is not None:
                raise ConnectionLost(self._lost)
        q: asyncio.Queue = asyncio.Queue()
        self._sink, self._dirty, self._stale = q, True, 0
        self._only_waited = False
        self._begun, self._held = False, None
        self._quiet.clear()
        try:
            # Shielded, so an interrupt landing on the write itself
            # cannot leave it half done: the prompt goes out whole or
            # not at all, and which one is known.
            await asyncio.shield(self._client.query(prompt))
        except asyncio.CancelledError:
            self._sink = None        # it went out; reset_turn settles it
            raise
        except Exception:
            # It did not go out, so no turn is in flight.
            self._sink, self._dirty = None, False
            self._quiet.set()
            raise
        return q

    async def _next(self, q: asyncio.Queue):
        """The next message of the turn on q."""
        msg = await q.get()
        if msg is _GONE:
            raise ConnectionLost(self._lost or "the connection closed")
        return msg

    @property
    def connection_lost(self) -> bool:
        """True from the moment the connection dies until a new one is
        up."""
        return self._lost is not None

    async def set_permission_mode(self, backtalk_mode: str):
        """Live flip, no reconnect, conversation intact ("ask" maps to
        the SDK's "default", whose gated calls hit the spoken gate). The
        mode is remembered, so a rebuilt connection comes back in it. A
        request to go back to asking is remembered BEFORE the live flip
        is tried, so it holds for the next connection even when this one
        cannot switch; any other mode is remembered only once the live
        flip has succeeded."""
        sdk_mode = "default" if backtalk_mode == "ask" else backtalk_mode
        if sdk_mode == "default":
            self._sdk_mode = sdk_mode
        if self._client:
            await self._client.set_permission_mode(sdk_mode)
        self._sdk_mode = sdk_mode

    async def context_usage(self):
        """The CLI's own context-window breakdown, or None."""
        try:
            return await self._client.get_context_usage()
        except Exception:
            return None

    def _remember_session(self, rm):
        """Persist the session id after a completed turn, so the next
        launch can reattach (config: resume_last_session). Must never
        break a turn; silence on any failure. A turn that ended in an
        error saves nothing, so a new conversation whose first turn
        fails never replaces the pointer to the one before it."""
        if not CFG.get("resume_last_session"):
            return
        if getattr(rm, "is_error", False):
            return
        sid = getattr(rm, "session_id", None)
        if not sid:
            return
        try:
            with open(SESSION_FILE, "w") as f:
                f.write(sid)
        except OSError:
            pass

    def _tally(self, rm, count_turn=True):
        """Session usage bookkeeping. Must never break a turn."""
        try:
            u = getattr(rm, "usage", None) or {}
            s = self.session
            if count_turn:
                s["turns"] += 1
            s["out_tokens"] += int(u.get("output_tokens") or 0)
            s["in_tokens"] += (int(u.get("input_tokens") or 0)
                               + int(u.get("cache_read_input_tokens")
                                     or 0))
            c = getattr(rm, "total_cost_usd", None)
            if c:
                s["cost"] += float(c)
        except Exception:
            pass

    async def _pull_rate_limits(self):
        """Ask the CLI outright how much of the plan is spent.

        A DIRECT QUERY, not the RateLimitEvent stream. The event fires
        rarely and usually arrives carrying resets_at with no utilization
        at all, so a listener built on it reports nothing most of the
        time -- which is exactly how this feature looked broken for its
        whole life. (Community fix, ai-visualizer issue #1.)

        THIS REACHES PAST THE SDK'S PUBLIC SURFACE ON PURPOSE, and a
        reader should know it rather than discover it. `get_usage` is a
        control request the bundled CLI answers but the SDK never wraps,
        so there is no supported call to make. The supported-looking
        alternative is a dead end and was tested as one: the terminal
        status line never fires in a headless session, so its numbers
        are unreachable from here.

        Which means this can stop working without anyone doing anything
        wrong, and the containment is the point. Every failure is
        swallowed and the readout simply goes quiet. It must never cost
        a turn, so it is also bounded -- an unanswered control request
        would otherwise hang the voice line mid-conversation."""
        if not CFG.get("show_usage"):
            return
        try:
            usage = await asyncio.wait_for(
                self._client._query._send_control_request(
                    {"subtype": "get_usage"}), 5)
            for window in ("five_hour", "seven_day"):
                w = (usage.get("rate_limits") or {}).get(window)
                if not w:
                    continue
                # Two spellings accepted deliberately: this shape is not
                # documented anywhere, so the cheap tolerance is worth
                # more than the tidiness. Both are percentages, and the
                # rest of the pipeline wants a 0..1 fraction.
                pct = w.get("utilization")
                if pct is None:
                    pct = w.get("used_percentage")
                pct = pct / 100 if pct is not None else None
                resets = w.get("resets_at")
                if isinstance(resets, str):
                    resets = int(datetime.fromisoformat(resets).timestamp())
                signals.set_rate_limit(window, pct, resets)
        except Exception:
            pass

    async def command(self, cmd: str) -> str:
        """Run a console slash command (/clear, /compact, /model,
        /effort) through the normal stream and return whatever text the
        CLI answered with (confirmations, errors). Slash-command replies
        arrive as COMPLETE AssistantMessages, not stream deltas, so
        ask_stream cannot see them. Bounded like reset_turn is: this
        stream is not trusted to always deliver, and an unbounded await
        here would deafen the whole voice loop. On timeout the pipe is
        left marked dirty so the next reset_turn drains or rebuilds.
        Raises OwnTurnStalled, with the command not sent and the pipe
        marked the same way, when a turn of the agent's own ahead of it
        has gone silent. Raises it as well, with the command not sent
        and the pipe NOT marked, when the whole of the time went on
        waiting for a turn of the agent's own that had not gone silent:
        that turn is left to finish, and nothing later stops it on this
        command's account."""
        texts = []
        clean = not self._dirty

        async def _collect():
            q = await self._send(cmd)
            while True:
                msg = await self._next(q)
                t = type(msg).__name__
                if t == "AssistantMessage":
                    for b in getattr(msg, "content", []) or []:
                        txt = getattr(b, "text", None)
                        if txt:
                            texts.append(txt)
                elif t == "ResultMessage":
                    self._tally(msg, count_turn=False)
                    self._remember_session(msg)
                    break

        try:
            await asyncio.wait_for(_collect(), 90)
        except asyncio.TimeoutError:
            if clean and (self._only_waited or not self._dirty):
                # The command never went out: the time ran out while
                # _send was still waiting for a turn of the agent's own.
                # (Once a prompt is on the pipe, _send has marked it
                # dirty and not as only waited on.) That turn has not
                # been silent for OWN_TURN_SILENCE_S, or the wait would
                # have ended on that, so the pipe is put back as it was
                # found and the next thing said does not stop it.
                self._dirty = self._only_waited = False
                log(f"[brain] console command not sent: {cmd!r} waited "
                    f"90 seconds behind a turn the agent is taking by "
                    f"itself, which has not gone silent. That turn is "
                    f"left running")
                raise OwnTurnStalled(
                    "the agent's own turn had not ended when the console "
                    "command stopped waiting for it") from None
            self._sink = None
            log(f"[brain] console command timed out: {cmd!r}")
            return "error: the command timed out"
        except OwnTurnStalled:
            # Not sent. The pipe is left marked the same way, so the
            # next reset_turn tells that turn to stop.
            self._dirty = self._only_waited = True
            raise
        return " ".join(texts).strip()

    async def interrupt(self):
        if self._client and self._lost is None:
            await self._client.interrupt()

    async def reset_turn(self, timeout: float = 8.0,
                         own_turn: bool = False):
        """Settle the message pipe before the next query goes out.

        THE OFF-BY-ONE BUG, and why this method exists: the SDK client
        has ONE shared message stream, and a reply is matched to its
        question by order alone: whatever comes before the next
        ResultMessage. A cancelled turn is still in flight, so the next
        query would be answered with the dead turn's leftovers, and
        every ask after that would answer the PREVIOUS question for the
        rest of the session. So: interrupt the dead turn, then wait
        until the reader has taken it off the pipe through its
        ResultMessage. No-op when the last turn was read clean.

        When the pipe cannot be settled the session is rebuilt, and the
        caller is told so it can say so out loud. Returns None when the
        same connection carries on, else how the rebuild ended:
          "rejoined"  a new connection, back in the same conversation
          "fresh"     a new connection and a new conversation
          "down"      no connection; the next call tries again
        A connection that DIED (the reader saw it end) rejoins its
        conversation, and so does one rebuilt over a turn the agent took
        by itself. A turn of ours that would not end starts fresh.

        own_turn=True also settles a turn the agent is taking by itself
        right now, with no query of ours behind it: that turn is told to
        stop and waited on like an interrupted one. It is for the caller
        whose question got OwnTurnStalled."""
        if self._client is None or self._lost is not None:
            return await self._rebuild(
                self._lost or "the last restart did not finish",
                rejoin=True)
        if own_turn and not self._dirty and not self._quiet.is_set():
            self._dirty = self._only_waited = True
        if not self._dirty:
            return None
        self._sink = None            # nobody is waiting on the dead turn
        try:
            await asyncio.wait_for(self._client.interrupt(), 5)
        except Exception:
            pass  # turn may already be over; the wait below is the point
        try:
            await asyncio.wait_for(self._quiet.wait(), timeout)
        except asyncio.TimeoutError:
            # Can't re-align: rebuild the session rather than run
            # desynced, which would answer every question one turn late
            # for the rest of the day. A turn of OURS that will not end
            # costs this voice session's conversation memory. When no
            # query of ours is out there (the wait was on a turn the
            # agent was taking by itself), the conversation is rejoined:
            # nothing the person asked went sideways, so the rebuild
            # should not cost them what was said before.
            if self._only_waited:
                return await self._rebuild(
                    "a turn the agent took by itself did not end within "
                    f"{timeout:g} seconds of being told to stop",
                    rejoin=True)
            return await self._rebuild(
                "the interrupted turn did not end within "
                f"{timeout:g} seconds of being told to stop",
                rejoin=False)
        if self._lost is not None:
            return await self._rebuild(self._lost, rejoin=True)
        self._dirty = False
        return None

    async def _rebuild(self, why: str, rejoin: bool) -> str:
        """Replace the connection. The log gets the reason and the
        outcome; the caller gets the outcome (see reset_turn)."""
        was = self._session_id
        if not rejoin or self._unproven:
            self._session_id = None
        sid = self._session_id
        log(f"[brain] rebuilding the session: {why}")
        await self._close()
        self._resume_id = sid
        try:
            await asyncio.wait_for(self.start(), 120)
        except Exception as e:
            log(f"[brain] the session could not be restarted "
                f"({type(e).__name__}: {str(e)[:200]}). The next request "
                f"tries again")
            await self._close()
            return "down"
        if self.resumed:
            self._unproven = True
            self._restart_note = _REJOINED_NOTE
            log(f"[brain] rejoined the same conversation (session "
                f"{sid[:8]}). The turn that was in flight did not finish")
            return "rejoined"
        self._session_id = None
        self._unproven = False
        self._restart_note = _FRESH_NOTE
        log("[brain] started a new conversation (conversation memory "
            "for this session resets)"
            + (f". The old one is still on this machine as session {was}"
               if was else ""))
        return "fresh"

    async def _close(self):
        """Stop reading and let go of the connection. Never raises."""
        task, self._pump_task = self._pump_task, None
        client, self._client = self._client, None
        self._drop_own_end()
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        if client is not None:
            try:
                await client.disconnect()
            except Exception:
                pass

    async def stop(self):
        await self._close()

    def _turn_failed(self, rm) -> TurnFailed:
        """Log why a turn ended in an error, and build what to raise."""
        why = ("; ".join(str(e) for e in (getattr(rm, "errors", None) or []))
               or str(getattr(rm, "result", None) or "")
               or "no reason given")
        why = " ".join(why.split())[:300]
        status = getattr(rm, "api_error_status", None)
        log(f"[brain] the turn ended in an error "
            f"({getattr(rm, 'subtype', '?')}"
            + (f", API status {status}" if status else "") + f"): {why}")
        return TurnFailed(why, status)

    async def ask_stream(self, utterance: str):
        """Yield complete sentences as they stream out of the model.

        Raises TurnFailed when the turn comes back as an error instead
        of an answer, and ConnectionLost when the connection ends under
        it. Complete sentences said before either are yielded first; a
        sentence still unfinished when the connection ends is dropped.
        Raises OwnTurnStalled, before anything is sent or yielded, when
        the agent's own turn ahead of this one has gone silent: the
        caller settles the pipe with reset_turn and asks again."""
        note = self._restart_note
        q = await self._send((note or "") + utterance)
        if note:
            self._restart_note = None
        buf = ""
        failed = None
        try:
            while True:
                msg = await self._next(q)
                t = type(msg).__name__
                if t == "StreamEvent":
                    ev = getattr(msg, "event", {}) or {}
                    if ev.get("type") == "content_block_delta":
                        delta = ev.get("delta", {}) or {}
                        if delta.get("type") == "text_delta":
                            buf += delta.get("text", "")
                            # emit any complete sentences
                            while True:
                                end = _sentence_end(buf)
                                if end is None:
                                    break
                                sentence, buf = (buf[:end].strip(),
                                                 buf[end:])
                                if sentence:
                                    yield sentence
                    elif ev.get("type") == "content_block_stop":
                        # End of a speech block (e.g. right before a tool
                        # call): flush NOW. Without this, pre-tool filler
                        # ("On it — let me grab that.") sits silent in the
                        # buffer through the whole tool run, then plays
                        # glued to the answer: long dead air, then two
                        # thoughts at once.
                        tail = buf.strip()
                        buf = ""
                        if tail:
                            yield tail
                        yield None    # block ended: speak what is held
                elif t == "ResultMessage":
                    self._tally(msg)
                    self._remember_session(msg)
                    await self._pull_rate_limits()
                    if getattr(msg, "is_error", False):
                        failed = msg
                    break
        finally:
            if self._sink is q:
                self._sink = None    # nobody is reading this turn now
        tail = buf.strip()
        if tail:
            yield tail
        if failed is not None:
            raise self._turn_failed(failed)


if __name__ == "__main__":
    import time

    async def demo():
        b = WarmBrain()
        await b.start()
        for prompt in ("Voice check: greet me in one sentence.",
                       "And what's two plus two, spoken like yourself?"):
            t0 = time.time()
            async for s in b.ask_stream(prompt):
                if s is None:
                    continue
                print(f"  ({time.time()-t0:4.1f}s) {s}", flush=True)
        await b.stop()

    asyncio.run(demo())
