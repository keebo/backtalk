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

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient

try:
    from claude_agent_sdk import CanUseToolShadowedWarning
except ImportError:                       # older SDKs: nothing to silence
    CanUseToolShadowedWarning = None

from backtalk import signals
from backtalk.config import CFG, DISCIPLINE
from backtalk.vlog import log, log_debug
from backtalk import signals

_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def _msg_tag(msg) -> str:
    """Short label for a raw SDK message, for the off-by-one desync
    investigation (2026-08-29): type name, plus the subtype for a
    SystemMessage since that's where a task_notification would surface —
    the suspected but unconfirmed trigger for a query landing paired
    with the wrong response."""
    t = type(msg).__name__
    sub = getattr(msg, "subtype", None)
    return f"{t}:{sub}" if sub else t


SESSION_FILE = os.path.join(CFG["signals_dir"], ".backtalk_session")


class BrainDisconnected(Exception):
    """The SDK's background message reader died mid-turn (any cause —
    a malformed line, a killed subprocess, a transport error) and the
    client has been rebuilt from scratch. Raised so the caller can tell
    this apart from a normal interrupt and say so out loud instead of
    silently going stale."""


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
        # The session to reattach to at the FIRST start only (config key
        # resume_last_session). Consumed on use: a desync rebuild in
        # reset_turn() must always start FRESH: a rebuild means a turn
        # went sideways mid-stream, the wrong moment to gamble on
        # reattaching. (Community proposal, issue #1.)
        self._resume_id = resume_id
        # True while a query's response hasn't been consumed through its
        # ResultMessage — i.e. the shared message pipe may hold leftovers.
        self._dirty = False
        # Mirrors the last state ask_stream asked the bus to show
        # ("thinking"/"working"). mouth.py's own "speaking" write during
        # playback overwrites the bus file with something stale the
        # instant the trailing sentence's audio finishes — this lets the
        # mouth restore the real current state instead of just leaving
        # the bus on whatever it happened to say last.
        self._state = "thinking"

    @property
    def turn_active(self) -> bool:
        """True from the moment a turn is sent until its ResultMessage
        lands. The mouth reads this before declaring idle, so a turn
        that goes quiet mid-tool-call doesn't read as nothing happening."""
        return self._dirty

    @property
    def current_state(self) -> str:
        """What the bus should show right now if nothing else (like
        mid-sentence playback) has a more current claim on it."""
        return self._state

    async def start(self):
        mode = CFG["permission_mode"]
        if mode == "default":
            mode = "ask"     # legacy alias, see config.py
        # backtalk's "ask" = the SDK's "default" mode with gated calls
        # routed to the spoken can_use_tool gate.
        sdk_mode = "default" if mode == "ask" else mode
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
                can_use_tool=self._can_use_tool,
                add_dirs=CFG["extra_dirs"],
                skills=CFG["visible_skills"],
                # SDK default is 1MB per stdout message; a single large
                # tool result (log dump, full-file read) can exceed that
                # and kill the reader task, hanging the whole session.
                max_buffer_size=CFG["max_buffer_size"],
                resume=rid,
            )
        if resume:
            try:
                self._client = ClaudeSDKClient(options=_opts(resume))
                await self._client.connect()
                log(f"[brain] resumed session {resume[:8]}")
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

    async def set_permission_mode(self, backtalk_mode: str):
        """Live flip, no reconnect, conversation intact ("ask" maps to
        the SDK's "default", whose gated calls hit the spoken gate)."""
        if self._client:
            sdk_mode = "default" if backtalk_mode == "ask" \
                else backtalk_mode
            await self._client.set_permission_mode(sdk_mode)

    async def context_usage(self):
        """The CLI's own context-window breakdown, or None."""
        try:
            return await self._client.get_context_usage()
        except Exception:
            return None

    def _remember_session(self, rm):
        """Persist the session id after a completed turn, so the next
        launch can reattach (config: resume_last_session). Must never
        break a turn; silence on any failure."""
        if not CFG.get("resume_last_session"):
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
            # Per-model weekly quotas -- a separate field from the two
            # account-wide windows above, confirmed live 2026-09-07 by
            # dumping a raw get_usage response: `rate_limits.model_scoped`
            # is a list of {display_name, utilization, resets_at}, one
            # entry per model that has its own scoped limit (currently
            # just Fable). Same percentage/ISO shape as five_hour/
            # seven_day, so the same conversion applies. Keyed by the
            # model's own lowercased name rather than hardcoded to
            # "fable" so a future second scoped model shows up for free.
            for m in (usage.get("rate_limits") or {}).get("model_scoped") or []:
                name = (m.get("display_name") or "").strip().lower()
                if not name:
                    continue
                pct = m.get("utilization")
                pct = pct / 100 if pct is not None else None
                resets = m.get("resets_at")
                if isinstance(resets, str):
                    resets = int(datetime.fromisoformat(resets).timestamp())
                signals.set_rate_limit(name, pct, resets)
        except Exception:
            pass

    async def command(self, cmd: str, timeout: float = 90) -> str:
        """Run a console slash command (/clear, /compact, /model,
        /effort) through the normal stream and return whatever text the
        CLI answered with (confirmations, errors). Slash-command replies
        arrive as COMPLETE AssistantMessages, not stream deltas, so
        ask_stream cannot see them. Bounded like reset_turn is: this
        stream is not trusted to always deliver, and an unbounded await
        here would deafen the whole voice loop. Caller can widen the
        bound for commands whose duration scales with conversation size
        (/compact) rather than being near-instant. On timeout the pipe
        is left marked dirty so the next reset_turn drains or rebuilds."""
        self._dirty = True
        await self._client.query(cmd)
        texts = []

        async def _collect():
            async for msg in self._client.receive_response():
                t = type(msg).__name__
                if t == "AssistantMessage":
                    for b in getattr(msg, "content", []) or []:
                        txt = getattr(b, "text", None)
                        if txt:
                            texts.append(txt)
                elif t == "ResultMessage":
                    self._dirty = False
                    self._tally(msg, count_turn=False)
                    self._remember_session(msg)
                    break

        try:
            await asyncio.wait_for(_collect(), timeout)
        except asyncio.TimeoutError:
            log(f"[brain] console command timed out: {cmd!r}")
            return "error: the command timed out"
        return " ".join(texts).strip()

    async def interrupt(self):
        if self._client:
            await self._client.interrupt()

    async def reset_turn(self, timeout: float = 8.0):
        """Re-align the message pipe before every turn — not just after
        a KNOWN interrupted/failed one.

        THE OFF-BY-ONE BUG, and why this method exists: the SDK client
        has ONE shared message stream and receive_response() stops at
        the FIRST ResultMessage it sees — there is no pairing between a
        query and its response. A cancelled turn stops consuming
        mid-stream, leaving the dead turn's remaining messages
        (including its ResultMessage) buffered. The next query then
        pairs with those leftovers: the first ask lands on the stale
        ResultMessage and yields nothing, and every ask after that
        answers the PREVIOUS question — for the rest of the session.
        So: interrupt the dead turn, then drain the pipe through its
        stale ResultMessage before the next query goes out.

        Confirmed 2026-08-29: a background task_notification landing
        mid-turn (any Bash/tool background job completing) can make
        receive_response() stop on ITS boundary marker instead of the
        real turn's ResultMessage, clearing self._dirty as if the turn
        ended clean when it didn't. That means self._dirty can lie, so
        gating this whole method on it (the old behavior) let exactly
        that case slip past the only repair mechanism, silently, for
        the rest of the session. Now this always attempts a drain: a
        short speculative one when self._dirty already says clean (catches
        anything orphaned behind that lie, at near-zero cost since
        there's normally nothing sitting there to find), the full
        timeout when self._dirty confirms a real turn needs re-aligning."""
        if not self._client:
            return
        known_dirty = self._dirty
        if known_dirty:
            try:
                await asyncio.wait_for(self._client.interrupt(), 5)
            except Exception:
                pass  # turn may already be over — the drain below is the point

        async def _drain() -> list[str]:
            tags = []
            async for msg in self._client.receive_response():
                tags.append(_msg_tag(msg))
                if type(msg).__name__ == "ResultMessage":
                    break
            return tags

        drain_timeout = timeout if known_dirty else 0.2
        try:
            drained = await asyncio.wait_for(_drain(), drain_timeout)
            if drained:
                log(f"[brain] interrupted turn drained ({len(drained)} stale messages)")
                log_debug(f"[brain] drained tags: {drained}")
            self._dirty = False
        except asyncio.TimeoutError:
            if not known_dirty:
                # Speculative peek found nothing in the pipe within budget —
                # the expected, common case. Not an error, nothing to rebuild.
                return
            log("[brain] stream desynced beyond repair — rebuilding the "
                "session (conversation memory for this session resets)")
            await self._rebuild_client()
        except Exception:
            if not known_dirty:
                return
            # Can't re-align — rebuild the session rather than run
            # desynced. Loses this voice session's conversation memory;
            # better than answering every question one turn late for the
            # rest of the day.
            log("[brain] stream desynced beyond repair — rebuilding the "
                "session (conversation memory for this session resets)")
            await self._rebuild_client()

    async def _rebuild_client(self):
        """Disconnect (best-effort) and reconnect fresh. The one place
        that recreates self._client after it's found broken — reset_turn's
        drain-failure branch and ask_stream's exception guard both call
        this instead of duplicating the rebuild steps."""
        try:
            await self._client.disconnect()
        except Exception:
            pass
        self._client = None
        await self.start()
        self._dirty = False

    async def stop(self):
        if self._client:
            await self._client.disconnect()
            self._client = None

    async def ask_stream(self, utterance: str):
        """Yield complete sentences as they stream out of the model.

        Guards the actual call to Claude: if the SDK's background message
        reader dies mid-turn for ANY reason (a malformed line, a killed
        subprocess, a transport hiccup — not just the one oversized-message
        case already fixed via max_buffer_size), the exception used to
        propagate straight out of this generator with nothing to catch it,
        leaving self._client permanently broken until the whole app was
        restarted: reset_turn's own rebuild path only runs as a side effect
        of an interrupted-turn drain, so a death outside that narrow window
        was never noticed or repaired. Now any failure here rebuilds the
        client immediately and surfaces as BrainDisconnected so the caller
        can say so out loud instead of quietly going stale."""
        self._dirty = True             # in flight until its ResultMessage
        tag = utterance[:40].replace("\n", " ")
        # Confirmed 2026-10-02: a turn can hit its ResultMessage having
        # spoken zero sentences — e.g. a background task_notification
        # riding the one shared message stream and getting mistaken for
        # this turn's own boundary (see reset_turn's docstring above).
        # ResultMessage carries no parent_tool_use_id/correlator that
        # would let this be filtered out precisely, so there's no way
        # to catch it before the fact. What we CAN fix: never let that
        # show up to Kevin as total silence — track whether anything
        # was actually yielded, and if not, say so instead of going
        # quiet. No auto-retry: the turn may have already run a real
        # tool call with side effects, so re-issuing it blind isn't safe.
        yielded_any = False
        _last_assistant_text = ""
        _streamed_accum = []
        try:
            await self._client.query(utterance)
            log_debug(f"[brain] >> {tag!r}")
            buf = ""
            async for msg in self._client.receive_response():
                t = type(msg).__name__
                # Off-by-one desync investigation (2026-08-29): log every
                # message type this stream hands back, tagged with the
                # utterance it's paired with — StreamEvent/ResultMessage
                # are the only types this loop otherwise understands, so
                # anything else (a task_notification SystemMessage is the
                # suspected culprit) has silently fallen through unlogged
                # until now. If one ever surfaces attached to the WRONG
                # utterance's stream, that's the smoking gun.
                if t not in ("StreamEvent", "ResultMessage"):
                    log_debug(f"[brain] .. {tag!r} recv {_msg_tag(msg)}")
                if t == "AssistantMessage":
                    # Diagnostic (2026-10-18): capture any text in the full
                    # AssistantMessage. Instant error replies (login, usage
                    # limit, prompt too long) arrive here with no StreamEvents.
                    try:
                        for _b in (getattr(msg, "content", None) or []):
                            _tx = getattr(_b, "text", None)
                            if _tx:
                                _last_assistant_text = _tx
                                log(f"[brain] {tag!r} assistant text: {_tx[:300]!r}")
                        _err = getattr(msg, "error", None)
                        if _err:
                            log(f"[brain] {tag!r} assistant error: {_err!r}")
                    except Exception:
                        pass
                if t == "StreamEvent":
                    ev = getattr(msg, "event", {}) or {}
                    if ev.get("type") == "content_block_start":
                        # Tool calls carry no text delta, so without this
                        # the face reads "idle" the whole time a background
                        # task (Bash, a file write, a dispatched subagent)
                        # is actually running. A text block starting again
                        # means the model resumed composing after a tool
                        # result came back.
                        cbt = (ev.get("content_block") or {}).get("type")
                        if cbt in ("tool_use", "server_tool_use"):
                            self._state = "working"
                            signals.set_state("working")
                            signals.static_start()
                        elif cbt == "text":
                            self._state = "thinking"
                            signals.set_state("thinking")
                    elif ev.get("type") == "content_block_delta":
                        delta = ev.get("delta", {}) or {}
                        if delta.get("type") == "text_delta":
                            buf += delta.get("text", "")
                            # emit any complete sentences
                            while True:
                                m = _SENTENCE_END.search(buf)
                                if not m:
                                    break
                                sentence, buf = (buf[:m.end()].strip(),
                                                 buf[m.end():])
                                if sentence:
                                    yielded_any = True
                                    _streamed_accum.append(sentence)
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
                            yielded_any = True
                            _streamed_accum.append(tail)
                            yield tail
                elif t == "ResultMessage":
                    try:
                        log(f"[brain] {tag!r} result subtype="
                            f"{getattr(msg, 'subtype', None)!r} is_error="
                            f"{getattr(msg, 'is_error', None)!r} result="
                            f"{str(getattr(msg, 'result', ''))[:300]!r}")
                    except Exception:
                        pass
                    self._dirty = False    # turn fully consumed — pipe aligned
                    self._tally(msg)
                    self._remember_session(msg)
                    await self._pull_rate_limits()
                    log_debug(f"[brain] << {tag!r} ResultMessage")
                    break
            tail = buf.strip()
            if tail:
                yielded_any = True
                _streamed_accum.append(tail)
                yield tail
            # Confirmed live 2026-12-14: a long, tool-heavy turn's closing
            # reply can arrive as one complete AssistantMessage with no
            # matching StreamEvent deltas (same no-deltas case the 2026-10-18
            # diagnostic above was watching for), while EARLIER shorter
            # updates in that same turn streamed normally and already set
            # yielded_any True. That made the old "turn was totally silent"
            # check below blind to this case — it only fires when NOTHING
            # in the whole turn was ever yielded, not when the LAST block
            # was dropped after good earlier output. Comparing the last
            # AssistantMessage's text against everything actually streamed
            # this turn catches that drop too, without re-speaking text
            # that already went out normally.
            #
            # Bug fixed live 2026-12-14, same session: the first real
            # restart with this code DUPLICATED a whole reply out loud.
            # Cause: this used to join _streamed_accum with "" (no
            # separator), so "Confirmed... gone." + "The fix is loaded."
            # became "...gone.The fix..." -- missing the space the raw
            # AssistantMessage text actually has between sentences. The
            # substring check then failed on perfectly-already-spoken
            # text and re-yielded the whole thing a second time.
            # Whitespace-normalizing both sides (collapse all runs of
            # whitespace to single spaces) makes the comparison tolerant
            # of exactly that kind of join/formatting mismatch.
            _spoken_norm = " ".join(" ".join(_streamed_accum).split())
            _last_norm = " ".join(_last_assistant_text.split()) if _last_assistant_text else ""
            if _last_norm and _last_norm not in _spoken_norm:
                log(f"[brain] {tag!r} final assistant text never streamed — "
                    f"surfacing it instead of dropping it")
                yielded_any = True
                yield _last_assistant_text
            elif not yielded_any:
                log(f"[brain] {tag!r} ended with zero spoken output — "
                    f"likely a mispaired stream boundary, surfacing instead "
                    f"of going silent")
                yield ("Sorry, I think that got lost somewhere — "
                       "can you ask that again?")
        except asyncio.CancelledError:
            raise    # a normal interrupt — reset_turn handles this path
        except Exception as e:
            log(f"[brain] connection lost mid-turn ({str(e)[:80]}) — "
                f"rebuilding")
            await self._rebuild_client()
            raise BrainDisconnected(str(e)) from e

    async def drain_pending(self, peek_timeout: float = 0.5):
        """Opportunistic idle-time check: is there real content sitting
        unconsumed on the shared stream with nobody reading it?

        Confirmed 2026-10-02: autonomous content (e.g. a reply generated
        off a background task_notification, with no active ask_stream()
        call in flight to catch it) can sit on the one shared stream
        completely unheard until the next real query's reset_turn()
        drains it as stale leftovers — by then it's too late to speak,
        only to discard. This is the fix: call this periodically while
        genuinely idle (never while a real turn is active — that
        stream is ask_stream's to read in that window, not this one's).
        Does NOT send a query; only checks what's already arrived.
        Yields real sentences as it finds them, same sentence-splitting
        as ask_stream. The common case is nothing's there — this
        returns having yielded nothing, cheaply, within peek_timeout."""
        if not self._client:
            return
        buf = ""
        try:
            agen = self._client.receive_response()
            while True:
                try:
                    msg = await asyncio.wait_for(agen.__anext__(), peek_timeout)
                except (asyncio.TimeoutError, StopAsyncIteration):
                    break
                t = type(msg).__name__
                if t == "StreamEvent":
                    ev = getattr(msg, "event", {}) or {}
                    if ev.get("type") == "content_block_delta":
                        delta = ev.get("delta", {}) or {}
                        if delta.get("type") == "text_delta":
                            buf += delta.get("text", "")
                            while True:
                                m = _SENTENCE_END.search(buf)
                                if not m:
                                    break
                                sentence, buf = (buf[:m.end()].strip(),
                                                 buf[m.end():])
                                if sentence:
                                    yield sentence
                    elif ev.get("type") == "content_block_stop":
                        tail = buf.strip()
                        buf = ""
                        if tail:
                            yield tail
                elif t == "ResultMessage":
                    self._tally(msg, count_turn=False)
                    self._remember_session(msg)
                    self._dirty = False
                    break
            tail = buf.strip()
            if tail:
                yield tail
        except Exception as e:
            log_debug(f"[brain] idle drain_pending failed: {e}")


if __name__ == "__main__":
    import time

    async def demo():
        b = WarmBrain()
        await b.start()
        for prompt in ("Voice check: greet me in one sentence.",
                       "And what's two plus two, spoken like yourself?"):
            t0 = time.time()
            async for s in b.ask_stream(prompt):
                print(f"  ({time.time()-t0:4.1f}s) {s}", flush=True)
        await b.stop()

    asyncio.run(demo())
