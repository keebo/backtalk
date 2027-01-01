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
"""A local, on-device LLM for self-contained questions that don't need
Claude's tools, vault access, or conversation memory — MLX, tuned for
Apple Silicon's unified memory, so it shares the GPU cleanly with
Kokoro instead of fighting it for a discrete card that doesn't exist
on a Mac.

Opt-in: nothing in this module runs unless CFG["local_llm"]["enabled"]
is true. See router.py for the decision of WHEN to use this; this
module only knows how, not when.
"""
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from backtalk import date_calc, math_calc
from backtalk.config import CFG
from backtalk.mlx_lock import mlx_guard
from backtalk.vlog import log

_model = None
_tokenizer = None
_lock = threading.Lock()

# Kevin's own timezone, not whatever the machine happens to be set to —
# same zone daily_token_report.py already anchors on for the same reason.
_TZ = ZoneInfo("America/New_York")


def _today():
    """Computed fresh on every call, never cached — a stale date baked
    into a long-lived process would be worse than no date at all."""
    return datetime.now(_TZ).date()


def _current_date_str() -> str:
    return _today().strftime("%A, %B %-d, %Y")


def _system_prompt() -> str:
    """Built fresh each call (cheap string formatting) so a config
    change to local_llm.name/rules/context/about_cipher takes effect
    without a restart-only module-level constant getting stuck stale.

    rules, context, and about_cipher are a deliberately STATIC,
    Cipher-curated framework, not memory Rosa accumulates herself —
    she has no write path back to config.py, only a read of whatever's
    there when this runs. See config.py's local_llm block for the
    reasoning. Today's date is the one piece of dynamic, non-curated
    fact injected here — Kevin flagged 2026-08-31 that she declined a
    plain "what day is Friday" question for lack of it, and date
    arithmetic is exactly the kind of self-contained thing she should
    handle without a Claude turn."""
    cfg = CFG.get("local_llm", {})
    name = cfg.get("name") or "the local assistant"
    base = (
        f"You are {name}, a fast, local voice assistant answering a "
        "quick, self-contained question — no access to files, tools, "
        "the internet, or any prior conversation, and you are NOT the "
        "user's main assistant (a separate, much larger model handles "
        "anything needing real context or tools — if asked who you "
        f"are, say you're {name}, the quick local model, not that "
        "larger assistant). Answer in 1-3 short spoken sentences, "
        "plain prose, no markdown, no lists, no code blocks. If the "
        "question genuinely needs real-world lookup, tool access, or "
        "memory of a past conversation, don't guess — say in one short "
        "sentence that Cipher should handle this, then ask exactly: "
        "\"Want me to forward this to Cipher?\""
    )
    context = cfg.get("context") or ""
    about_cipher = cfg.get("about_cipher") or ""
    rules = cfg.get("rules") or []
    parts = [base, f"Today's date is {_current_date_str()} — use this "
             "directly for any date/day-of-week arithmetic instead of "
             "declining for lack of it."]
    if context:
        parts.append(f"About the user: {context}")
    if about_cipher:
        parts.append(f"About Cipher: {about_cipher}")
    if rules:
        parts.append("Additional rules: " + " ".join(rules))
    return " ".join(parts)


def warm():
    """Load the model AND run one throwaway generation, cached at
    module level — mirrors mouth.warm()'s pattern for Kokoro. Called at
    startup so both costs are absorbed before any real question, not
    paid mid-turn.

    The load alone (~3s) is not the whole warmup: benchmarked directly,
    the first real generate() call after a fresh load pays its own
    one-time cost (~6s on this machine, presumably MLX/Metal kernel
    compilation, same shape as the MPS warmup Kokoro pays) — every call
    after that first one drops to well under a second. Skipping the
    throwaway generation here would just move that cost onto Kevin's
    actual first local-routed question instead of hiding it behind the
    greeting."""
    global _model, _tokenizer
    with _lock:
        if _model is None:
            from mlx_lm import load
            name = CFG.get("local_llm", {}).get(
                "model", "mlx-community/Qwen2.5-7B-Instruct-4bit")
            log(f"[local_llm] loading {name}...")
            t0 = time.time()
            _model, _tokenizer = load(name)
            log(f"[local_llm] loaded ({time.time() - t0:.1f}s), "
                "warming up...")
            t1 = time.time()
            _generate_raw(_model, _tokenizer, "Say ready.")
            log(f"[local_llm] ready ({time.time() - t1:.1f}s warmup, "
                f"{time.time() - t0:.1f}s total)")
    return _model, _tokenizer


def _generate_raw(model, tokenizer, text: str, system: str | None = None,
                   max_tokens: int | None = None) -> str:
    from mlx_lm import generate as _mlx_generate
    from mlx_lm.sample_utils import make_logits_processors

    # A caller-supplied system prompt (edit mode) opts out of the
    # default Q&A framing entirely — date/math annotation only makes
    # sense there, not when the "question" is actually a block of text
    # to edit.
    if system is None:
        system = _system_prompt()
        dates_note = date_calc.annotate(text, _today())
        if dates_note:
            system = f"{system} {dates_note}"
        math_note = math_calc.annotate(text)
        if math_note:
            system = f"{system} {math_note}"

    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system},
         {"role": "user", "content": text}],
        add_generation_prompt=True, tokenize=False)
    if max_tokens is None:
        max_tokens = CFG.get("local_llm", {}).get("max_tokens", 200)
    cfg = CFG.get("local_llm", {})
    logits_processors = make_logits_processors(
        repetition_penalty=cfg.get("repetition_penalty", 1.15),
        repetition_context_size=cfg.get("repetition_context_size", 400))
    with mlx_guard("local_llm") as acquired:
        if not acquired:
            raise RuntimeError(
                "local_llm: could not get the shared MLX lock -- "
                "mouth or ears is stalled using the GPU")
        out = _mlx_generate(model, tokenizer, prompt=prompt,
                            max_tokens=max_tokens, verbose=False,
                            logits_processors=logits_processors)
    return out.strip()


def generate(text: str) -> str:
    """Blocking (MLX generation is synchronous) — callers on the async
    event loop should run this in an executor, not await it directly."""
    model, tokenizer = warm()
    return _generate_raw(model, tokenizer, text)


def _edit_system_prompt() -> str:
    """Deliberately NOT the normal Q&A prompt — proofreading/editing is
    a return-the-whole-text task, the opposite shape of "1-3 short
    spoken sentences." Kevin's ask 2026-08-31: correct grammar/spelling
    on pasted paragraphs, and separately, tone rewrites ("make this
    more professional/friendly"). One flexible mode covers both — the
    instruction lives in the user's own message, this prompt just
    tells the model to follow it and return nothing else."""
    cfg = CFG.get("local_llm", {})
    name = cfg.get("name") or "the local assistant"
    return (
        f"You are {name}, editing a piece of text exactly as "
        "instructed. The user's message may include an instruction "
        "(for example: fix the grammar and spelling, make this more "
        "professional, make this friendlier) followed by the text to "
        "edit. If no explicit instruction is given, default to fixing "
        "grammar and spelling only — do not change tone or meaning "
        "unless asked. Return ONLY the edited text, preserving the "
        "original paragraph breaks. No commentary, no preamble, no "
        "markdown, no quotation marks around the output."
    )


def edit(text: str) -> str:
    """Proofread/tone-edit mode — a block of text in, the edited block
    out, no other framing. Much higher token budget than generate()'s
    short-spoken-answer default, since the output is meant to be as
    long as the input. Blocking, same as generate()."""
    model, tokenizer = warm()
    max_tokens = CFG.get("local_llm", {}).get("edit_max_tokens", 1200)
    return _generate_raw(model, tokenizer, text,
                          system=_edit_system_prompt(),
                          max_tokens=max_tokens)


def _delegate_system_prompt() -> str:
    """Deliberately NOT the voice Q&A prompt: no "answer in 1-3 spoken
    sentences" (a delegated sub-task's result might be a paragraph,
    a list, a rewritten block — whatever shape fits), and no
    decline-and-offer-to-forward behavior (see _system_prompt) — that
    exists for a live conversation with Kevin where an out-of-scope
    question needs a graceful redirect. Here the caller is Cipher, not
    Kevin, and Cipher has already judged the sub-task is self-contained
    before handing it over, so there's no one to redirect to and
    nothing to decline. Kevin's ask 2026-09-03: a way to offload
    self-contained pieces of a larger task to save Claude tokens,
    without inheriting Rosa's voice-specific framing built for a
    completely different calling context."""
    cfg = CFG.get("local_llm", {})
    name = cfg.get("name") or "the local assistant"
    return (
        f"You are {name}, completing a specific, self-contained "
        "sub-task handed to you by Cipher, the user's main assistant "
        "— not answering a live spoken question. Complete the task "
        "exactly as instructed and return ONLY the result: no "
        "commentary, no preamble, no meta-discussion about the task, "
        "no markdown unless the result itself calls for it (e.g. a "
        "requested list)."
    )


def delegate(text: str) -> str:
    """A self-contained sub-task in, the result out — no voice-reply
    framing, no decline/forward behavior. For Cipher (not Kevin) to
    call directly on a piece of a larger task that doesn't need tools,
    file access, or conversation memory, saving a full Claude turn on
    work a local model can do reliably enough. Same higher token
    budget as edit(), since a delegated result's length should fit the
    task, not a spoken-reply limit. Blocking, same as generate()."""
    model, tokenizer = warm()
    max_tokens = CFG.get("local_llm", {}).get("edit_max_tokens", 1200)
    return _generate_raw(model, tokenizer, text,
                          system=_delegate_system_prompt(),
                          max_tokens=max_tokens)


def _job_system_prompt() -> str:
    """For a job Kevin submits directly through a face's own widget
    (the Rosa job queue, main.py's _rosa_queue_loop) — a genuinely
    different calling context from delegate() above, not just a
    relabeling of it. delegate()'s "no commentary, no meta-discussion"
    instruction exists because CIPHER calls it and needs a bare,
    parseable result to use programmatically; it was never written
    with a Kevin-facing use case in mind. Confirmed live 2026-09-08:
    that blanket instruction was silently overriding a "report the
    specific changes you made" instruction Kevin gave through the
    widget, since a stronger, foundational system-prompt constraint
    beats a conflicting task instruction on a model this size. This
    prompt drops that restriction instead of loosening delegate()
    itself, which would risk Cipher's own internal calls getting
    unwanted chattier results back."""
    cfg = CFG.get("local_llm", {})
    name = cfg.get("name") or "the local assistant"
    return (
        f"You are {name}, completing a task Kevin submitted directly "
        "through his own tool, not a sub-task from Cipher. Follow the "
        "instruction exactly, including any requested formatting or "
        "additional detail it asks for — a summary of changes made, "
        "an explanation, or anything else explicitly requested. Don't "
        "add anything beyond what was actually asked for."
    )


def delegate_job(text: str) -> str:
    """Same mechanics as delegate() (blocking, same generation path),
    but for a job Kevin submitted directly through a face's widget —
    see _job_system_prompt() for why this needs its own, less
    restrictive prompt instead of reusing delegate()'s. Slightly more
    token headroom than delegate()'s default, since "corrected text
    plus a changes summary" genuinely needs more room than a bare
    result for anything beyond a short passage."""
    model, tokenizer = warm()
    max_tokens = CFG.get("local_llm", {}).get("job_max_tokens", 2400)
    return _generate_raw(model, tokenizer, text,
                          system=_job_system_prompt(),
                          max_tokens=max_tokens)
