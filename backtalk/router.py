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
"""Local-vs-cloud routing for backtalk's dispatch loop.

Default leans CLOUD, not local — changed 2026-11-13 at Kevin's
explicit call. The previous default-local design (see git history for
the long version) depended on reliably detecting "Cipher" as the cue
to leave local — but that cue is exactly the thing Whisper sometimes
drops: a short word immediately followed by a distinct pause is a
known failure mode (confirmed live 2026-11-13 against saved debug
wavs, reproduced across multiple Whisper model sizes, several decoding
parameters, and audio preprocessing attempts — see backtalk's
TROUBLESHOOTING.md for the full writeup). When the cue that was
supposed to trigger the SAFE default gets silently eaten, the message
vanishes into Rosa instead, often with no sign anything went wrong.
Kevin also rarely talks to Rosa at all, which makes the asymmetry
worse: defaulting local on a dropped cue fails toward the rare case
AND the costly-to-miss one, while defaulting cloud fails (if it ever
does) toward the common case and the cheap-to-notice one.

Addressing Rosa by name is the one thing that still reliably routes
local — handled upstream by strip_force_local(), checked before this
module's route() is ever called. By the time text reaches route()
below, every explicit-Rosa path has already had its chance, so the
only sane fallback left is cloud, unconditionally.
"""
import re

# Whisper mishears "Cipher" the same handful of ways across every
# phrase that names her, spoken or typed as a transcript — this is the
# same catalog backtalk.json's quit_phrases was built from (that file
# has the original field reports for each spelling). Every cue list
# below that names Kevin's own spoken reference to Cipher is generated
# from this tuple instead of hand-typed, so a future mishearing only
# needs adding once here.
_CIPHER_MISHEARINGS = ("cipher", "cypher", "slipher", "stifer", "sniper")

# Spoken to explicitly call out Cipher by name and strip the preamble
# before it's sent on — redundant with the cloud default for routing
# purposes now, but still useful so "ask Cipher directly, ..." doesn't
# just get forwarded verbatim with that instruction still attached.
# Matched as a PREFIX after normalization, so it's stripped cleanly
# off the front of the utterance.
FORCE_CLOUD_PHRASES = tuple(
    f"ask {m} directly" for m in _CIPHER_MISHEARINGS
) + tuple(
    f"ask the real {m}" for m in _CIPHER_MISHEARINGS
)

# The reverse: opening an utterance with the local model's own name
# forces it there regardless of keywords — Kevin's explicit ask.
# Read from config, not hardcoded, so a future rename (local_llm.name)
# doesn't leave a stale trigger behind. If Whisper ever mishears this
# name the way it mishears "Cipher" (see backtalk.json's quit_phrases
# for that precedent), add the misheard spellings here too.
def _force_local_names() -> tuple[str, ...]:
    from backtalk.config import CFG
    name = CFG.get("local_llm", {}).get("name") or ""
    return (name.lower(),) if name else ()


def _norm(text: str) -> str:
    """Local copy of main.py's _norm_speech normalization (lowercase,
    non-letters to spaces, collapsed) — duplicated rather than imported
    to avoid a circular import between router.py and main.py."""
    out = []
    for ch in text.lower():
        out.append(ch if ch.isalpha() else " ")
    return " ".join("".join(out).split())


def strip_force_cloud(text: str) -> tuple[str, bool]:
    """Returns (text_to_use, forced). If a force-cloud phrase opens the
    utterance, it's stripped and forced=True; otherwise the text is
    returned unchanged with forced=False."""
    norm = _norm(text)
    for phrase in FORCE_CLOUD_PHRASES:
        if norm.startswith(phrase):
            # Strip the same number of words from the front of the
            # ORIGINAL text (not the normalized one) so punctuation in
            # the remainder survives.
            word_count = len(phrase.split())
            remainder = " ".join(text.split()[word_count:]).strip(" ,.-")
            return (remainder or text), True
    return text, False


def strip_force_local(text: str) -> tuple[str, bool]:
    """Returns (text_to_use, forced). If the utterance opens by naming
    the local model directly ("Rosa, ..."), it's stripped and
    forced=True; otherwise the text is returned unchanged with
    forced=False. Checked before FORCE_CLOUD_PHRASES/route() in
    main.py — addressing her by name is the most explicit signal
    there is, so it wins over everything else, including a pending
    awaiting_answer flag."""
    norm = _norm(text)
    for name in _force_local_names():
        if norm == name or norm.startswith(name + " "):
            remainder = " ".join(text.split()[1:]).strip(" ,.-")
            return (remainder or text), True
    return text, False


# Proofread/tone-edit mode — Kevin's ask 2026-08-31. Unconditional,
# like strip_force_local: this always means "run local_llm.edit() on
# whatever follows," regardless of keywords or a pending awaiting_answer
# state, since it's an explicit, deliberate request for a specific
# capability rather than an ordinary question that needs routing.
PROOFREAD_PHRASES = ("proofread this",)


def strip_proofread(text: str) -> tuple[str, bool]:
    """Returns (text_to_edit, triggered). Prefix-matched like the other
    force phrases — "proofread this" opens the utterance, everything
    after it (the instruction, if any, plus the text itself) is handed
    to local_llm.edit() untouched."""
    norm = _norm(text)
    for phrase in PROOFREAD_PHRASES:
        if norm.startswith(phrase):
            word_count = len(phrase.split())
            remainder = " ".join(text.split()[word_count:]).strip(" ,.-:")
            return (remainder or text), True
    return text, False


def route(text: str) -> str:
    """"local" or "cloud" — see module docstring for the reasoning.
    By the time text reaches here, strip_force_local() has already had
    its shot at catching an explicit "Rosa, ..." — nothing left to
    check for, so this is unconditional."""
    return "cloud"


# Phrases that ask Kevin for a decision without necessarily ending the
# sentence in "?" — confirmed missed live 2026-08-31: "Still waiting on
# your yes to actually build that one." is exactly this shape, and the
# bare-"?" check let Kevin's "Yes, build it" fall through to the local
# router's default instead of forcing back to whoever asked.
_AWAITING_CUES = (
    "waiting on your", "want me to", "should i", "need your",
    "let me know", "your call", "go ahead and confirm",
    # "I'm expecting you to hand me something next" phrasings — missed
    # live 2026-08-31: "Ready when you paste it" didn't match any cue
    # above, so the paste that followed fell through to the router
    # instead of forcing back to whoever asked for it.
    "when you paste", "go ahead and paste", "paste it", "share it",
    "send it over",
)


def is_awaiting_answer(sentence: str) -> bool:
    """True if this (the last spoken sentence of a reply) is the kind
    of thing that expects Kevin's next utterance to answer it — either
    a literal question, or one of the common non-"?" phrasings that
    still asks for a decision."""
    s = sentence.rstrip()
    if s.endswith("?"):
        return True
    low = s.lower()
    return any(cue in low for cue in _AWAITING_CUES)


# Rosa offering to escalate a question to Cipher — Kevin's ask
# 2026-09-01: instead of just declining something outside her lane, she
# should offer to forward it. Deliberately its own cue set, not folded
# into _AWAITING_CUES/is_awaiting_answer: that generic mechanism just
# forces WHATEVER Kevin says next to Cipher with no memory of what
# prompted it, which is fine for a normal pending question but wrong
# here — a bare "yes" reaching Cipher with no context is useless, so
# main.py needs to know specifically that a YES means "resend the
# original question," not "send this."
# Was a fixed literal-phrase list ("forward this to cipher", etc.) --
# broke live 2026-09-10 the first time Rosa phrased it any differently
# ("Want me to forward this REQUEST to Cipher?" -- one extra word was
# enough to miss every entry). Rosa's an LLM; she won't reliably repeat
# the exact same wording. Loosened to a pattern instead: the verb and
# "cipher" just need to both appear, verb first -- still narrow enough
# not to false-positive on the reverse case ("Cipher forwarded me a
# document...", tested), but no longer brittle against normal phrasing
# drift the way an exact-string whitelist is.
_FORWARD_OFFER_PATTERN = re.compile(r"\b(forward|send|pass)\b.*\bcipher\b")


def is_forward_offer(sentence: str) -> bool:
    """True if Rosa's reply is offering to escalate the question that
    was just asked, rather than a generic pending question of her own."""
    return bool(_FORWARD_OFFER_PATTERN.search(sentence.lower()))


# A short, deliberately narrow whitelist — matched as whole words/phrases
# against the normalized utterance, never a raw substring (a raw "yes"
# substring check would misfire on "yesterday").
_AFFIRMATIVE_WORDS = ("yes", "yeah", "yep", "yup", "sure", "please",
                      "confirmed", "confirm")
_AFFIRMATIVE_PHRASES = ("go ahead", "do it", "send it", "forward it",
                        "please do")


def is_affirmative(text: str) -> bool:
    """True if this utterance reads as a plain "yes" to a pending
    yes/no offer — used to decide whether to actually forward a
    pending question, so it's kept narrow on purpose rather than
    reusing the broader awaiting-answer cue style."""
    norm = _norm(text)
    if any(norm.startswith(p) for p in _AFFIRMATIVE_PHRASES):
        return True
    words = norm.split()
    return bool(words) and words[0] in _AFFIRMATIVE_WORDS


# Kevin explicitly asking to resend his last local question through
# Cipher instead, unprompted by any offer from Rosa — "Rosa, send that
# to Cipher" after she's already answered something, when he'd rather
# have Cipher's take. Distinct from _FORWARD_OFFER_CUES (that's HER
# text offering to escalate); this is HIS command triggering it
# directly, any time, whether or not she ever offered.
_RESEND_LAST_TEMPLATES = (
    "send that to {m}",
    "send that last request to {m}", "send the last request to {m}",
    "send that last one to {m}", "send the last one to {m}",
    "forward that to {m}",
    "forward that last request to {m}", "forward the last request to {m}",
    "forward that last one to {m}", "forward the last one to {m}",
)
_RESEND_LAST_CUES = tuple(
    t.format(m=m) for t in _RESEND_LAST_TEMPLATES for m in _CIPHER_MISHEARINGS
)


def is_resend_last(text: str) -> bool:
    """True if Kevin is asking to replay his last local question
    through Cipher instead — checked as a substring so it still
    matches whether or not he addresses Rosa by name first."""
    low = text.lower()
    return any(cue in low for cue in _RESEND_LAST_CUES)
