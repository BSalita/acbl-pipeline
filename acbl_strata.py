"""ACBL event strata (MP-limit) normalization for Elo board rows.

Used by ``acbl_elo_ratings_create.py`` to write ``mp_limit`` + ``strata_bucket``
onto Elo parquets. Keep in sync with ``elo/acbl_strata.py`` (API/UI).

K-weighting of Open vs restricted updates lives in
``mlBridge.mlBridgeAugmentLib.EVENT_MP_LIMIT_K_SCALE``.
"""
from __future__ import annotations

import re
from typing import Optional

BUCKET_OPEN = "open"
BUCKET_0_299 = "0-299"
BUCKET_0_499_NLM = "0-499-nlm"
BUCKET_0_749 = "0-749"
BUCKET_0_1500 = "0-1500"
BUCKET_OTHER = "other-restricted"

_CLUB_PREFIX_RE = re.compile(r"^MP\s*Limits:\s*", re.IGNORECASE)
_INT_RE = re.compile(r"[\d,]+")

# Limits in event names: a number ("0-750", "299er", "NLM/500"), or a word and the lowest limit it stands for.
_NAME_NUMBER_RE = re.compile(r"\b(?:0 ?[-/] ?|n?lm[-/])([1-9]\d?,\d{3}|[1-9]\d*)\b|\b([1-9]\d?,\d{3}|[1-9]\d*) ?'?er\b")
_NAME_WORDS = (
    (re.compile(r"\brush\b|golden opportunity|gold mine"), 750),
    (re.compile(r"\bnlm\b|\bnon-? ?life"), 500),
    (re.compile(r"\bmid-? ?fl"), 3000),
    (re.compile(r"\bflight b\b|(?<!a/)\bb/c\b"), 1500),
    (re.compile(r"\bflight c\b|\bi/n\b|\bnewer\b|\blimited\b"), 500),
    (re.compile(r"\bnewcomer|\bnovice|\bbeginner"), 300),
)
_USUAL_LIMITS = (300, 500, 750, 1500, 3000)


def _parse_int_token(token: str) -> Optional[int]:
    token = (token or "").strip()
    if not token or token.lower() == "none":
        return None
    m = _INT_RE.search(token.replace(",", ""))
    if not m:
        return None
    try:
        return int(m.group(0).replace(",", ""))
    except ValueError:
        return None


def club_top_mp_limit(mp_limits_raw: str | None) -> Optional[int]:
    """Top (first) MP limit from club ``mpLimits`` / ``mp_limit``, or None if unlimited."""
    if mp_limits_raw is None:
        return None
    text = str(mp_limits_raw).strip()
    if not text:
        return None
    text = _CLUB_PREFIX_RE.sub("", text).strip()
    if not text:
        return None
    return _parse_int_token(text.split("/")[0].strip())


def tournament_top_mp_limit(mp_limit_raw: str | None) -> tuple[Optional[int], bool]:
    """Return (top_limit, is_nlm) for tournament ``mp_limit`` strings."""
    if mp_limit_raw is None:
        return (None, False)
    text = str(mp_limit_raw).strip()
    if not text or text.lower() == "none":
        return (None, False)
    is_nlm = text.upper().startswith("NLM")
    if "/" in text:
        parts = text.split("/")
        for part in reversed(parts):
            if part.upper() == "NLM":
                continue
            if part.upper().startswith("0-"):
                return (_parse_int_token(part[2:]), is_nlm)
            n = _parse_int_token(part)
            if n is not None:
                return (n, is_nlm)
        return (None, is_nlm)
    if text.upper() == "NLM":
        return (500, True)
    if text.upper().startswith("0-"):
        return (_parse_int_token(text[2:]), is_nlm)
    return (_parse_int_token(text), is_nlm)


def bucket_from_top_limit(top: Optional[int], *, is_nlm: bool = False) -> str:
    if top is None and not is_nlm:
        return BUCKET_OPEN
    if is_nlm and (top is None or top <= 500):
        return BUCKET_0_499_NLM
    if top is None:
        return BUCKET_OTHER
    if top <= 300:
        return BUCKET_0_299
    if top <= 500:
        return BUCKET_0_499_NLM
    if top <= 750:
        return BUCKET_0_749
    if top <= 1500:
        return BUCKET_0_1500
    return BUCKET_OTHER


def tournament_limit_from_name(event_name: str | None, field_mp: float | None = None) -> Optional[int]:
    """Top limit of a tournament event as its name tells it, or None for an open one.

    ``field_mp`` is the 90% point of the players' masterpoints. In limited events it stays below 1.1
    times the limit (98.5% of 10,278 sessions), so a stronger field shows that a number in the name is
    not the limit ("Open Pairs (0-6000, 6000+)") and that a word stands for a higher one.
    """
    name = (event_name or "").lower()
    numbers = [int((a or b).replace(",", "")) for a, b in _NAME_NUMBER_RE.findall(name)]
    if numbers:
        limits = [max(n + 1 if n % 10 == 9 else n for n in numbers)]     # 299er: up to 300
    else:
        lowest = next((limit for word, limit in _NAME_WORDS if word.search(name)), None)
        limits = [] if lowest is None else [limit for limit in _USUAL_LIMITS if limit >= lowest]
    return next((limit for limit in limits if (field_mp or 0) <= 1.1 * limit), None)


def club_strata_bucket(mp_limits_raw: str | None) -> str:
    return bucket_from_top_limit(club_top_mp_limit(mp_limits_raw))


def tournament_strata_bucket(mp_limit_raw: str | None, event_name: str | None = None, field_mp: float | None = None) -> str:
    """Group of a tournament session. ACBL's limit counts, also its "None" (open to everybody). Only where
    there is no limit at all the event's name decides: ACBL's public result pages, the source since
    August 2026, give none, and until 2026-12-25 every such event counted as open."""
    if not str(mp_limit_raw or "").strip():
        return bucket_from_top_limit(tournament_limit_from_name(event_name, field_mp))
    top, is_nlm = tournament_top_mp_limit(mp_limit_raw)
    return bucket_from_top_limit(top, is_nlm=is_nlm)
