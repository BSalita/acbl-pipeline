"""A player who sat in both directions of one tournament session gets no report.

A report describes one direction, so it showed only a part of such a player's boards. The
player gets one sentence with the result over all the boards instead; everybody else in the
session keeps the report, and the boards stay visible. Set REPORTS_FOR_BOTH_DIRECTIONS to True
to bring these reports back: it is the only switch.

Club games are not judged here: one with a single winner has no report for anybody.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterable, Optional, Sequence

REPORTS_FOR_BOTH_DIRECTIONS = False

# The value of "unavailable_reason" in an answer and in a list of sessions.
REASON = "both_directions"

# The reason alone, for lists of sessions.
LISTED = "No report for this game: the player sat both North-South and East-West, and a report covers only one direction."


def leaves_out(sides: Iterable[str]) -> bool:
    """Whether a player who sat in these directions (NS, EW) of one session gets no report on it."""
    return {"NS", "EW"} <= set(sides) and not REPORTS_FOR_BOTH_DIRECTIONS


def sentence(name: Optional[str], shares: Sequence[float], official: Any = None) -> str:
    """Why there is no report, and the result over all the boards: ACBL's own when it is known, otherwise the average.

    shares: the player's result on each board, from 0 to 1. official: ACBL's percentage for the session.
    """
    result = f"; the average over all {len(shares)} boards is {100 * sum(shares) / len(shares):.2f}%" if len(shares) else ""
    with contextlib.suppress(TypeError, ValueError):
        if float(official) > 0:
            result = f"; ACBL's official result over all the boards is {float(official):.2f}%"
    return (
        f"There is no report for this game because {name or 'the player'} sat both North-South and East-West, "
        f"and a report covers only one direction{result}."
    )
