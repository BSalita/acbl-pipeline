"""The columns of the session tables and built postmortems that the results service returns.

Everything here is a list of what stays, so a field that ACBL adds later stays out until
someone puts it on a list. Two views use the lists:

* session_view(): the tables made from a session's own files (JSON or normalized parquet).
  A caller that needs every ACBL field asks for them with the header X-ACBL-Full-Tables: 1.
* postmortem_view(): a postmortem the service builds itself. It keeps the computed columns
  and the game's facts, which is what the historical postmortem files have as well.
"""

from __future__ import annotations

from typing import Dict, List

import polars as pl

_HANDS = [f"{seat}_{suit}" for seat in ("north", "east", "south", "west")
          for suit in ("spades", "hearts", "diamonds", "clubs")]
_PAIR = [
    "section_id", "event_pair_type", "pair_type_id", "pair_number", "direction", "strat",
    "boards_played", "score", "percentage", "adjustment", "handicap", "raw_score", "is_eligible",
]
_EVENT = [
    "club_tournament_id", "organization", "club_name", "club_id_number", "type", "rating",
    "number_of_sessions", "start_date", "end_date", "board_scoring_method", "match_scoring_method",
    "stratification_type", "winner_type", "club_class", "club_session", "number_of_restrictions",
    "mpLimits", "top_override", "acbl_handicap_type", "acbl_board_top", "tb_count", "hasOverallStrats",
    "hasSectionStrats", "hashandicapScore", "resultExists", "olExists", "contractExists", "hasPbn",
    "maxBoardsCount", "is_virtual_game", "virtualGameType", "bboGameType",
]
_CLUB = ["unit_no", "district_no"]
_SESSION = [
    "event_id", "number", "number_of_sections", "hand_record_id", "cross_section_scoring",
    "club_session_id", "game_date", "has_hand_record",
]
_SECTION = ["session_id", "boards_per_round", "number_of_rounds", "overallrankCount", "sectionrankCount",
            "hashandicapScore"]
_BOARD = ["section_id", "board_number", "resultExists", "olExists", "contractExists"]
_RESULT = [
    "board_id", "round_number", "table_number", "ns_pair", "ew_pair", "ns_score", "ew_score",
    "contract", "declarer", "ns_match_points", "ew_match_points", "opening_lead", "result", "tricks_taken",
]
_HAND_RECORD = [
    "board", *_HANDS, "board_record_hash", "board_record_string", "hand_record_set_id", "dealer",
    "vulnerability", "double_dummy_ns", "double_dummy_ew", "par", "auction",
    *(f"points.{seat}" for seat in "NESW"),
]
_PLAYER = ["pair_summary_id", "id_number", "name", "city", "state", "mp_total"]

SESSION_COLUMNS: Dict[str, List[str]] = {
    "event": ["id", "name", *_EVENT],
    "club": ["id", "name", *_CLUB],
    "sessions": ["id", *_SESSION],
    "sections": ["id", "name", *_SECTION],
    "boards": ["id", *_BOARD],
    "board_results": ["id", *_RESULT],
    "pair_summaries": ["id", *_PAIR],
    "strat_place": ["id", "pair_summary_id", "strat_number", "rank", "type"],
    "players": ["id", *_PLAYER],
    "standings": [
        "pair_summary_id", *_PAIR,
        *(f"{name}_{n}" for name in ("player_number", "player_name", "mp_total", "city", "state") for n in (1, 2)),
    ],
    "hand_records": ["id", *_HAND_RECORD],
    "strats": ["id", "event_id", "number", "label", "limit"],
    "stratValues": ["1", "2", "3"],
    "game_type": ["id", "type_code", "type_name", "level", "rating"],
}

# The computed columns of a postmortem start with a capital letter. Every other name comes from
# ACBL's own fields (or is one of the few computed names below), with a suffix for the pair or seat.
_POSTMORTEM_LOWER = {
    *_EVENT, *_CLUB, *_SESSION, *_SECTION, *_BOARD, *_RESULT, *_HAND_RECORD,
    "_api_cache_version", "name", "event_name", "event_type", "event_club_name", "tournament_name",
    "section_name", "movement_type", "scoring_type", "section_results", "group_id", "iVul", "sBoard",
    "game_time", "game_type", "mp_limit", "mp_color", "mp_rating", "session_count", "session_number",
    "start_time", "scores_l", "board_result_id", "board_result_id_ns", "board_result_id_ew",
    "ns_pair_summary_id", "ew_pair_summary_id",
    *(f"{name}_{pair}" for name in (*_PAIR, "pair_summary_id", "strat_place", "session_scores")
      for pair in ("NS", "EW", "ns", "ew")),
    *(f"{name}_{seat}" for name in ("opponent_pair_name", "city", "state", "mp_total") for seat in "nesw"),
}


def session_view(tables: Dict[str, pl.DataFrame]) -> Dict[str, pl.DataFrame]:
    """The listed tables with their listed columns. Columns that hold nested records stay out."""
    view = {}
    for name, frame in tables.items():
        listed = set(SESSION_COLUMNS.get(name, ()))
        keep = [column for column, dtype in frame.schema.items() if column in listed and not dtype.is_nested()]
        if keep:
            view[name] = frame.select(keep)
    return view


def postmortem_view(frame: pl.DataFrame) -> pl.DataFrame:
    """The computed columns and the game's facts; the same frame when there is nothing to leave out."""
    drop = [name for name in frame.columns if not name[:1].isupper() and name not in _POSTMORTEM_LOWER]
    return frame.drop(drop) if drop else frame
