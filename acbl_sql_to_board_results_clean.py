#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
acbl_club_results_sql_to_board_results_clean.py

Takes 6m/5m (tournament is slower due to enriching with club MasterPoints) for 185m->134m/24m->22m by 44/44 columns. filesize 3.4GB/584MB. Requires 100GB RAM.

Performs following steps:
    1) Read sqlite db into dataframes.
    2) Clean data.
    3) Avoids creating new columns other than renames.
    4) Create a single dataframe suitable for board/player analysis.
    5) If tournament, enrich with club MasterPoints as of the session date
       (last club game strictly before it; null when there is none).
    6) Write dataframe to disk using parquet (fastest).

Requirements:
    pip install adbc-driver-sqlite pyarrow

Previous steps:
    acbl_club_results_download_to_json.ipynb
    acbl_club_results_json_to_sql.ipynb creates sqlite:///acbl_club_results.sqlite

Next steps:
    acbl_club_results_board_results_augment_step1.ipynb
    acbl_club_results_board_results_dicts.ipynb -- might be obsolete?
    acbl_club_results_board_results_augment_step2.ipynb
    acbl_elo_ratings_create.ipynb
    acbl_club_model_data.ipynb
    acbl_predict_torch.ipynb

TODO:
    - Only process PAIRS?
    - Enable del to minimize memory usage?
    - Why is tricks_taken erroring out? Must have a str cell.
"""

import polars as pl
import pathlib
import time
import sys

from acbl_sqlite_read import read_parquet_query

_SRC_DIR = pathlib.Path(__file__).resolve().parent.parent
_MLBRIDGE = _SRC_DIR / 'mlBridge'
if not _MLBRIDGE.is_dir():
    raise FileNotFoundError(f'mlBridge not found at {_MLBRIDGE}')
for _p in (_SRC_DIR, _MLBRIDGE):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.append(_s)
import mlBridge.mlBridgeLib as mlBridgeLib

# override pandas display options
mlBridgeLib.pd_options_display()

rootPath = pathlib.Path('e:/bridge/data')
acblPath = rootPath.joinpath('acbl')

# A clean pair id list is null or a JSON array of numbers. Some tournament
# rows are truncated mid-name, e.g. [1590227,Al Ober], and json_decode aborts
# the whole column on the first one.
_PAIR_ID_CLEAN = r'^(?i)\s*(?:null|\[(?:\s*"?[0-9]+"?(?:\s*,\s*"?[0-9]+"?)*)?\s*\])\s*$'
_PAIR_ID_TOKEN = r'#[0-9]+|[0-9]+'


def pair_id_list(column: str) -> pl.Expr:
    """Player-number tokens from a pair id column. Names and broken JSON are skipped.

    0 means the player has no ACBL number; it becomes null so it keeps its seat but is not an id.
    """
    return pl.col(column).str.extract_all(_PAIR_ID_TOKEN).list.eval(
        pl.when(pl.element().str.contains(r"^0+$"))
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.element())
    ).alias(column)


# Tournament percentages come from ACBL and include a 9.99 sentinel and sessions
# scored against the wrong top. Club percentages are MP / MP_Top, where MP_Top
# (tables - 1) can be below ACBL's factored matchpoints.
def drop_out_of_range_pct(df: pl.DataFrame, label: str) -> pl.DataFrame:
    """Drop rows whose Pct_NS or Pct_EW is outside [0, 1]. Nulls are kept."""
    out_of_range = pl.any_horizontal(
        [pl.col(c).is_not_null() & ~pl.col(c).is_between(0, 1) for c in ("Pct_NS", "Pct_EW")]
    )
    kept = df.filter(~out_of_range)
    print(f"{label}: dropped {df.height - kept.height:,} rows with Pct_NS or Pct_EW outside [0,1]")
    return kept


# ACBL's mark behind a player's name, see club_players_by_seat.
_SWAP_MARK = r'\s*\(swap names\)\s*$'


def club_players_by_seat(players: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(N-S lookup, E-W lookup): pair_summary_id -> number, name and masterpoints of both partners.

    ACBL numbers the two players of a pair in seat order: the lower player_id sits North or East.
    The order of the rows does not say it, because 1b's merge may return them in any order. Until
    2026-12-25 the rows were taken as they came: half of the club pairs had their seats exchanged,
    other pairs in every run, and with the seats the declarer and the opening leader.

    ACBL's pages before 10 January 2023 list some pairs the other way round. ACBL marks exactly
    those, with '(swap names)' behind the name of the player who sits North or East (4,180,686 of
    19.9 million pairs). So the mark must stand on the lower player_id of its pair. The step says
    how many don't, and takes the mark off the names.
    """
    players = players.sort('player_id')
    marked = pl.col('player_name').str.contains(_SWAP_MARK).fill_null(False)
    lower_id = pl.col('pair_summary_id').is_first_distinct()
    marks, wrong = players.select(marked.sum().alias('marks'), (marked & ~lower_id).sum().alias('wrong')).row(0)
    print(f"Players marked '(swap names)' by ACBL: {marks:,}; {wrong:,} of them not on the lower player_id of their pair")
    if wrong:
        print(f"WARNING: seats and ACBL's mark disagree for {wrong:,} pairs, see club_players_by_seat")
    players = players.with_columns(pl.col('player_name').str.replace(_SWAP_MARK, ''))

    def seat(keep: str, letter: str) -> pl.DataFrame:
        return players.unique(subset=['pair_summary_id'], keep=keep).select(
            'pair_summary_id',
            *[pl.col(c).alias(f'{c}_{letter}') for c in ('player_number', 'player_name', 'mp_total')],
        )

    return (
        seat('first', 'n').join(seat('last', 's'), on='pair_summary_id'),
        seat('first', 'e').join(seat('last', 'w'), on='pair_summary_id'),
    )


def superseded_club_games(tables: dict[str, pl.DataFrame]) -> pl.Series:
    """Session ids of the club games that the club sent to ACBL again later, corrected.

    ACBL gives a corrected game a new number and lists the old one no more, but the old one stays in our
    data, and until 2026-12-25 both counted. Two games of one club and day are versions of the same game
    when the tables they have in common (section, board and both pair numbers) are at least half of the
    smaller one, and at least 80% of these have the same contract and score. The same pairs prove
    nothing: a second session of the day often has the same field. One or two equal tables don't either.
    A game goes when its later versions hold at least 80% of its tables. A version without deals replaces
    none that has them, because step 3b drops games without deals.
    """
    day = pl.col('game_date').str.slice(0, 10).alias('day')
    games = (
        tables['sessions'].join(tables['events'], on='event_id')
        .select('session_id', 'club_id_number', day, pl.col('hand_record_id').str.contains(r'^\d+$').fill_null(False).alias('deals'))
        .drop_nulls().filter(pl.len().over('club_id_number', 'day') > 1)
    )
    boards = tables['boards'].join(tables['sections'].join(games, on='session_id'), on='section_id')
    results = tables['board_results'].join(boards, on='board_id').select(
        'session_id',
        pl.struct('club_id_number', 'day', 'section_name', 'board_number', 'ns_pair', 'ew_pair').hash(1).alias('table'),
        pl.struct(pl.col('contract').str.replace_all(' ', ''), 'ns_score').hash(1).alias('result'),
    )
    del boards
    games = games.join(results.group_by('session_id').agg(pl.col('table').n_unique().alias('tables')), on='session_id')
    common = results.join(results, on='table', suffix='_later').filter(pl.col('session_id') < pl.col('session_id_later'))
    versions = (
        common.group_by('session_id', 'session_id_later')
        .agg(pl.col('table').n_unique().alias('common'), (pl.col('result') == pl.col('result_later')).mean().alias('same'))
        .join(games, on='session_id')
        .join(games, left_on='session_id_later', right_on='session_id', suffix='_later')
        .filter((pl.col('same') >= 0.8) & (pl.col('common') * 2 >= pl.min_horizontal('tables', 'tables_later')) & (pl.col('deals_later') | ~pl.col('deals')))
    )
    held = common.join(versions, on=['session_id', 'session_id_later'], how='semi').group_by('session_id').agg(pl.col('table').n_unique().alias('held'))
    return held.join(games, on='session_id').filter(pl.col('held') >= 0.8 * pl.col('tables'))['session_id'].sort()


def clear_one_winner_directions(pair_summaries: pl.DataFrame, results: pl.DataFrame, one_ranking: pl.Series) -> pl.DataFrame:
    """pair_summaries without the direction in the sections of one-winner games.

    Many one-winner (Howell) games give their pairs a direction all the same. It says nothing there: a
    pair sits N-S on some boards and E-W on others. Two signs together show such a section: ACBL ranks
    all its pairs in one list (one_ranking: section_ids with winner_type 1), and a pair sits on the
    other side than its direction says, under a number that no pair of that side has. Alone each sign
    would take published two-winner games out: 226 sections have winner_type 1, and in 186 others a
    round was played with the sides switched.
    """
    key = ['section_id', 'pair_number']
    candidate = pl.col('section_id').is_in(one_ranking.implode())
    named = pair_summaries.filter(candidate & pl.col('direction').is_not_null()).select(*key, 'direction').unique()
    results = results.select('section_id', 'ns_pair', 'ew_pair').filter(candidate)
    changes = []
    for side, column in (('NS', 'ns_pair'), ('EW', 'ew_pair')):
        seated = results.select('section_id', pl.col(column).alias('pair_number')).unique()
        changes.append(
            seated.join(named, on=key, how='semi').join(named.filter(pl.col('direction') == side), on=key, how='anti')['section_id']
        )
    sections = pl.concat(changes).unique()
    print(f"One-winner sections whose pairs have a direction: {len(sections):,}")
    one_winner = pl.col('section_id').is_in(sections.implode())
    return pair_summaries.with_columns(pl.when(~one_winner).then(pl.col('direction')).alias('direction'))


def pair_summary_seats(pair_summaries: pl.DataFrame, players: pl.DataFrame, one_winner: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(N-S lookup, E-W lookup): section_id, pair_number -> pair_summary_id.

    The pairs of a one-winner (Howell) game have no direction (see clear_one_winner_directions): a
    pair sits N-S on some boards and E-W on others, and its number alone identifies it. By default
    these pairs are in neither lookup, so their games are left out: the postmortem reports, pair Elo
    and the rankings per direction are written for two-winner games (user's decision, 2026-12-23).

    With one_winner such a pair is in both lookups. Still left out are sections that repeat a pair
    number (397 of 457,759 on 2026-12-23: the number does not say which pair sat there) and
    entries that are not two players (individual games have one player per entry). Each key is
    unique in each lookup, as attach_pair_summary_ids requires.
    """
    key = ['section_id', 'pair_number']
    undirected = pair_summaries.filter(pl.col('direction').is_null())
    either = undirected.clear()
    if one_winner:
        two_players = players.group_by('pair_summary_id').len().filter(pl.col('len') == 2)
        either = (
            undirected.filter(pl.struct(key).is_unique().all().over('section_id'))
            .join(two_players, on='pair_summary_id', how='semi')
        )
    kept = either['section_id'].n_unique()
    print(f"One-winner sections: {kept:,} kept, {undirected['section_id'].n_unique() - kept:,} left out")
    ns, ew = (
        pl.concat([pair_summaries.filter(pl.col('direction') == direction), either]).select(*key, 'pair_summary_id')
        for direction in ('NS', 'EW')
    )
    return ns, ew


def attach_pair_summary_ids(brs_df: pl.DataFrame, ns: pl.DataFrame, ew: pl.DataFrame) -> pl.DataFrame:
    """Add ns_pair_summary_id and ew_pair_summary_id, and keep the rows where both pairs are known.

    The ids are looked up on two narrow frames and added by row position, so a lookup must give
    exactly one row per result, in order: validate stops the run if a key repeats.
    """
    def ids(pair_col: str, lookup: pl.DataFrame) -> pl.Series:
        return brs_df.select('section_id', pair_col).join(
            lookup, left_on=['section_id', pair_col], right_on=['section_id', 'pair_number'],
            how='left', validate='m:1', maintain_order='left',
        )['pair_summary_id']

    out = brs_df.with_columns(
        ids('ns_pair', ns).alias('ns_pair_summary_id'),
        ids('ew_pair', ew).alias('ew_pair_summary_id'),
    )
    # A pair cannot play against itself (48 results of one-winner games on 2026-12-23).
    return out.filter(pl.col('ns_pair_summary_id') != pl.col('ew_pair_summary_id'))


def get_club_schemas():
    """Return SQL selects and schemas for club data."""
    sql_selects_d = {
        # mpLimits aliased to mp_limit so club/tournament Elo share one strata column.
        'events':'SELECT id AS event_id, club_id_number, type AS event_type, board_scoring_method, tb_count, club_session, club_class, is_virtual_game, virtualGameType, mpLimits AS mp_limit FROM events',
        'board_results':'SELECT id AS board_result_id, board_id, round_number, table_number, CAST(ns_pair AS INTEGER) AS ns_pair, CAST(ew_pair AS INTEGER) AS ew_pair, ns_score, ew_score, contract, declarer, ew_match_points, ns_match_points, opening_lead, result, tricks_taken FROM board_results',
        'boards':'SELECT id AS board_id, section_id, board_number FROM boards',
        'pair_summaries':'SELECT id AS pair_summary_id, section_id, CAST(pair_number AS INTEGER) AS pair_number, direction FROM pair_summaries',
        'players':'SELECT id AS player_id, pair_summary_id, NULLIF(CAST(id_number AS INTEGER), 0) AS player_number, name AS player_name, CAST(mp_total AS REAL) AS mp_total FROM players',
        'sessions':'SELECT id AS session_id, event_id, hand_record_id, game_date FROM sessions',
        'sections':'SELECT id AS section_id, session_id, name AS section_name FROM sections'
    }
    
    schema_d = {
        'events':
        {
            'event_id': pl.Int64,
            #'created_at': pl.Datetime,
            #'updated_at': pl.Datetime,
            'club_id_number': pl.Int64,
            'event_type': pl.String,
            'board_scoring_method': pl.String,
            'tb_count': pl.Float32,
            'club_session': pl.String,
            'club_class': pl.UInt8,
            'is_virtual_game': pl.Boolean,
            'virtualGameType': pl.UInt8,
            'mp_limit': pl.String,
        },
        'board_results':
        {
            'board_result_id': pl.Int64,
            #'created_at': pl.Datetime,
            #'updated_at': pl.Datetime,
            'board_id': pl.Int64, # aka hand_record_id
            'round_number': pl.String,
            'table_number': pl.String,
            'ns_pair': pl.UInt16,
            'ew_pair': pl.UInt16,
            'ns_score': pl.String,
            'ew_score': pl.String,
            'contract': pl.String,
            'declarer': pl.String,
            'ew_match_points': pl.Float32,
            'ns_match_points': pl.Float32,
            'opening_lead': pl.String,
            'result': pl.String,
            'tricks_taken': pl.String,
            #'board_results_add_ons': pl.Int64,
            #'board_results_addons': pl.Int64,
        },
        'boards':
        {
            'board_id': pl.Int64, # aka hand_record_id
            #'created_at': pl.Datetime,
            #'updated_at': pl.Datetime,
            'section_id': pl.Int64,
            'board_number': pl.UInt8,
        },
        'pair_summaries':
        {
            'pair_summary_id': pl.Int64,
            #'created_at': pl.Datetime,
            #'updated_at': pl.Datetime,
            'section_id': pl.Int64,
            'pair_number': pl.UInt8,
            'direction': pl.String,
        },
        'players':
        {
            'player_id': pl.Int64,
            #'created_at': pl.Datetime,
            #'updated_at': pl.Datetime,
            'pair_summary_id': pl.Int64,
            'player_number': pl.String,
            'player_name': pl.String,
            'mp_total': pl.Float32,
        },
        'sessions':
        {
            'session_id': pl.Int64,
            #'created_at': pl.Datetime,
            #'updated_at': pl.Datetime,
            'event_id': pl.Int64,
            'hand_record_id': pl.String,
            'game_date': pl.String,
        },
        'sections':
        {
            'section_id': pl.Int64,
            #'created_at': pl.Datetime,
            #'updated_at': pl.Datetime,
            'session_id': pl.Int64,
            'section_name': pl.String,
        },
    }
    
    return sql_selects_d, schema_d


def get_tournament_schemas():
    """Return SQL selects and schemas for tournament data."""
    sql_selects_d = {
        'event':'SELECT id as event_id, name as event_name, start_date AS game_date, start_time AS game_time, game_type, event_type, mp_limit, mp_color, mp_rating, session_count FROM event',
        'board_results':'SELECT id AS board_result_id, session AS session_id, board_number, orientation, contract, declarer, score, match_points, percentage, pair_number, pair_acbl, pair_names, opponent_pair_number, opponent_pair_names FROM board_results',
        'sections': 'SELECT id AS section_id, session_id, section_label AS section_name, movement_type, scoring_type FROM sections',
    }
    
    schema_d = {
        'board_results':
        {
            "board_result_id": pl.String,
            "session_id": pl.String,
            "board_number": pl.UInt8,
            "orientation": pl.String,
            "contract": pl.String,
            "declarer": pl.String,
            "score": pl.String,
            "match_points": pl.Float32,
            "percentage": pl.Float32,
            "pair_number": pl.Int32,
            "pair_acbl": pl.String,
            "pair_names": pl.String,
            "opponent_pair_number": pl.Int32,
            "opponent_pair_names": pl.String,
        },
        'event':
        {
            'event_id': pl.String,
            'event_name': pl.String,
            'game_date': pl.String,
            'game_time': pl.String,
            'game_type': pl.String,
            'event_type': pl.String,
            'mp_limit': pl.String,
            'mp_color': pl.String,
            'mp_rating': pl.String,
            'session_count': pl.UInt8,
        },
        'sections':
        {
            'section_id': pl.String,
            'session_id': pl.String,
            'section_name': pl.String,
            'movement_type': pl.String,
            'scoring_type': pl.String,
        },
    }
    
    return sql_selects_d, schema_d


def club_board_results_clean(one_winner: bool = False):
    """Process club board results.

    one_winner=True also keeps one-winner (Howell) games, and adds a one_winner column that marks
    them so later steps can leave them out. Off, the output is what it was before the option.
    """
    print("Processing club board results...")
    
    sql_selects_d, schema_d = get_club_schemas()

    # Read 1b's parquet tables, not acbl_club_results.sqlite (1b now runs
    # with --skip-sqlite). Same SQL and casts; acbl_compare_sqlite_vs_parquet.py
    # showed identical results for every query on 2026-10-24.
    parquet_dir = acblPath.joinpath('club_results_parquet').as_posix()
    print(f"Reading club tables from: {parquet_dir}")

    dfs_adbc = {}
    for table, schema in schema_d.items():
        print(f"Reading table: {table}")
        dfs_adbc[table] = read_parquet_query(parquet_dir, sql_selects_d[table], schema)
    print(f"Tables read: {list(dfs_adbc.keys())}")
    
    print("Looking for corrected games...")
    superseded = superseded_club_games(dfs_adbc)
    superseded_sections = dfs_adbc['sections'].filter(pl.col('session_id').is_in(superseded.implode()))['section_id']
    # The results service lists the games from ACBL's tables: this tells it which of them are left out here.
    superseded_games = dfs_adbc['sessions'].filter(pl.col('session_id').is_in(superseded.implode())).select('event_id', 'session_id')

    # takes 1m30s/1m
    board_results = dfs_adbc['board_results']
    boards = dfs_adbc['boards']
    brs_df = board_results.join(boards, on='board_id', how='left')
    del board_results, boards
    one_ranking = read_parquet_query(
        parquet_dir,
        "SELECT sections.id AS section_id FROM sections JOIN sessions ON sessions.id = sections.session_id "
        "JOIN events ON events.id = sessions.event_id WHERE events.winner_type = '1'",
        {'section_id': pl.Int64},
    )['section_id']
    dfs_adbc['pair_summaries'] = clear_one_winner_directions(dfs_adbc['pair_summaries'], brs_df, one_ranking)
    
    print("Cleaning declarer and scores...")
    outdated = pl.col('section_id').is_in(superseded_sections.implode()).fill_null(False)
    print(f"Outdated versions of corrected games left out: {len(superseded):,} games, {brs_df.select(outdated.sum()).item():,} results")
    brs_df = brs_df.filter((pl.col('declarer').is_null() | pl.col('declarer').is_in(['N','E','S','W'])) & ~outdated)
    brs_df = brs_df.with_columns(
        pl.when(pl.col('ns_score') == 'PASS').then(pl.lit('0')).otherwise(pl.col('ns_score')).cast(pl.Int16, strict=False).alias('ns_score'),
        pl.when(pl.col('ew_score') == 'PASS').then(pl.lit('0')).otherwise(pl.col('ew_score')).cast(pl.Int16, strict=False).alias('ew_score')
    )
    
    sections = dfs_adbc['sections']
    br_b_sections_df = brs_df.join(sections, on='section_id', how='left')
    del brs_df, sections
    print(f"After sections join: {br_b_sections_df.shape}")
    
    # Process players
    print("Processing players...")
    players_ns, players_ew = club_players_by_seat(dfs_adbc['players'])
    
    # Join sessions
    print("Joining sessions...")
    sessions = dfs_adbc['sessions']
    br_b_sections_sessions_df = br_b_sections_df.join(sessions, on='session_id', how='left')
    del br_b_sections_df, sessions
    
    # Join events
    print("Joining events...")
    events = dfs_adbc['events']
    br_b_sections_sessions_events_df = br_b_sections_sessions_df.join(events, on='event_id', how='left')
    del br_b_sections_sessions_df, events
    
    # Join pair summaries
    print("Joining pair summaries...")
    pair_summaries = dfs_adbc['pair_summaries']
    
    br_b_sections_sessions_events_df = attach_pair_summary_ids(
        br_b_sections_sessions_events_df, *pair_summary_seats(pair_summaries, dfs_adbc['players'], one_winner)
    )
    if one_winner:
        undirected = pair_summaries.filter(pl.col('direction').is_null())['section_id'].unique()
        br_b_sections_sessions_events_df = br_b_sections_sessions_events_df.with_columns(
            pl.col('section_id').is_in(undirected.implode()).alias('one_winner')
        )
    print(f"After dropping results without two known pairs: {br_b_sections_sessions_events_df.shape}")

    del pair_summaries

    # Join player data
    print("Joining player data...")
    psid_ns = br_b_sections_sessions_events_df[['ns_pair_summary_id']].join(
        players_ns, 
        left_on='ns_pair_summary_id', 
        right_on='pair_summary_id', 
        how='left', validate='m:1', maintain_order='left'
    )
    psid_ew = br_b_sections_sessions_events_df[['ew_pair_summary_id']].join(
        players_ew, 
        left_on='ew_pair_summary_id', 
        right_on='pair_summary_id', 
        how='left', validate='m:1', maintain_order='left'
    )
    
    psid_ns = psid_ns.drop(['ns_pair_summary_id'])
    psid_ew = psid_ew.drop(['ew_pair_summary_id'])
    
    br_b_sections_sessions_events_df = pl.concat(
        [br_b_sections_sessions_events_df, psid_ns, psid_ew], 
        how='horizontal'
    )
    
    del players_ns, players_ew, psid_ns, psid_ew
    
    # Final cleanup
    print("Final cleanup and renaming...")
    brs_df = br_b_sections_sessions_events_df
    brs_df = brs_df.filter(pl.col('game_date').ge('2019-01-01'))
    brs_df = brs_df.rename({
        'game_date': 'Date',
        'board_number': 'Board',
        'round_number': 'Round',
        'contract': 'Contract',
        'declarer': 'Declarer_Direction',
        'ns_score': 'Score_NS',
        'ew_score': 'Score_EW',
        'ns_match_points': 'MP_NS',
        'ew_match_points': 'MP_EW',
        'ns_pair': 'Pair_Number_NS',
        'ew_pair': 'Pair_Number_EW',
        'player_number_n': 'Player_ID_N',
        'player_number_s': 'Player_ID_S',
        'player_number_e': 'Player_ID_E',
        'player_number_w': 'Player_ID_W',
        'player_name_n': 'Player_Name_N',
        'player_name_s': 'Player_Name_S',
        'player_name_e': 'Player_Name_E',
        'player_name_w': 'Player_Name_W',
        'mp_total_n': 'MasterPoints_N',
        'mp_total_s': 'MasterPoints_S',
        'mp_total_e': 'MasterPoints_E',
        'mp_total_w': 'MasterPoints_W',
    })

    acbl_board_results_filename = f'acbl_club_board_results_cleaned.parquet'
    acbl_board_results_file = acblPath.joinpath(acbl_board_results_filename)
    brs_df.write_parquet(acbl_board_results_file)
    # In one piece, and only now: a run that stops halfway leaves the list that fits the results it leaves.
    superseded_file = acblPath.joinpath('acbl_club_superseded_games.parquet')
    superseded_games.write_parquet(superseded_file.with_suffix('.tmp'))
    superseded_file.with_suffix('.tmp').replace(superseded_file)
    print(f"Saved {acbl_board_results_filename}: shape:{brs_df.shape}, size:{acbl_board_results_file.stat().st_size}")
    
    return brs_df


def _as_date(df: pl.DataFrame, col: str) -> pl.Expr:
    """`col` as pl.Date; club dates are text such as '2020-02-19 00:00:00'."""
    dt = df.schema[col]
    if dt == pl.String:
        return pl.col(col).str.slice(0, 10).str.to_date("%Y-%m-%d")
    return pl.col(col).cast(pl.Date)


def read_club_masterpoints(parquet_dir: str) -> pl.DataFrame:
    """Player_ID, MasterPoints and Date of the players of every club game, for add_club_masterpoints_as_of.

    Read from ACBL's tables and not from the cleaned results, so a game that the club half leaves out
    still says what its players had that day. Until 2026-12-25 the cleaned results were read; their
    games are the ones that give each pair a direction, and those are taken here, too.
    """
    return read_parquet_query(
        parquet_dir,
        "SELECT CAST(id_number AS INTEGER) AS Player_ID, CAST(mp_total AS REAL) AS MasterPoints, game_date AS Date "
        "FROM players JOIN pair_summaries ON pair_summaries.id = players.pair_summary_id "
        "JOIN sections ON sections.id = pair_summaries.section_id JOIN sessions ON sessions.id = sections.session_id "
        "WHERE pair_summaries.direction IS NOT NULL",
        {'Player_ID': pl.Int32, 'MasterPoints': pl.Float32, 'Date': pl.String},
    ).filter(pl.col('Player_ID') != 0)


def add_club_masterpoints_as_of(brs_df: pl.DataFrame, club_players: pl.DataFrame) -> pl.DataFrame:
    """Add MasterPoints_{N,E,S,W} to tournament rows from club results.

    `club_players` has Player_ID, MasterPoints and Date, one row per club seat.
    A seat gets the player's club MasterPoints from their last club game
    strictly before the tournament row's Date (the highest value when they
    played more than one club game that day), or null when there is none.
    Row order and every other column of `brs_df` are unchanged.
    """
    club = (
        club_players
        .select(
            # Club ids are integers. Tournament ids stay strings because a
            # few are temporary numbers such as #155.
            pl.col("Player_ID").cast(pl.String),
            pl.col("MasterPoints"),
            _as_date(club_players, "Date").alias("_mp_date"),
        )
        .drop_nulls()
        .group_by("Player_ID", "_mp_date")
        .agg(pl.col("MasterPoints").max())
        .sort("_mp_date")
    )
    out = brs_df.with_row_index("_mp_row").with_columns(_as_date(brs_df, "Date").alias("_mp_date"))
    for pos in "NESW":
        pid = f"Player_ID_{pos}"
        if pid not in out.columns:
            continue
        looked_up = (
            out.select("_mp_row", "_mp_date", pl.col(pid).cast(pl.String).alias("Player_ID"))
            .sort("_mp_date")
            .join_asof(club, on="_mp_date", by="Player_ID", strategy="backward",
                       allow_exact_matches=False, check_sortedness=False)
            .select("_mp_row", pl.col("MasterPoints").alias(f"MasterPoints_{pos}"))
        )
        out = out.join(looked_up, on="_mp_row", how="left", maintain_order="left")
    if out.height != brs_df.height:
        raise RuntimeError(f"MasterPoints join changed the row count: {brs_df.height} -> {out.height}")
    return out.sort("_mp_row").drop("_mp_row", "_mp_date")


def one_row_per_result(joined: pl.DataFrame) -> pl.DataFrame:
    """Joined tournament results without the ones that stand in several rows.

    ACBL lists some results twice under two ids, and each copy fits both copies of the other side: rows
    that are equal in all but the ids are one result. Some pairs stand twice with different players, and
    the other side's one result fits both: it stays with the pair that it names, then with the one that
    has the opposite score. Two different results under the same pair numbers both stay.
    """
    ids = ['board_result_id', 'board_result_id_ew']
    told = ['_section', 'opponent_pair_number', 'opponent_pair_names']
    rows = joined.height
    joined = joined.unique(subset=[c for c in joined.columns if c not in ids + told], keep='first', maintain_order=True)
    equal = rows - joined.height

    several = joined.filter(pl.any_horizontal(pl.col(ids).is_duplicated()))
    score, score_ew = (pl.col(c).cast(pl.Int32, strict=False) for c in ('score', 'score_ew'))
    left = several.sort(
        (pl.col('opponent_pair_names') == pl.col('pair_names_ew')).fill_null(False),
        (score == -score_ew).fill_null(False),
        ((pl.col('percentage') + pl.col('percentage_ew') - 1).abs() < 0.01).fill_null(False),
        descending=True, maintain_order=True,
    )
    drop = several.select(ids)
    while left.height:      # one twin for each result; what is still free on both sides goes into the next round
        best = left.unique(subset=ids[0], keep='first', maintain_order=True).unique(subset=ids[1], keep='first', maintain_order=True)
        drop = drop.join(best, on=ids, how='anti')
        for column in ids:
            left = left.join(best, on=column, how='anti', maintain_order='left')
    print(f"Results in more than one row: {equal:,} equal rows and {drop.height:,} rows with another twin taken out")
    return joined.join(drop, on=ids, how='anti', maintain_order='left')


def join_tournament_sides(brs_df: pl.DataFrame) -> pl.DataFrame:
    """One row per result: the North-South line with its East-West twin (suffix '_ew').

    ACBL lists every result twice, once from each side, and each line names its opponents. The E-W line
    finds its N-S twin by the pair number and the names. But ACBL gets the opponents' names by splitting
    'first-second' at its hyphens, so a N-S pair with a hyphen in a name never fits: until 2026-12-25 no
    such pair had a single result. Lines that found no twin go by both pair numbers.
    The numbers alone would lose others, because in some sessions the opponents' number is -1.
    """
    brs_df = brs_df.with_columns(pl.col('board_result_id').str.split('-').list.slice(0, 4).list.join('-').alias('_section'))
    ns = brs_df.filter(pl.col('orientation') == 'N-S').drop('orientation')
    ew = brs_df.filter(pl.col('orientation') == 'E-W').drop('orientation')
    result = ['session_id', '_section', 'board_number', 'contract', 'declarer']

    named = ns.join(
        ew,
        left_on=[*result, 'pair_number', 'pair_names'],
        right_on=[*result, 'opponent_pair_number', 'opponent_pair_names'],
        how='inner',
        suffix='_ew',
    )
    ns = ns.join(named, on='board_result_id', how='anti')
    ew = ew.join(named, left_on='board_result_id', right_on='board_result_id_ew', how='anti')
    numbered = ns.join(
        ew,
        left_on=[*result, 'pair_number', 'opponent_pair_number'],
        right_on=[*result, 'opponent_pair_number', 'pair_number'],
        how='inner',
        suffix='_ew',
    ).with_columns(pl.col('opponent_pair_number').alias('pair_number_ew'))
    print(f"Results joined by the names: {named.height:,}, by the pair numbers: {numbered.height:,}; "
          f"without a twin: N-S {ns.height - numbered['board_result_id'].n_unique():,}, E-W {ew.height - numbered['board_result_id_ew'].n_unique():,}")
    joined = one_row_per_result(pl.concat([named, numbered.select(named.columns)]))
    return joined.drop('_section', 'opponent_pair_number', 'opponent_pair_names')


def one_winner_sides(brs_df: pl.DataFrame) -> pl.DataFrame:
    """ACBL's result lines, with the E-W side of one-winner (Howell) sections read from its web pages.

    The pages list every pair of such a section under N-S and mark the scores it made sitting E-W. The
    reader could not read these: it called the line N-S and left the score empty. So no result had an E-W
    line, and until 2026-12-25 all 484 of these sections were lost, among them every one-winner section
    since 2026-08-15. Where one of a result's two lines has a score and the other has none, the other is
    the E-W line. It gets the opposite score, with the star that ACBL's API puts there ("-420*").
    """
    empty = pl.col('score').is_null() & pl.col('contract').ne('')
    sessions = brs_df.filter(empty)['session_id'].unique()
    lines = (
        brs_df.with_row_index('_row')
        .filter(pl.col('session_id').is_in(sessions.implode()) & pl.col('orientation').eq('N-S'))
        .with_columns(
            pl.col('board_result_id').str.split('-').list.slice(0, 4).list.join('-').alias('_section'),
            pl.col('score').cast(pl.Int32, strict=False).alias('_ns_score'),
        )
    )
    result = ['_section', 'board_number', 'contract', 'declarer']
    scored = (
        lines.filter(pl.col('_ns_score').is_not_null())
        .group_by(*result, pl.col('opponent_pair_number').alias('pair_number'), pl.col('pair_number').alias('opponent_pair_number'))
        .agg(pl.col('_ns_score').first(), pl.col('_ns_score').n_unique().alias('_scores'))
        .filter(pl.col('_scores') == 1)
    )
    lines = lines.filter(empty).drop('_ns_score')
    ew = lines.join(scored, on=[*result, 'pair_number', 'opponent_pair_number'])
    print(f"One-winner sections from ACBL's pages: {ew.height:,} lines are E-W; {lines.height - ew.height:,} lines without a score stay out")
    return brs_df.with_columns(
        brs_df['orientation'].scatter(ew['_row'], 'E-W'),
        brs_df['score'].scatter(ew['_row'], (-ew['_ns_score']).cast(pl.String) + '*'),
    )


def drop_one_winner_sections(brs_df: pl.DataFrame) -> pl.DataFrame:
    """ACBL's result lines without one-winner (Howell) sections: those with a star behind E-W scores ("-420*").

    Lines from the web pages need one_winner_sides() first. By the star ACBL ranks all pairs of the section
    in one list, also where few of them change sides.
    """
    section = pl.col('board_result_id').str.split('-').list.slice(0, 4).list.join('-')
    starred = brs_df.filter(pl.col('score').str.ends_with('*')).select(section.unique()).to_series()
    kept = brs_df.filter(~section.is_in(starred.implode()))
    print(f"One-winner sections left out: {len(starred):,} sections, {brs_df.height - kept.height:,} lines")
    return kept


def drop_false_pass_outs(brs_df: pl.DataFrame) -> pl.DataFrame:
    """Joined tournament results without the ones that say PASS and are no passed-out boards.

    ACBL writes PASS for a board that was not played, too: no points for either side. Until 2026-12-25 this
    looked at N-S only and also dropped the pass-outs that were a zero for N-S (2,131). And ACBL's pages
    have PASS for adjusted results: 40, 50 or 60% to each side that don't add up to 100.
    """
    not_played = pl.all_horizontal(pl.col('match_points_ns', 'match_points_ew', 'percentage_ns', 'percentage_ew') == 0)
    percent = (pl.col('percentage_ns', 'percentage_ew') * 100).round().cast(pl.Int32, strict=False)
    adjusted = pl.all_horizontal(percent.is_in([40, 50, 60])) & (pl.sum_horizontal(percent) != 100)
    return brs_df.filter(~(pl.col('contract').eq('PASS') & (not_played | adjusted)))


def tournament_scores(brs_df: pl.DataFrame) -> pl.DataFrame:
    """score_ns and score_ew of the joined tournament results as numbers. A passed-out board scores 0.

    ACBL puts a star behind every E-W score of a one-winner (Howell) section ("-420*"). It tells the seat:
    this pair sits N-S on other boards. The result is an ordinary one, with the opposite N-S score. Until
    2026-12-25 all of these E-W scores were empty (996,255 published results). Two kinds still are: scores
    that are not the opposite of the N-S score, and adjusted results, whose percentages don't add up to 100.
    """
    def number(score: pl.Expr) -> pl.Expr:
        return pl.when(score == 'PASS').then(0).otherwise(score.cast(pl.Int16, strict=False))

    brs_df = brs_df.with_columns(
        pl.col('score_ew').str.ends_with('*').fill_null(False).alias('_starred'),
        number(pl.col('score_ns')).alias('score_ns'),
        number(pl.col('score_ew').str.strip_suffix('*')).alias('score_ew'),
    )
    ordinary = (pl.col('score_ew') == -pl.col('score_ns')) & ((pl.col('percentage_ns') + pl.col('percentage_ew') - 1).abs() < 0.001)
    left_empty = pl.col('_starred') & ~ordinary.fill_null(False)
    counts = brs_df.select(pl.col('_starred').sum(), left_empty.sum().alias('empty')).row(0)
    print(f"E-W scores with a star (one-winner sections): {counts[0] - counts[1]:,} read, {counts[1]:,} left empty")
    return brs_df.with_columns(pl.when(~left_empty).then(pl.col('score_ew')).alias('score_ew')).drop('_starred')


def tournament_board_results_clean(one_winner: bool = True):
    """Process tournament board results.

    one_winner=False leaves out one-winner (Howell) sections, as club_board_results_clean does. They have
    always been in, and a report shows a player who changed sides only the boards of one direction.
    """
    print("Processing tournament board results...")
    
    sql_selects_d, schema_d = get_tournament_schemas()
    
    # Read 1e's parquet tables, not acbl_tournament_results.sqlite (1e builds
    # SQLite only with --build-sqlite since 2026-10-24). Same SQL and casts;
    # check with acbl_compare_sqlite_vs_parquet.py --side tournament.
    parquet_dir = acblPath.joinpath('tournament_results_parquet').as_posix()
    print(f"Reading tournament tables from: {parquet_dir}")

    dfs_adbc = {}
    for table, schema in schema_d.items():
        print(f"Reading table: {table}")
        dfs_adbc[table] = read_parquet_query(parquet_dir, sql_selects_d[table], schema)
    print(f"Tables read: {list(dfs_adbc.keys())}")
    
    # Process board results
    print("Processing board results...")
    brs_df = dfs_adbc['board_results']

    brs_df = brs_df.with_columns(
        pl.when(pl.col('score').eq('PASS'))
        .then(pl.lit('PASS'))
        .otherwise(pl.col('contract'))
        .alias('contract'),
        (pl.col('percentage') / 100).cast(pl.Float32).alias('percentage'),
    )

    brs_df = one_winner_sides(brs_df)
    if not one_winner:
        brs_df = drop_one_winner_sections(brs_df)
    brs_df = join_tournament_sides(brs_df)

    for col in brs_df.columns:
        if col.endswith('_ew'):
            brs_df = brs_df.rename({col[:-3]: col.replace('_ew', '_ns')})
    
    brs_df = drop_false_pass_outs(brs_df)

    # Process columns
    print("Processing and cleaning columns...")
    for column in ("pair_acbl_ns", "pair_acbl_ew"):
        messy = brs_df.filter(
            pl.col(column).is_not_null() & ~pl.col(column).str.contains(_PAIR_ID_CLEAN)
        ).height
        print(f"Pair ids with non-numeric text in {column}: {messy}")
    brs_df = tournament_scores(brs_df).with_columns(
        pl.when(pl.col('declarer').is_null() | pl.col('declarer').eq('')).then(None).otherwise('declarer').replace_strict(mlBridgeLib.Direction_to_NESW_d, return_dtype=pl.Utf8).alias('declarer'),
        pl.concat_str([
            pl.col('session_id'),
            pl.lit('-'),
            pl.col('board_number').sub(1).cast(pl.String)
        ]).alias('hand_record_id'),
        pl.col('board_result_id_ns').str.split('-').list.slice(0, 4).list.join('-').alias('section_id'),
        pair_id_list("pair_acbl_ns"),
        pl.col("pair_names_ns")
            .str.replace_all(r'^\[|\]$', '')
            .str.replace_all(r'"', '')
            # remove '(swap names)' suffix that's in some player names. Doesn't seem to be any in tournament data.
            #.str.replace(r'\s*\(swap names\)\s*$', '', literal=False)
            .str.split(","),
        pair_id_list("pair_acbl_ew"),
        pl.col("pair_names_ew")
            .str.replace_all(r'^\[|\]$', '')
            .str.replace_all(r'"', '')
            # remove '(swap names)' suffix that's in some player names. Doesn't seem to be any in tournament data.
            #.str.replace(r'\s*\(swap names\)\s*$', '', literal=False)
            .str.split(","),
    )
    
    # Ensure pair lists have exactly 2 elements
    for c in ["pair_acbl_ns", "pair_acbl_ew", "pair_names_ns", "pair_names_ew"]:
        brs_df = brs_df.with_columns(
            pl.when(pl.col(c).list.len() == 0)
            .then(pl.lit([None, None]).cast(pl.List(pl.String)))
            .when(pl.col(c).list.len() == 1)
            .then(pl.concat_list([
                pl.col(c).cast(pl.List(pl.String)),
                pl.lit([None]).cast(pl.List(pl.String))
            ]))
            .otherwise(pl.col(c).cast(pl.List(pl.String)).list.slice(0, 2))
            .alias(c)
        )
    
    # Extract individual players
    brs_df = brs_df.with_columns(
        pl.col('pair_acbl_ns').list.get(0).alias('Player_ID_N'),
        pl.col('pair_acbl_ns').list.get(1).alias('Player_ID_S'),
        pl.col('pair_acbl_ew').list.get(0).alias('Player_ID_E'),
        pl.col('pair_acbl_ew').list.get(1).alias('Player_ID_W'),
        pl.col('pair_names_ns').list.get(0).alias('Player_Name_N'),
        pl.col('pair_names_ns').list.get(1).alias('Player_Name_S'),
        pl.col('pair_names_ew').list.get(0).alias('Player_Name_E'),
        pl.col('pair_names_ew').list.get(1).alias('Player_Name_W'),
    )
    
    # Join event data
    print("Joining event data...")
    event_df = dfs_adbc['event']
    brs_df = brs_df.with_columns(
        pl.col('session_id').str.split('-').list.slice(0, 2).list.join('-').alias('event_id')
    )
    brs_df = brs_df.join(event_df, on='event_id', how='inner')
    
    # Join sections
    print("Joining sections...")
    sections_df = dfs_adbc['sections']
    brs_df = brs_df.join(sections_df, on=['section_id', 'session_id'], how='inner')
    
    # Filter by date
    brs_df = brs_df.filter(pl.col('game_date').ge('2015-02-01'))
    
    # Rename columns
    brs_df = brs_df.rename({
        'game_date': 'Date',
        'board_number': 'Board',
        'contract': 'Contract',
        'declarer': 'Declarer_Direction',
        'score_ns': 'Score_NS',
        'score_ew': 'Score_EW',
        'match_points_ns': 'MP_NS',
        'match_points_ew': 'MP_EW',
        'percentage_ns': 'Pct_NS',
        'percentage_ew': 'Pct_EW',
        'pair_acbl_ns': 'Pair_IDs_NS',
        'pair_acbl_ew': 'Pair_IDs_EW',
        'pair_names_ns': 'Pair_Names_NS',
        'pair_names_ew': 'Pair_Names_EW',
        'pair_number_ns': 'Pair_Number_NS',
        'pair_number_ew': 'Pair_Number_EW',
    })
    brs_df = drop_out_of_range_pct(brs_df, "tournament")
    
    # Enrich tournament data with club's MasterPoints
    print("Enriching tournament data with club MasterPoints (takes 1 minute)...")
    club_players = read_club_masterpoints(acblPath.joinpath('club_results_parquet').as_posix())
    print(f"Loaded the masterpoints of {club_players.height:,} club seats")
    # Each seat gets the player's club total from the last club game
    # strictly before the tournament session's date. Until 2026-12-02
    # this took the player's latest club total, so a 2017 session
    # carried a 2026 value (leaked into 5c and the Elo start ratings).
    brs_df = add_club_masterpoints_as_of(brs_df, club_players)
    known = brs_df.select(pl.col("MasterPoints_N").is_not_null().mean()).item()
    print(f"MasterPoints enrichment complete (as of the session date; North known on {known:.1%} of rows)")
    
    # Save
    acbl_board_results_filename = f'acbl_tournament_board_results_cleaned.parquet'
    acbl_board_results_file = acblPath.joinpath(acbl_board_results_filename)
    brs_df.write_parquet(acbl_board_results_file)
    print(f"Saved {acbl_board_results_filename}: shape:{brs_df.shape}, size:{acbl_board_results_file.stat().st_size}")
    
    return brs_df


def _parse_club_tournament_args():
    import argparse
    parser = argparse.ArgumentParser(description="Clean ACBL board results from SQLite.")
    parser.add_argument("--club", action="store_true", help="Process club data only")
    parser.add_argument("--tournament", action="store_true", help="Process tournament data only")
    parser.add_argument("--one-winner", action="store_true",
                        help="Club: also keep one-winner (Howell) games, marked in a one_winner column. Off by "
                             "default: reports, pair Elo and rankings per direction do not handle them yet")
    parser.add_argument("--drop-one-winner-tournaments", action="store_true",
                        help="Tournament: leave out one-winner (Howell) sections. Off by default. Once it is used, "
                             "every later run needs it, too: a run without it brings them back")
    args = parser.parse_args()
    if not args.club and not args.tournament:
        return ["club", "tournament"], args
    modes = []
    if args.club:
        modes.append("club")
    if args.tournament:
        modes.append("tournament")
    return modes, args


if __name__ == "__main__":

    from mlBridge import print_started, print_ended
    program_start_time = print_started()

    modes, args = _parse_club_tournament_args()
    for club_or_tournament in modes:
        t = time.time()
        if club_or_tournament == "club":
            club_board_results_clean(args.one_winner)
        elif club_or_tournament == "tournament":
            # Takes the players' MasterPoints from club_results_parquet.
            tournament_board_results_clean(one_winner=not args.drop_one_winner_tournaments)
        else:
            raise ValueError(f"Invalid club_or_tournament: {club_or_tournament}")
        print(f"{club_or_tournament} board results clean elapsed time in seconds: {time.time()-t}")
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
        print("-" * 70, "\n")

    print_ended(program_start_time)

