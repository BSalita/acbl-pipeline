#!/usr/bin/env python3
"""Verify the October 2026 ACBL data fixes after an acbl_all.bat rebuild.

Checks:
    - Doubled contracts survive in club data (spaced contracts like '5 C x' lost the X).
    - The raw ACBL 'result' / 'tricks_taken' strings are gone; Result and Tricks agree.
    - Player id 0 (missing ACBL number) is stored as null, and Elo rates a null seat only
      under a club name identity (club seat with a name; 2026-12-03 unnumbered-partner fix).
    - Pair keys are null with an unknown member and ordered as strings.
    - A pair's session-start and session-end ratings are its own, and never missing
      (2026-11-15 fix in mlBridgeAugmentLib.compute_event_start_end_elo_columns).
    - Club partners sit where ACBL puts them: the lower row number North or East, as ACBL's mark
      '(swap names)' says too, and the same seats in every run (2026-12-25 fix in step 2b).

Usage:
    python acbl_verify_data_fixes.py [--data-dir e:/bridge/data/acbl] [--since 2026-10-21]

Exits 1 if any check fails. Reads only a few columns of each file (about two minutes).
"""

import argparse
import contextlib
import datetime
import io
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Callable

import polars as pl
from tqdm import tqdm

DOUBLED_SHARE_RANGE = (0.025, 0.08)  # ACBL tournament data runs about 4.2%.
# The club "Result present" limit counts contracts from this date on. ACBL gives no result
# for 3.2% of 2019 and 11.9% of 2020 club contracts (measured 2026-11-14), which put the
# step1 file at 1.63% over all years; from 2021 on it is 0.06%. A conversion that loses
# results would still show up in the later years.
RESULT_REQUIRED_FROM = datetime.date(2021, 1, 1)
SEATS = "NESW"


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def _scan(path: pathlib.Path) -> pl.LazyFrame:
    return pl.scan_parquet(path)


def _collect(lf: pl.LazyFrame) -> pl.DataFrame:
    return lf.collect(engine="streaming")


def _zero_id(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Utf8).str.contains(r"^0+$").fill_null(False)


PAIR_SEATS = {"NS": ("Player_ID_N", "Player_ID_S"), "EW": ("Player_ID_E", "Player_ID_W")}


def _known_pair(a: str, b: str) -> pl.Expr:
    """Both players have an id and they differ (when mlBridgeAugmentLib.pair_key_expr is not null)."""
    x, y = pl.col(a).cast(pl.Utf8), pl.col(b).cast(pl.Utf8)
    return (x.is_not_null() & y.is_not_null() & (x != y)).fill_null(False)


def _fresh(path: pathlib.Path, since: datetime.date) -> Check:
    if not path.is_file():
        return Check(f"{path.name} exists", False, "missing")
    mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime)
    return Check(
        f"{path.name} rebuilt since {since}",
        mtime.date() >= since,
        f"modified {mtime:%Y-%m-%d %H:%M}",
    )


def check_board_results(path: pathlib.Path, *, club: bool) -> list[Check]:
    schema = pl.read_parquet_schema(path)
    checks = [
        Check(
            f"{path.name}: raw result/tricks_taken dropped",
            not {"result", "tricks_taken"} & set(schema),
            f"columns present: {sorted({'result', 'tricks_taken'} & set(schema)) or 'none'}",
        )
    ]
    required = {"BidLvl", "Dbl", "Result", "Tricks", *(f"Player_ID_{s}" for s in SEATS)}
    missing = sorted(required - set(schema))
    if missing:
        checks.append(Check(f"{path.name}: required columns present", False, f"missing {missing}"))
        return checks
    zero_declarer = _zero_id("Declarer_ID").sum() if "Declarer_ID" in schema else pl.lit(0)
    played = pl.col("BidLvl").is_not_null() & (pl.col("BidLvl") > 0)
    recent = played & (pl.col("Date") >= RESULT_REQUIRED_FROM) if "Date" in schema else played
    stats = _collect(
        _scan(path).select(
            contracts=played.sum(),
            doubled=(played & (pl.col("Dbl").fill_null("") != "")).sum(),
            result_null=(played & pl.col("Result").is_null()).sum(),
            recent_contracts=recent.sum(),
            recent_result_null=(recent & pl.col("Result").is_null()).sum(),
            result_mismatch=(
                played
                & pl.col("Result").is_not_null()
                & pl.col("Tricks").is_not_null()
                & (
                    pl.col("Tricks").cast(pl.Int16) - pl.col("BidLvl").cast(pl.Int16) - 6
                    != pl.col("Result").cast(pl.Int16)
                )
            ).sum(),
            **{f"zero_{s}": _zero_id(f"Player_ID_{s}").sum() for s in SEATS},
            **{f"null_{s}": pl.col(f"Player_ID_{s}").is_null().sum() for s in SEATS},
            zero_declarer=zero_declarer,
            rows=pl.len(),
        )
    ).row(0, named=True)
    share = stats["doubled"] / max(stats["contracts"], 1)
    lo, hi = DOUBLED_SHARE_RANGE
    checks.append(Check(
        f"{path.name}: doubled share in {lo:.1%}-{hi:.1%}",
        lo <= share <= hi,
        f"{stats['doubled']:,} of {stats['contracts']:,} contracts ({share:.2%})",
    ))
    checks.append(Check(
        f"{path.name}: Result = Tricks - BidLvl - 6",
        stats["result_mismatch"] == 0,
        f"{stats['result_mismatch']:,} mismatches",
    ))
    if club:
        null_share = stats["recent_result_null"] / max(stats["recent_contracts"], 1)
        all_share = stats["result_null"] / max(stats["contracts"], 1)
        checks.append(Check(
            f"{path.name}: Result present for played contracts from {RESULT_REQUIRED_FROM.year} on (< 1% null)",
            null_share < 0.01,
            f"{stats['recent_result_null']:,} null ({null_share:.2%}); all years {stats['result_null']:,} ({all_share:.2%})",
        ))
    zeros = sum(stats[f"zero_{s}"] for s in SEATS) + stats["zero_declarer"]
    nulls = sum(stats[f"null_{s}"] for s in SEATS)
    checks.append(Check(
        f"{path.name}: no player id 0",
        zeros == 0,
        f"{zeros:,} zero ids; {nulls:,} null seat ids of {4 * stats['rows']:,}",
    ))
    return checks


def _provisional_identity(schema: pl.Schema, seat: str) -> pl.Expr:
    """A club seat without a number that has a club and a name with a letter. Since
    2026-12-03 acbl_elo_ratings_create.kernel_player_ids rates such a seat under the
    club's numbered player of that name, or under its own name + club identity."""
    if "Club" not in schema or f"Player_Name_{seat}" not in schema:
        return pl.lit(False)
    return (
        pl.col("Club").is_not_null()
        & pl.col(f"Player_Name_{seat}").cast(pl.String).str.contains(r"\p{L}")
    ).fill_null(False)


def check_board_elo(path: pathlib.Path) -> list[Check]:
    schema = pl.read_parquet_schema(path)
    unnumbered_rated = {s: pl.col(f"Player_ID_{s}").is_null() & pl.col(f"Elo_R_{s}").is_not_nan() for s in SEATS}
    stats = _collect(
        _scan(path).select(
            **{f"rated_null_{s}": (e & ~_provisional_identity(schema, s)).sum() for s, e in unnumbered_rated.items()},
            **{f"provisional_{s}": (e & _provisional_identity(schema, s)).sum() for s, e in unnumbered_rated.items()},
            **{f"zero_{s}": _zero_id(f"Player_ID_{s}").sum() for s in SEATS},
        )
    ).row(0, named=True)
    rated = sum(stats[f"rated_null_{s}"] for s in SEATS)
    provisional = sum(stats[f"provisional_{s}"] for s in SEATS)
    zeros = sum(stats[f"zero_{s}"] for s in SEATS)
    # A pair's session-start and session-end ratings are its own. They were taken per pair
    # number until 2026-11-15, and pair numbers repeat in every section of a session.
    pair_stats = _collect(
        _scan(path).select(
            **{
                f"{when}_{pair}": (
                    _known_pair(*PAIR_SEATS[pair])
                    & (pl.col(f"Elo_R_{pair}_Event{when}").is_nan() | (pl.col(f"Elo_R_{pair}_Event{when}") != pl.col(own)))
                ).sum()
                for pair in PAIR_SEATS
                for when, own in (("Start", f"Elo_R_{pair}_Before"), ("End", f"Elo_R_{pair}"))
            }
        )
    ).row(0, named=True)
    wrong = sum(pair_stats.values())
    return [
        Check(
            f"{path.name}: no rating for seats without an id or a club name",
            rated == 0,
            f"{rated:,} rated null seats ({provisional:,} rated under a club name identity, allowed)",
        ),
        Check(f"{path.name}: no player id 0", zeros == 0, f"{zeros:,} zero ids"),
        Check(
            f"{path.name}: pair start/end rating is the pair's own",
            wrong == 0,
            ", ".join(f"{k} {v:,}" for k, v in pair_stats.items()) + " rows differ",
        ),
    ]


def check_player_elo(path: pathlib.Path) -> list[Check]:
    stats = _collect(
        _scan(path).select(zero=_zero_id("Player_ID").sum(), null=pl.col("Player_ID").is_null().sum())
    ).row(0, named=True)
    return [Check(
        f"{path.name}: no player id 0 or null",
        stats["zero"] == 0 and stats["null"] == 0,
        f"{stats['zero']:,} zero, {stats['null']:,} null",
    )]


def check_pair_elo(path: pathlib.Path) -> list[Check]:
    parts = pl.col("Pair_IDs").str.split_exact("-", 1)
    left, right = parts.struct.field("field_0"), parts.struct.field("field_1")
    stats = _collect(
        _scan(path).select(
            self_pair=(left == right).sum(),
            zero=(left.str.contains(r"^0+$") | right.str.contains(r"^0+$")).sum(),
            unordered=(left > right).sum(),
            null=pl.col("Pair_IDs").is_null().sum(),
            unrated_start=(pl.col("Elo_R_EventStart").is_nan() | pl.col("Elo_R_EventStart").is_null()).sum(),
            unrated_end=(pl.col("Elo_R_EventEnd").is_nan() | pl.col("Elo_R_EventEnd").is_null()).sum(),
        )
    ).row(0, named=True)
    unrated = {k: stats.pop(k) for k in ("unrated_start", "unrated_end")}
    bad = {k: v for k, v in stats.items() if v}
    return [
        Check(f"{path.name}: pair keys valid", not bad, str(bad or "self/zero/unordered/null all 0")),
        # Every pair in this file has played the session, so it has a rating (found 2026-11-15:
        # NaN where the first pair with the same pair number had an unknown player).
        Check(
            f"{path.name}: every pair has a start and end rating",
            not any(unrated.values()),
            f"{unrated['unrated_start']:,} without start, {unrated['unrated_end']:,} without end",
        ),
    ]


def check_contracts(path: pathlib.Path) -> list[Check]:
    contract = pl.col("Contract").cast(pl.Utf8)
    stats = _collect(
        _scan(path).select(
            contracts=contract.str.contains(r"^[1-7]").sum(),
            doubled=contract.str.contains(r"^[1-7][CDHSN]X").sum(),
        )
    ).row(0, named=True)
    share = stats["doubled"] / max(stats["contracts"], 1)
    lo, hi = DOUBLED_SHARE_RANGE
    return [Check(
        f"{path.name}: doubled share in {lo:.1%}-{hi:.1%}",
        lo <= share <= hi,
        f"{stats['doubled']:,} of {stats['contracts']:,} ({share:.2%})",
    )]


def _who(number: pl.Expr, name: pl.Expr) -> pl.Expr:
    """A player's ACBL number, or the name of a player without one."""
    return pl.coalesce(number.cast(pl.String), name.cast(pl.String))


def check_club_seats(path: pathlib.Path, players_table: pathlib.Path) -> list[Check]:
    """Are the partners in the seats that ACBL gives them?

    ACBL numbers the two players of a pair in seat order: the lower row number (players.id) sits
    North or East. This reads the order from 1b's table on its own, not through 2b's function.
    """
    if not players_table.is_file():
        return [Check(f"{path.name}: club seats", False, f"{players_table} missing")]
    # The number as 2b reads it: leading digits, and 0 or no digits means that ACBL gives none.
    number = pl.col("id_number").str.strip_chars().str.extract(r"^([-+]?[0-9]+)", 1).cast(pl.Int64, strict=False)
    players = _scan(players_table).select(
        pl.col("id").cast(pl.Int64).alias("player_id"),
        pl.col("pair_summary_id").cast(pl.Int64),
        pl.when(number != 0).then(number).cast(pl.String).alias("player_number"),
        pl.col("name").alias("player_name"),
        pl.col("mp_total").cast(pl.Float32, strict=False),
    )
    mark = r"\s*\(swap names\)\s*$"
    who = _who(pl.col("player_number"), pl.col("player_name").str.replace(mark, "")).sort_by("player_id")
    acbl = players.group_by("pair_summary_id").agg(
        who.first().alias("lower"),
        who.last().alias("higher"),
        (pl.len() == 2).alias("two"),
        pl.col("player_name").str.contains(mark).sort_by("player_id").last().alias("mark_on_higher"),
        pl.col("player_name").str.contains(mark).sum().alias("marks"),
    )
    published = pl.concat([
        _scan(path).select(
            pl.col(f"{side}_pair_summary_id").alias("pair_summary_id"),
            _who(pl.col(f"Player_ID_{first}"), pl.col(f"Player_Name_{first}")).alias("first"),
            _who(pl.col(f"Player_ID_{second}"), pl.col(f"Player_Name_{second}")).alias("second"),
        )
        for side, first, second in (("ns", "N", "S"), ("ew", "E", "W"))
    ]).unique("pair_summary_id")
    exchanged = (pl.col("first") == pl.col("higher")) & (pl.col("second") == pl.col("lower")) & (pl.col("lower") != pl.col("higher"))
    right = (pl.col("first") == pl.col("lower")) & (pl.col("second") == pl.col("higher"))
    seats = _collect(
        published.join(acbl, on="pair_summary_id").select(
            pairs=pl.len(), exchanged=exchanged.sum(), other=(~right & ~exchanged).sum(),
        )
    ).row(0, named=True)
    marks = _collect(acbl.filter("two").select(marks=pl.col("marks").sum(), wrong=pl.col("mark_on_higher").sum())).row(0, named=True)

    # 2b's own function on every 50th pair, with the rows in three orders: a second run must agree.
    from acbl_sql_to_board_results_clean import club_players_by_seat

    some = _collect(players.filter(pl.col("pair_summary_id") % 50 == 0))
    runs = []
    for rows in (some, some.reverse(), some.sample(fraction=1.0, shuffle=True, seed=1)):
        with contextlib.redirect_stdout(io.StringIO()):
            runs.append([lookup.sort("pair_summary_id") for lookup in club_players_by_seat(rows)])
    same = all(a.equals(b) for run in runs[1:] for a, b in zip(runs[0], run))
    return [
        Check(
            f"{path.name}: the lower row number of a pair sits North or East",
            seats["pairs"] > 0 and seats["exchanged"] == 0,
            f"{seats['exchanged']:,} of {seats['pairs']:,} pairs exchanged, {seats['other']:,} with another name or number",
        ),
        Check(
            f"{players_table.name}: ACBL's mark '(swap names)' agrees with the row numbers",
            marks["wrong"] == 0,
            f"{marks['wrong']:,} of {marks['marks']:,} marks on the higher row number",
        ),
        Check(
            "2b: the same club seats whatever the order of the rows",
            same,
            f"{runs[0][0].height:,} pairs, rows in three orders",
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("e:/bridge/data/acbl"))
    parser.add_argument(
        "--since",
        type=datetime.date.fromisoformat,
        default=datetime.date(2026, 10, 21),
        help="Files older than this predate the fixes (default 2026-10-21).",
    )
    args = parser.parse_args()
    started = datetime.datetime.now()
    t0 = time.perf_counter()
    print(f"start {started:%Y-%m-%d %H:%M:%S}")

    d = args.data_dir
    plan: list[tuple[pathlib.Path, Callable[[pathlib.Path], list[Check]]]] = [
        (d / "acbl_club_board_results_augmented_step1.parquet", lambda p: check_board_results(p, club=True)),
        (d / "acbl_club_board_results_augmented.parquet",
         lambda p: check_board_results(p, club=True) + check_club_seats(p, d / "club_results_parquet" / "players.parquet")),
        (d / "acbl_tournament_board_results_augmented.parquet", lambda p: check_board_results(p, club=False)),
        (d / "acbl_club_elo_ratings.parquet", check_board_elo),
        (d / "acbl_tournament_elo_ratings.parquet", check_board_elo),
        (d / "acbl_club_player_elo_ratings.parquet", check_player_elo),
        (d / "acbl_tournament_player_elo_ratings.parquet", check_player_elo),
        (d / "acbl_club_pair_elo_ratings.parquet", check_pair_elo),
        (d / "acbl_tournament_pair_elo_ratings.parquet", check_pair_elo),
        (d / "acbl_club_prediction_data_test_v2.parquet", check_contracts),
    ]
    model_data = d / "acbl_club_model_data.parquet"
    if model_data.is_file():
        plan.append((model_data, check_contracts))

    results: list[Check] = []
    for path, check in tqdm(plan, desc="files", unit="file"):
        fresh = _fresh(path, args.since)
        results.append(fresh)
        if path.is_file():
            results.extend(check(path))

    failed = [r for r in results if not r.passed]
    for r in results:
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.name}: {r.detail}")
    ended = datetime.datetime.now()
    print(f"{len(results) - len(failed)} passed, {len(failed)} failed")
    print(f"end {ended:%Y-%m-%d %H:%M:%S} elapsed {datetime.timedelta(seconds=round(time.perf_counter() - t0))}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
