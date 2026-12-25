import contextlib
import io
import sqlite3
import unittest

import polars as pl

from acbl_sql_to_board_results_clean import (
    attach_pair_summary_ids,
    club_players_by_seat,
    drop_false_pass_outs,
    drop_one_winner_sections,
    drop_out_of_range_pct,
    get_club_schemas,
    get_tournament_schemas,
    join_tournament_sides,
    clear_one_winner_directions,
    one_winner_sides,
    pair_id_list,
    pair_summary_seats,
    superseded_club_games,
    tournament_scores,
)


def tournament_lines(*results: dict) -> pl.DataFrame:
    """ACBL's two lines for every result, as step 2b reads them. Pairs are given as (number, first player, second player)."""
    lines = []
    for r in results:
        section, board, ns, ew, mp = r.get("section", "A"), r.get("board", 1), r["ns"], r["ew"], r.get("mp", 5.0)
        for side, (own, other) in {"N-S": (ns, ew), "E-W": (ew, ns)}.items():
            names = "-".join(other[1:]).split("-")[:2]     # how ACBL gets the opponents' names
            lines.append({
                "board_result_id": f"2601001-1A-1-{section}-{len(lines) + 1}", "session_id": "2601001-1A-1", "board_number": board, "orientation": side,
                "contract": r.get("contract", "4 S"), "declarer": r.get("declarer", "N"), "score": r.get("score", "420") if side == "N-S" else "-" + r.get("score", "420"),
                "match_points": mp if side == "N-S" else 11 - mp, "percentage": (mp if side == "N-S" else 11 - mp) / 11, "pair_number": own[0],
                "pair_acbl": f"[{1000000 + own[0]}, {2000000 + own[0]}]", "pair_names": f'["{own[1]}","{own[2]}"]',
                "opponent_pair_number": r.get("told", {}).get(side, other[0]), "opponent_pair_names": f'["{names[0]}","{names[1]}"]',
            })
    return pl.DataFrame(lines, schema=get_tournament_schemas()[1]["board_results"])


class TournamentJoinTests(unittest.TestCase):
    PLAIN, HYPHEN, EAST = (3, "Ann Alder", "Bob Birch"), (4, "Cat Cedar-Dogwood", "Dan Elm"), (7, "Eve Fir", "Flo Gum")

    def join(self, *results: dict) -> pl.DataFrame:
        with contextlib.redirect_stdout(io.StringIO()):
            return join_tournament_sides(tournament_lines(*results))

    def test_a_pair_with_a_hyphen_keeps_its_results(self) -> None:
        out = self.join({"ns": self.PLAIN, "ew": self.EAST}, {"ns": self.HYPHEN, "ew": self.EAST, "board": 2}, {"ns": (5, "A-B C", "D E-F"), "ew": self.HYPHEN, "board": 3})
        self.assertEqual(sorted(out.select("board_number", "pair_number", "pair_number_ew", "pair_names", "pair_names_ew").rows()), [
            (1, 3, 7, '["Ann Alder","Bob Birch"]', '["Eve Fir","Flo Gum"]'),
            (2, 4, 7, '["Cat Cedar-Dogwood","Dan Elm"]', '["Eve Fir","Flo Gum"]'),
            (3, 5, 4, '["A-B C","D E-F"]', '["Cat Cedar-Dogwood","Dan Elm"]'),
        ])
        self.assertEqual(out.columns, [
            "board_result_id", "session_id", "board_number", "contract", "declarer", "score", "match_points", "percentage", "pair_number", "pair_acbl", "pair_names",
            "board_result_id_ew", "score_ew", "match_points_ew", "percentage_ew", "pair_number_ew", "pair_acbl_ew", "pair_names_ew"])

    def test_the_names_still_join_where_the_opponents_number_is_missing(self) -> None:
        out = self.join({"ns": self.PLAIN, "ew": self.EAST, "told": {"N-S": -1}})
        self.assertEqual(out.select("pair_number", "pair_number_ew").rows(), [(3, 7)])

    def test_the_numbers_join_only_the_same_result(self) -> None:
        lines = tournament_lines({"ns": self.HYPHEN, "ew": self.EAST})
        ew = pl.col("orientation") == "E-W"
        for change in (
            pl.when(ew).then(pl.lit("5 S")).otherwise("contract").alias("contract"),
            pl.when(ew).then(pl.lit("S")).otherwise("declarer").alias("declarer"),
            pl.when(ew).then(pl.lit(9)).otherwise("pair_number").cast(pl.Int32).alias("pair_number"),
            pl.when(ew).then(pl.lit("2601001-1A-1-B-2")).otherwise("board_result_id").alias("board_result_id"),
        ):
            with self.subTest(change=str(change)), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(join_tournament_sides(lines).height, 1)
                self.assertEqual(join_tournament_sides(lines.with_columns(change)).height, 0)

    def test_a_result_that_acbl_lists_twice_counts_once(self) -> None:
        one, other = {"ns": self.PLAIN, "ew": self.EAST}, {"ns": self.HYPHEN, "ew": self.EAST, "board": 2}
        for results in ([one, one, other], [one, other, {**one, "section": "B"}], [other, one, other, one]):
            out = self.join(*results)
            self.assertEqual(sorted(out.select("board_number", "pair_number", "pair_number_ew").rows()), [(1, 3, 7), (2, 4, 7)])

    def test_two_results_under_the_same_numbers_both_stay(self) -> None:
        one = {"ns": self.PLAIN, "ew": self.EAST}
        for other in ({"contract": "3 NT", "score": "400"}, {"score": "450"}, {"mp": 2.0}):
            other = {**one, **other}
            with self.subTest(other=other):
                rows = self.join(one, other).select("contract", "score", "score_ew", "match_points", "match_points_ew").rows()
                expected = [(r.get("contract", "4 S"), r.get("score", "420"), "-" + r.get("score", "420"), r.get("mp", 5.0), 11 - r.get("mp", 5.0)) for r in (one, other)]
                self.assertEqual(sorted(rows), sorted(expected))
        with contextlib.redirect_stdout(io.StringIO()):     # nothing says which lines belong together
            out = join_tournament_sides(tournament_lines(one, one, one).with_columns(pl.lit(None, pl.Float32).alias("percentage"), pl.int_range(6).cast(pl.Float32).alias("match_points")))
        self.assertEqual((out.height, out["board_result_id"].n_unique(), out["board_result_id_ew"].n_unique()), (3, 3, 3))

    def test_a_pair_listed_twice_with_other_players(self) -> None:
        """E-W pair 7 stands there twice, the second time with another partner; the N-S line names the second."""
        lines = tournament_lines({"ns": self.PLAIN, "ew": self.EAST}, {"ns": self.PLAIN, "ew": (7, "Eve Fir", "Gil Hazel")})
        for order in (lines, lines.reverse()):
            with contextlib.redirect_stdout(io.StringIO()):
                out = join_tournament_sides(order.filter(pl.col("board_result_id") != "2601001-1A-1-A-1"))
            self.assertEqual(out.select("board_result_id", "pair_names_ew").rows(), [("2601001-1A-1-A-3", '["Eve Fir","Gil Hazel"]')])

    def test_two_sections_are_never_mixed(self) -> None:
        out = self.join({"ns": self.PLAIN, "ew": self.EAST}, {"ns": self.PLAIN, "ew": self.EAST, "section": "B", "score": "450"})
        self.assertEqual(sorted(out.select("board_result_id", "score", "board_result_id_ew", "score_ew").rows()), [
            ("2601001-1A-1-A-1", "420", "2601001-1A-1-A-2", "-420"), ("2601001-1A-1-B-3", "450", "2601001-1A-1-B-4", "-450")])


class OneWinnerPagesTests(unittest.TestCase):
    A, B, C = (1, "Ann Alder", "Bob Birch"), (2, "Cat Cedar", "Dan Elm"), (3, "Eve Fir", "Flo Gum")
    RESULTS = {"ns": A, "ew": B}, {"ns": B, "ew": C, "board": 2, "score": "-100"}, {"ns": C, "ew": A, "board": 3}

    def as_the_pages_have_it(self, *results: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
        """The lines as ACBL's API gives them, and as the reader of the pages left them: every line N-S, no score with a star."""
        ew = pl.col("orientation") == "E-W"
        api = tournament_lines(*results).with_columns(
            pl.when(ew).then(pl.col("score").str.replace("^--", "") + "*").otherwise("score").alias("score"))
        return api, api.with_columns(pl.lit("N-S").alias("orientation"), pl.when(~ew).then("score").alias("score"))

    def test_the_line_without_a_score_is_the_e_w_line(self) -> None:
        api, pages = self.as_the_pages_have_it(*self.RESULTS)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(join_tournament_sides(pages).height, 0)
            repaired = one_winner_sides(pages)
            out = join_tournament_sides(repaired)
            self.assertTrue(one_winner_sides(api).equals(api))
        self.assertTrue(repaired.equals(api))
        self.assertEqual(out.select("pair_number", "pair_number_ew", "score", "score_ew").rows(),
                         [(1, 2, "420", "-420*"), (2, 3, "-100", "100*"), (3, 1, "420", "-420*")])
        self.assertIn("3 lines are E-W; 0 lines", said.getvalue())

    def test_a_side_that_nothing_tells_stays_as_it_is(self) -> None:
        _, pages = self.as_the_pages_have_it(self.RESULTS[0])
        n_s = pl.col("score").is_not_null()
        for change in (
            pl.lit(None, pl.String).alias("score"),                                         # no score on either line
            pl.lit("420").alias("score"),                                                   # one on both
            pl.lit("PASS").alias("score"),
            pl.when(n_s).then(pl.lit("5 S")).otherwise("contract").alias("contract"),       # not the same result
            pl.when(n_s).then(pl.lit("2601001-1A-1-B-1")).otherwise("board_result_id").alias("board_result_id"),
        ):
            with self.subTest(change=str(change)), contextlib.redirect_stdout(io.StringIO()):
                lines = pages.with_columns(change)
                self.assertTrue(one_winner_sides(lines).equals(lines))
        two = pl.concat([pages, pages.filter(n_s).with_columns(pl.lit("450").alias("score"))])      # two different N-S scores
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(one_winner_sides(two).equals(two))


    def test_one_winner_sections_can_be_left_out(self) -> None:
        """The switch: the whole section goes, whichever way it came; a section of the same session with two winners stays."""
        ordinary = tournament_lines({"ns": self.A, "ew": self.B, "section": "B"}, {"ns": self.C, "ew": self.B, "section": "B", "score": "-50"})
        for lines in self.as_the_pages_have_it(*self.RESULTS):
            with contextlib.redirect_stdout(io.StringIO()) as said:
                self.assertTrue(drop_one_winner_sections(one_winner_sides(pl.concat([lines, ordinary]))).equals(ordinary))
                self.assertTrue(drop_one_winner_sections(ordinary).equals(ordinary))
            self.assertIn("1 sections, 6 lines", said.getvalue())


class PassedOutBoardTests(unittest.TestCase):
    def test_what_counts_as_a_passed_out_board(self) -> None:
        cases = [   # contract, matchpoints N-S and E-W, percentages N-S and E-W, stays
            ("PASS", 5.5, 5.5, 0.5, 0.5, True),
            ("PASS", 0.0, 11.0, 0.0, 1.0, True),        # a zero for N-S
            ("PASS", 11.0, 0.0, 1.0, 0.0, True),
            ("PASS", 9.0, 5.0, 0.82, 0.71, True),       # two fields on a fouled board
            ("PASS", 0.0, 0.0, 0.0, 0.0, False),        # not played
            ("PASS", 6.6, 6.6, 0.6, 0.6, False),        # adjusted
            ("PASS", 5.5, 6.6, 0.5, 0.6, False),
            ("PASS", 6.6, 4.4, 0.6, 0.4, True),
            ("4 S", 0.0, 0.0, 0.0, 0.0, True),
            ("4 S", 6.6, 6.6, 0.6, 0.6, True),
            ("", None, None, None, None, True),
        ]
        rows = pl.DataFrame([c[:5] for c in cases], orient="row", schema={
            "contract": pl.String, "match_points_ns": pl.Float32, "match_points_ew": pl.Float32, "percentage_ns": pl.Float32, "percentage_ew": pl.Float32})
        self.assertEqual(drop_false_pass_outs(rows.with_row_index("case"))["case"].to_list(), [n for n, c in enumerate(cases) if c[5]])


class TournamentScoreTests(unittest.TestCase):
    def test_the_star_of_a_one_winner_section_is_no_part_of_the_score(self) -> None:
        cases = [  # score N-S, score E-W, percentage N-S, percentage E-W, both scores as numbers
            ("420", "-420*", 0.6, 0.4, (420, -420)),
            ("-1100", "1100*", 0.0, 1.0, (-1100, 1100)),
            ("PASS", "PASS", 0.5, 0.5, (0, 0)),
            ("420", "-420*", 0.6, 0.6, (420, None)),        # adjusted: 60% to both sides
            ("420", "-450*", 0.6, 0.4, (420, None)),        # not the same result
            ("420", "-420*", None, None, (420, None)),
            ("420", "-420", 0.6, 0.6, (420, -420)),         # no star: as before
            ("AVE+", "AVE-*", 0.6, 0.4, (None, None)),
            ("NS", "NS*", 0.0, 0.0, (None, None)),
            (None, None, 0.0, 0.0, (None, None)),
        ]
        lines = pl.DataFrame([c[:4] for c in cases], orient="row", schema={
            "score_ns": pl.String, "score_ew": pl.String, "percentage_ns": pl.Float32, "percentage_ew": pl.Float32})
        with contextlib.redirect_stdout(io.StringIO()) as said:
            out = tournament_scores(lines)
        self.assertEqual(out.select("score_ns", "score_ew").rows(), [c[4] for c in cases])
        self.assertEqual((out.columns, out.schema["score_ns"], out.schema["score_ew"]), (lines.columns, pl.Int16, pl.Int16))
        self.assertIn("2 read, 5 left empty", said.getvalue())


class OneWinnerDirectionTests(unittest.TestCase):
    def cleared(self, pairs: list, tables: list, one_ranking: tuple = (1, 3, 7)) -> dict:
        pair_summaries = pl.DataFrame(pairs, schema=["section_id", "pair_number", "direction"], orient="row").with_row_index("pair_summary_id")
        results = pl.DataFrame(tables, schema=["section_id", "ns_pair", "ew_pair"], orient="row")
        out = clear_one_winner_directions(pair_summaries, results, pl.Series(one_ranking, dtype=pl.Int64))
        self.assertEqual(out.drop("direction").rows(), pair_summaries.drop("direction").rows())
        return {section: rows["direction"].to_list() for (section,), rows in out.group_by("section_id", maintain_order=True)}

    def test_a_pair_that_sits_on_the_other_side_shows_a_one_winner_section(self) -> None:
        howell = [(1, 1, "NS"), (1, 2, "NS"), (1, 3, "EW"), (1, 4, "EW")]
        self.assertEqual(self.cleared(howell, [(1, 1, 3), (1, 2, 4)]), {1: ["NS", "NS", "EW", "EW"]})       # every pair on its side
        self.assertEqual(self.cleared(howell, [(1, 1, 3), (1, 1, 2)]), {1: [None] * 4})                     # 2 sits E-W
        self.assertEqual(self.cleared(howell, [(1, 1, 3), (1, 3, 4)]), {1: [None] * 4})                     # 3 sits N-S

    def test_a_switched_round_makes_no_one_winner_game(self) -> None:
        two_rankings = [(2, 1, "NS"), (2, 2, "NS"), (2, 3, "EW"), (2, 4, "EW")]
        self.assertEqual(self.cleared(two_rankings, [(2, 1, 3), (2, 2, 4), (2, 3, 1)]), {2: ["NS", "NS", "EW", "EW"]})

    def test_numbers_that_both_sides_have_are_no_sign(self) -> None:
        mitchell = [(7, 1, "NS"), (7, 2, "NS"), (7, 1, "EW"), (7, 2, "EW")]
        self.assertEqual(self.cleared(mitchell, [(7, 1, 2), (7, 2, 1)]), {7: ["NS", "NS", "EW", "EW"]})

    def test_unknown_numbers_other_sections_and_missing_directions(self) -> None:
        pairs = [(1, 1, "NS"), (1, 2, "EW"), (2, 1, "NS"), (2, 2, "EW"), (3, 1, None), (3, 2, None)]
        self.assertEqual(self.cleared(pairs, [(1, 2, 1), (2, 1, 2), (2, 9, 2), (3, 2, 1)]), {1: [None, None], 2: ["NS", "EW"], 3: [None, None]})


def club_tables(*games: dict) -> dict:
    """The tables that superseded_club_games reads. A game has sections (name -> tables), and a table's result is (contract, score)."""
    sessions, events, sections, boards, results = [], [], [], [], []
    for number, game in enumerate(games, 1):
        sessions.append({"session_id": number, "event_id": 100 + number, "hand_record_id": game.get("deals", "4711"), "game_date": game.get("day", "2026-01-05") + " 00:00:00"})
        events.append({"event_id": 100 + number, "club_id_number": game.get("club", 270001)})
        for name, tables in game["sections"].items():
            sections.append({"section_id": len(sections) + 1, "session_id": number, "section_name": name})
            for (board, ns, ew), (contract, score) in tables.items():
                boards.append({"board_id": len(boards) + 1, "section_id": len(sections), "board_number": board})
                results.append({"board_id": len(boards), "ns_pair": ns, "ew_pair": ew, "contract": contract, "ns_score": score})
    return {name: pl.DataFrame(rows) for name, rows in (("sessions", sessions), ("events", events), ("sections", sections), ("boards", boards), ("board_results", results))}


def section(seed: int, changed: int = 0, boards: range = range(1, 9)) -> dict:
    """Five pairs a side play eight boards; `changed` results differ from those of the same seed."""
    tables = [(board, ns, ew) for board in boards for ns in range(1, 6) for ew in [(board + ns) % 5 + 1]]
    return {table: (f"{(i * 7 + seed * 5) % 7 + 1} {'CDHSN'[(i + seed) % 5]}", str(100 * seed + (50 if i < changed else 10) * i)) for i, table in enumerate(tables, 1)}


class CorrectedClubGameTests(unittest.TestCase):
    ONE, SECOND, THIRD = section(1), section(2), section(3)

    def outdated(self, *games: dict) -> list:
        return superseded_club_games(club_tables(*games)).to_list()

    def test_the_older_versions_of_a_corrected_game_go(self) -> None:
        self.assertEqual(self.outdated({"sections": {"A": self.ONE}}, {"sections": {"A": section(1, changed=8)}}), [1])
        self.assertEqual(self.outdated({"sections": {"A": self.ONE}}, {"sections": {"A": self.SECOND}}, {"sections": {"A": self.ONE}}, {"sections": {"A": self.ONE}}), [1, 3])

    def test_a_second_game_of_the_day_with_the_same_pairs_stays(self) -> None:
        self.assertEqual(self.outdated({"sections": {"A": self.ONE}}, {"sections": {"A": self.SECOND}}), [])

    def test_a_few_equal_tables_are_no_version(self) -> None:
        other = {**{(board + 20, ns, ew): result for (board, ns, ew), result in self.SECOND.items()}, **dict(list(self.ONE.items())[:2])}
        self.assertEqual(self.outdated({"sections": {"A": self.ONE}}, {"sections": {"A": other}}), [])

    def test_another_club_or_day_is_another_game(self) -> None:
        self.assertEqual(self.outdated({"sections": {"A": self.ONE}}, {"sections": {"A": self.ONE}, "club": 270002}, {"sections": {"A": self.ONE}, "day": "2026-01-06"}), [])

    def test_a_game_sent_again_in_parts(self) -> None:
        whole = {"sections": {"A": self.ONE, "B": self.SECOND, "C": self.THIRD}}
        self.assertEqual(self.outdated(whole, {"sections": {"A": self.ONE}}, {"sections": {"B": self.SECOND, "C": self.THIRD}}), [1])
        self.assertEqual(self.outdated(whole, {"sections": {"A": self.ONE}}), [])      # B and C stand nowhere else

    def test_a_version_without_deals_replaces_none_with_deals(self) -> None:
        for older, newer, expected in (("4711", "SHUFFLE", []), ("4711", None, []), (None, "4711", [1]), ("SHUFFLE", "SHUFFLE", [1])):
            with self.subTest(older=older, newer=newer):
                self.assertEqual(self.outdated({"sections": {"A": self.ONE}, "deals": older}, {"sections": {"A": self.ONE}, "deals": newer}), expected)


class PairIdListTests(unittest.TestCase):
    def test_keeps_numbers_and_skips_truncated_names(self) -> None:
        frame = pl.DataFrame(
            {
                "pair_acbl": [
                    "[3402819, 4692195]",
                    "[1590227,Al Ober]",
                    '["Linda F","Annette"]',
                    '["#155","7022131"]',
                    "[9121560,#320]",
                    "[]",
                    None,
                ]
            }
        )
        parsed = frame.select(pair_id_list("pair_acbl"))["pair_acbl"].to_list()
        self.assertEqual(
            parsed,
            [
                ["3402819", "4692195"],
                ["1590227"],
                [],
                ["#155", "7022131"],
                ["9121560", "#320"],
                [],
                None,
            ],
        )

    def test_zero_player_number_keeps_its_seat_as_null(self) -> None:
        frame = pl.DataFrame({"pair_acbl": ["[0, 4692195]", "[3402819,0]", '["000","7"]']})
        parsed = frame.select(pair_id_list("pair_acbl"))["pair_acbl"].to_list()
        self.assertEqual(parsed, [[None, "4692195"], ["3402819", None], [None, "7"]])


class ClubPlayersSqlTests(unittest.TestCase):
    def test_missing_acbl_number_is_null_not_zero(self) -> None:
        sql_selects_d, _schema_d = get_club_schemas()
        con = sqlite3.connect(":memory:")
        con.execute(
            "CREATE TABLE players (id INTEGER, pair_summary_id INTEGER, id_number TEXT, name TEXT, mp_total TEXT)"
        )
        con.executemany(
            "INSERT INTO players VALUES (?, ?, ?, ?, ?)",
            [(1, 10, "2663279", "A", "1.5"), (2, 10, "", "B", "0"), (3, 11, "0", "C", None)],
        )
        numbers = [row[2] for row in con.execute(sql_selects_d["players"] + " ORDER BY id")]
        self.assertEqual(numbers, [2663279, None, None])


class ClubSeatTests(unittest.TestCase):
    # ACBL numbers the players in seat order: the lower player_id of a pair sits North or East.
    PLAYERS = pl.DataFrame(
        [
            (101, 1, "11", "First One", 1.0), (102, 1, "12", "Second One", 2.0),
            (107, 2, None, "First Two (swap names)", 3.0), (109, 2, "22", "Second Two", 4.0),
            (103, 3, "31", "First Three", 5.0), (104, 3, "32", "Second Three", 6.0),
        ],
        schema=["player_id", "pair_summary_id", "player_number", "player_name", "mp_total"], orient="row",
    )

    def seats(self, players):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ns, ew = club_players_by_seat(players)
        return ns.sort("pair_summary_id"), ew.sort("pair_summary_id"), out.getvalue()

    def test_the_order_of_the_rows_does_not_matter(self):
        expected = [
            (1, "11", "First One", 1.0, "12", "Second One", 2.0),
            (2, None, "First Two", 3.0, "22", "Second Two", 4.0),
            (3, "31", "First Three", 5.0, "32", "Second Three", 6.0),
        ]
        orders = [self.PLAYERS, self.PLAYERS.reverse()] + [
            self.PLAYERS.sample(fraction=1.0, shuffle=True, seed=seed) for seed in range(8)
        ]
        for players in orders:
            ns, ew, _ = self.seats(players)
            self.assertEqual(ns.rows(), expected)
            self.assertEqual(ew.rows(), expected)
        self.assertEqual(ns.columns, [
            "pair_summary_id", "player_number_n", "player_name_n", "mp_total_n",
            "player_number_s", "player_name_s", "mp_total_s",
        ])
        self.assertEqual([c[-2:] for c in ew.columns[1:]], ["_e"] * 3 + ["_w"] * 3)

    def test_the_step_says_whether_acbls_mark_agrees(self):
        text = self.seats(self.PLAYERS)[2]
        self.assertIn("by ACBL: 1; 0 of them", text)
        self.assertNotIn("WARNING", text)
        other = self.PLAYERS.with_columns(
            pl.when(pl.col("player_id") == 104).then(pl.lit("Second Three (swap names)"))
            .otherwise("player_name").alias("player_name")
        )
        ns, _, text = self.seats(other)
        self.assertIn("by ACBL: 2; 1 of them", text)
        self.assertIn("WARNING", text)
        self.assertEqual(ns["player_name_s"].to_list(), ["Second One", "Second Two", "Second Three"])


class OneWinnerSectionTests(unittest.TestCase):
    # Section 1: two winners. 2: one winner. 3: one winner, number 1 twice. 4: individual game.
    PAIRS = pl.DataFrame({
        "pair_summary_id": [11, 12, 21, 22, 23, 31, 32, 33, 41, 42],
        "section_id": [1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
        "pair_number": [1, 1, 1, 2, 3, 1, 1, 2, 1, 2],
        "direction": ["NS", "EW", None, None, None, None, None, None, None, None],
    })
    PLAYERS = pl.DataFrame({"pair_summary_id": [11, 12, 21, 22, 23, 31, 32, 33] * 2 + [41, 42]})

    def attach(self, rows, one_winner=True):
        brs = pl.DataFrame(rows, schema=["section_id", "ns_pair", "ew_pair"], orient="row").with_row_index("row")
        return attach_pair_summary_ids(brs, *pair_summary_seats(self.PAIRS, self.PLAYERS, one_winner))

    def test_off_by_default(self):
        ns, ew = pair_summary_seats(self.PAIRS, self.PLAYERS)
        self.assertEqual((ns["pair_summary_id"].to_list(), ew["pair_summary_id"].to_list()), ([11], [12]))
        self.assertEqual(self.attach([(2, 1, 2), (1, 1, 1)], one_winner=False)["row"].to_list(), [1])

    def test_a_pair_without_direction_sits_either_way(self):
        out = self.attach([(2, 1, 2), (1, 1, 1), (2, 3, 1), (2, 2, 3)])
        self.assertEqual(out["row"].to_list(), [0, 1, 2, 3])
        self.assertEqual(out["ns_pair_summary_id"].to_list(), [21, 11, 23, 22])
        self.assertEqual(out["ew_pair_summary_id"].to_list(), [22, 12, 21, 23])

    def test_unplaceable_rows_are_left_out_and_shift_nothing(self):
        # Repeated number, individual game, unknown pair, a pair against itself; the last row is good.
        out = self.attach([(3, 1, 2), (3, 2, 1), (4, 1, 2), (2, 9, 1), (2, 1, 1), (2, 3, 2)])
        self.assertEqual(out["row"].to_list(), [5])
        self.assertEqual(out.row(0, named=True)["ns_pair_summary_id"], 23)

    def test_a_repeated_key_stops_the_run(self):
        ns, ew = pair_summary_seats(self.PAIRS, self.PLAYERS, one_winner=True)
        brs = pl.DataFrame({"section_id": [2], "ns_pair": [1], "ew_pair": [2]})
        with self.assertRaises(pl.exceptions.ComputeError):
            attach_pair_summary_ids(brs, pl.concat([ns, ns]), ew)


class DropOutOfRangePctTests(unittest.TestCase):
    def test_drops_rows_outside_unit_interval_and_keeps_nulls(self) -> None:
        frame = pl.DataFrame(
            {
                "Pct_NS": [0.0, 1.0, 0.5, 9.99, 1.06, 0.05, None, -0.01],
                "Pct_EW": [1.0, 0.0, 0.5, 9.99, 0.2, 2.45, None, 1.0],
            },
            schema={"Pct_NS": pl.Float32, "Pct_EW": pl.Float32},
        )
        kept = drop_out_of_range_pct(frame, "test")
        self.assertEqual(
            kept.rows(),
            [(0.0, 1.0), (1.0, 0.0), (0.5, 0.5), (None, None)],
        )


if __name__ == "__main__":
    unittest.main()
