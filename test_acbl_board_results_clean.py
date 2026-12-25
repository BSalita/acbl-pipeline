import contextlib
import io
import sqlite3
import unittest

import polars as pl

from acbl_sql_to_board_results_clean import (
    attach_pair_summary_ids,
    club_players_by_seat,
    drop_out_of_range_pct,
    get_club_schemas,
    pair_id_list,
    pair_summary_seats,
)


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
