"""Standings of a session in the historical file: ACBL's own list of pairs, or the mean of the boards without it."""

import unittest
from unittest.mock import patch

import polars as pl

import acbl_club_api_service as svc
from acbl_club_api_service import _historical_pair_summaries


def _frame(rows, section):
    """rows: (N-S pair, E-W pair, N-S share); a pair's summary id is direction-free when section is H."""
    def ident(pair, direction):
        return pair if section == "H" else pair + (100 if direction == "NS" else 200)
    return pl.DataFrame([{
        "section_name": section, "Pair_Number_NS": ns, "Pair_Number_EW": ew, "Pct_NS": pct, "Pct_EW": 1 - pct,
        "ns_pair_summary_id": ident(ns, "NS"), "ew_pair_summary_id": ident(ew, "EW"),
        **{f"Player_ID_{s}": f"{ident(p, d)}{n}" for d, p in (("NS", ns), ("EW", ew)) for n, s in enumerate(d)},
        **{f"Player_Name_{s}": f"name {ident(p, d)}{n}" for d, p in (("NS", ns), ("EW", ew)) for n, s in enumerate(d)},
    } for ns, ew, pct in rows])


class StandingsTests(unittest.TestCase):
    def test_one_winner_pairs_appear_once_and_mitchell_pairs_by_direction(self):
        howell = _frame([(1, 2, 0.75), (2, 1, 0.75), (3, 4, 0.5), (4, 3, 0.25)], "H")
        mitchell = _frame([(1, 1, 0.75), (2, 2, 0.25)], "M")
        out = _historical_pair_summaries(pl.concat([howell, mitchell]))
        h = out.filter(pl.col("section_name") == "H").sort("pair_number")
        self.assertEqual(h["pair_number"].to_list(), [1, 2, 3, 4])
        self.assertEqual(h["percentage"].to_list(), [50.0, 50.0, 62.5, 37.5])
        self.assertEqual(h["pair_direction"].to_list(), [None] * 4)
        m = out.filter(pl.col("section_name") == "M")
        self.assertEqual(m["pair_direction"].to_list(), ["NS", "NS", "EW", "EW"])
        self.assertEqual(m["percentage"].to_list(), [75.0, 25.0, 25.0, 75.0])

    def test_standings_are_acbls_own(self):
        """One of 24 boards is in the file. Pair 3 N-S is not on it, pair 4 did not play, and the club writes "2-EW" for a number."""
        rows = _frame([(1, 1, 0.75), (2, 2, 0.25)], "M").with_columns(section_id=pl.lit(20), Board=pl.Series([1, 1]))
        pairs = [(101, "1", "NS", "48.5", "24", None), (102, "2", "NS", "52.08", "24", None), (103, "3", "NS", "49.42", "22", "-2"), (104, "4", "NS", "0", None, None),
                 (201, "1-EW", "EW", "44.1", "24", None), (202, "2-EW", "EW", "55.9", "24", None)]
        lists = {
            "pair_summaries": pl.DataFrame(pairs, schema=["id", "pair_number", "direction", "percentage", "boards_played", "adjustment"], orient="row")
            .with_columns(pl.col("id").cast(pl.String), section_id=pl.lit("20")),
            "players": pl.DataFrame({"id": ["11", "9"], "pair_summary_id": ["103", "103"], "id_number": ["1000011", "1000009"], "name": ["Last, B", "Last, A"]}),
        }

        def standings():
            with patch.object(svc, "_historical_postmortem_lazy", return_value=(rows.lazy(), {"kind": "club"})), \
                    patch.object(svc, "_parquet_scan", side_effect=lambda name: lists[name].lazy() if name in lists else None), \
                    patch.object(svc, "_record_club_parquet_query"):
                tables, meta = svc.session_frames_from_augmented_parquet("1")
            self.assertEqual(tables["standings"].rows(), tables["pair_summaries"].rows())
            self.assertNotIn("section_id", tables["board_results"].columns)
            return tables["standings"], str(meta.get("standings_source"))

        table, source = standings()
        self.assertEqual(
            table.select("pair_direction", "pair_number", "percentage").rows(),
            [("NS", 2, 52.08), ("NS", 3, 49.42), ("NS", 1, 48.5), ("EW", 2, 55.9), ("EW", 1, 44.1)])
        self.assertEqual(table.select("boards_played", "boards_in_board_results").rows(), [(24, 1), (22, 0), (24, 1), (24, 1), (24, 1)])
        self.assertEqual(table.row(1, named=True) | {"percentage": None}, {
            "section_name": "M", "pair_number": 3, "player_id_1": "1000009", "player_id_2": "1000011", "player_name_1": "A Last",
            "player_name_2": "B Last", "percentage": None, "pair_direction": "NS", "boards_played": 22, "boards_in_board_results": 0, "adjustment": -2.0})
        self.assertEqual(table.row(0)[2:6], ("1020", "1021", "name 1020", "name 1021"))
        self.assertIn("official", source)
        official = lists["pair_summaries"]
        for why, pairs in (
            ("older than the file", official.head(5)),
            ("a game in IMPs", official.with_columns(percentage=pl.lit("0.00"))),
            ("no percentages", official.with_columns(percentage=pl.lit(None, dtype=pl.String))),
        ):
            lists["pair_summaries"] = pairs
            table, source = standings()
            with self.subTest(why=why):
                self.assertEqual(table["percentage"].to_list(), [75.0, 25.0, 25.0, 75.0])
                self.assertIn("Mean", source)


if __name__ == "__main__":
    unittest.main()
