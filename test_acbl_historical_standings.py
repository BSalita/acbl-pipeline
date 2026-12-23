"""Standings built from a session's rows in the historical file."""

import unittest

import polars as pl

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


if __name__ == "__main__":
    unittest.main()
