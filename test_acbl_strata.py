"""Strata groups of ACBL events, with and without a masterpoint limit from ACBL. The names are made up."""
import unittest

import polars as pl

from acbl_elo_ratings_create import session_strata_buckets
from acbl_strata import club_strata_bucket, tournament_limit_from_name, tournament_strata_bucket


class NoLimitFromAcblTests(unittest.TestCase):
    def test_a_number_in_the_name_is_the_limit(self) -> None:
        for name, limit in (
            ("299er Pairs", 300), ("Sat Aft 749er Pairs Recaps", 750), ("Fri 499'er Pairs", 500), ("0-750 Pairs", 750), ("Tuesday 0 - 1,500 Pairs", 1500),
            ("0-299 Pairs", 300), ("NLM/0-500 Pairs", 500), ("Morning NLM/750 Pairs", 750), ("Gold Rush 0-1000 Pairs", 1000), ("0-100, 0-200, 0-300 Pairs", 300),
        ):
            with self.subTest(name=name):
                self.assertEqual(tournament_limit_from_name(name, 0.7 * limit), limit)

    def test_a_word_gives_the_lowest_limit_that_holds_the_field(self) -> None:
        for name, field, limit in (
            ("Gold Rush Pairs", 590, 750), ("Gold Rush Pairs", 1300, 1500), ("Non-Life Master Pairs", 400, 500), ("NLM Pairs", 640, 750), ("Mid-Flight Pairs", 2300, 3000),
            ("Midflight Pairs", 900, 3000), ("Flight B Pairs", 1400, 1500), ("District Final Flight B", 2400, 3000), ("B/C/D Pairs", 1200, 1500), ("Flight C Pairs", 480, 500),
            ("I/N Pairs", 250, 500), ("Newcomer Pairs", 40, 300),
        ):
            with self.subTest(name=name, field=field):
                self.assertEqual(tournament_limit_from_name(name, field), limit)

    def test_an_open_event_stays_open_whatever_its_name_says(self) -> None:
        for name, field in (
            ("Open Pairs", 8000), ("A/X/Y Pairs", 9000), ("A/B/C Pairs", 13000), ("A/B/C Pairs", None), ("Open Pairs (0-6000, 6000+)", 12800), ("0-300 Pairs", 2500),
            ("Gold Rush Pairs", 6000), ("Swiss 4/11/2026", 5000), ("Summer Pairs", 200), ("", 100), (None, None),
        ):
            with self.subTest(name=name, field=field):
                self.assertEqual(tournament_strata_bucket(None, name, field), "open")

    def test_a_limit_from_acbl_is_never_overwritten(self) -> None:
        self.assertEqual(tournament_strata_bucket("None", "299er Pairs", 150), "open")
        self.assertEqual(tournament_strata_bucket("0-750", "299er Pairs", 150), "0-749")
        self.assertEqual(tournament_strata_bucket("NLM/0-500", "Open Pairs", 9000), "0-499-nlm")
        self.assertEqual(tournament_strata_bucket("", "299er Pairs", 150), "0-299")


class SessionTests(unittest.TestCase):
    def frame(self, sessions: list) -> pl.DataFrame:
        """Ten boards a session; the four seats hold 0.4, 0.6, 0.8 and 1.0 times `strongest` masterpoints."""
        return pl.DataFrame([
            {"session_id": number, "mp_limit": limit, "event_name": name, **{f"MasterPoints_{s}": None if strongest is None else share * strongest for s, share in zip("NESW", (0.4, 0.6, 0.8, 1.0))}}
            for number, limit, name, strongest in sessions for _ in range(10)
        ], schema_overrides={"mp_limit": pl.String, **{f"MasterPoints_{s}": pl.Float32 for s in "NESW"}})

    def test_tournament_sessions(self) -> None:
        df = self.frame([
            ("a", None, "299er Pairs", 280.0), ("b", None, "299er Pairs", 5000.0), ("c", "None", "299er Pairs", 280.0), ("d", "0-1500", "Pairs", 900.0),
            ("e", None, "Gold Rush Pairs", None), ("f", "", "Open Pairs", 100.0),
        ])
        got = dict(session_strata_buckets(df, "tournament").sort("session_id").rows())
        self.assertEqual(got, {"a": "0-299", "b": "open", "c": "open", "d": "0-1500", "e": "0-749", "f": "open"})

    def test_club_sessions_go_by_the_clubs_limits_alone(self) -> None:
        df = self.frame([("a", "MP Limits: None/1500/500", "Pairs", 100.0), ("b", "MP Limits: 499/300/100", "Pairs", 100.0), ("c", None, "299er Pairs", 100.0)])
        got = dict(session_strata_buckets(df, "club").sort("session_id").rows())
        self.assertEqual(got, {"a": "open", "b": "0-499-nlm", "c": "open"})
        self.assertEqual(club_strata_bucket(None), "open")


if __name__ == "__main__":
    unittest.main()
