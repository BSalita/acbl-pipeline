"""Step 5v: does the check of the club seats notice exchanged partners?"""

import pathlib
import tempfile
import unittest

import polars as pl

from acbl_verify_data_fixes import check_club_seats


class ClubSeatCheckTests(unittest.TestCase):
    # 1b's table holds text. Pair 1 plays N-S, pair 2 E-W; East has no ACBL number.
    TABLE = [
        ("102", "1", "12", "Second One"), ("101", "1", "11", "First One"),
        ("201", "2", "", "First Two (swap names)"), ("202", "2", "22", "Second Two"),
    ]
    SEATS = {
        "Player_ID_N": 11, "Player_Name_N": "First One", "Player_ID_S": 12, "Player_Name_S": "Second One",
        "Player_ID_E": None, "Player_Name_E": "First Two", "Player_ID_W": 22, "Player_Name_W": "Second Two",
    }

    def check(self, seats=None, table=TABLE):
        with tempfile.TemporaryDirectory() as folder:
            published, players = pathlib.Path(folder, "published.parquet"), pathlib.Path(folder, "players.parquet")
            row = {"ns_pair_summary_id": 1, "ew_pair_summary_id": 2, **self.SEATS, **(seats or {})}
            pl.DataFrame([row] * 3, schema_overrides={f"Player_ID_{s}": pl.Int32 for s in "NESW"}).write_parquet(published)
            pl.DataFrame(table, schema=["id", "pair_summary_id", "id_number", "name"], orient="row").with_columns(
                pl.lit("1.5").alias("mp_total")
            ).write_parquet(players)
            return check_club_seats(published, players)

    def test_right_seats_pass(self):
        checks = self.check()
        self.assertEqual([c.passed for c in checks], [True, True, True])
        self.assertIn("0 of 2 pairs exchanged, 0 with another name", checks[0].detail)

    def test_an_exchanged_pair_fails(self):
        checks = self.check({"Player_ID_N": 12, "Player_Name_N": "Second One", "Player_ID_S": 11, "Player_Name_S": "First One"})
        self.assertFalse(checks[0].passed)
        self.assertIn("1 of 2 pairs exchanged", checks[0].detail)

    def test_a_partner_without_a_number_is_known_by_name(self):
        checks = self.check({"Player_ID_E": 22, "Player_Name_E": "Second Two", "Player_ID_W": None, "Player_Name_W": "First Two"})
        self.assertFalse(checks[0].passed)
        self.assertIn("1 of 2 pairs exchanged", checks[0].detail)

    def test_a_mark_on_the_higher_row_number_fails(self):
        table = self.TABLE[:3] + [("202", "2", "22", "Second Two (swap names)")]
        checks = self.check(table=table)
        self.assertEqual([c.passed for c in checks], [True, False, True])
        self.assertIn("1 of 2 marks", checks[1].detail)


if __name__ == "__main__":
    unittest.main()
