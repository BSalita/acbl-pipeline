import unittest

import polars as pl

from acbl_board_results_augment_step1 import complete_results, normalize_contracts, small_numbers, tricks_as_total, typed_club_results


class CompleteResultsTests(unittest.TestCase):
    def test_only_a_passed_out_board_needs_no_declarer(self) -> None:
        good = {"hand_record_id": "7", "Declarer_Direction": "N", "Contract": "4 S", "MP_NS": 5.0, "MP_EW": 6.0}
        kept = [good, {**good, "Contract": "PASS", "Declarer_Direction": None}, {**good, "Contract": "PASS"}]
        dropped = [{**good, column: None} for column in good] + [{**good, "Contract": "", "Declarer_Direction": None}, {**good, "Contract": "PASS", "Declarer_Direction": None, "MP_EW": None}]
        out = complete_results(pl.DataFrame(kept + dropped, schema={"hand_record_id": pl.String, "Declarer_Direction": pl.String, "Contract": pl.String, "MP_NS": pl.Float32, "MP_EW": pl.Float32}))
        self.assertEqual(out.rows(named=True), kept)

    def test_a_passed_out_board_without_a_declarer_stays_a_pass(self) -> None:
        out = normalize_contracts(pl.DataFrame({"Contract": ["PASS", "1 C"], "Declarer_Direction": [None, "W"]}))
        self.assertEqual(out.select("Contract", "Declarer_Direction", "BidLvl", "BidSuit").rows(), [("PASS", None, 0, None), ("1CW", "W", 1, "C")])


class NormalizeContractsTests(unittest.TestCase):
    def test_keeps_doubles_in_spaced_and_tight_formats(self) -> None:
        frame = pl.DataFrame(
            {
                "Contract": ["5 C x", "4 S xx", "3 NT", "4SX", "2 H ", "PASS"],
                "Declarer_Direction": ["S", "N", "E", "W", "N", "N"],
            }
        )
        out = normalize_contracts(frame)
        self.assertEqual(
            out["Contract"].to_list(), ["5CXS", "4SXXN", "3NE", "4SXW", "2HN", "PASS"]
        )
        self.assertEqual(out["Dbl"].to_list(), ["X", "XX", "", "X", "", None])
        self.assertEqual(out["BidLvl"].to_list(), [5, 4, 3, 4, 2, 0])

    def test_a_level_that_does_not_exist_gives_no_strain(self) -> None:
        frame = pl.DataFrame({"Contract": ["8 C", "0 S", "7 NT", "PASS"], "Declarer_Direction": ["N", "S", "E", "W"]})
        out = normalize_contracts(frame)
        self.assertEqual(out["BidSuit"].to_list(), [None, None, "N", None])
        self.assertEqual(out["Contract"].to_list(), [None, None, "7NE", "PASS"])


class TypedClubResultsTests(unittest.TestCase):
    def test_parses_acbl_result_strings_and_drops_raw_columns(self) -> None:
        frame = pl.DataFrame(
            {
                "result": ["=", "+1", "-3", "", None],
                "tricks_taken": ["10", "9", "8", "", None],
            }
        )
        out = typed_club_results(frame)
        self.assertEqual(out.columns, ["Result", "Tricks"])
        self.assertEqual(out["Result"].to_list(), [0, 1, -3, None, None])
        self.assertEqual(out["Tricks"].to_list(), [10, 9, 8, None, None])
        self.assertEqual(out.schema["Result"], pl.Int8)
        self.assertEqual(out.schema["Tricks"], pl.UInt8)

    def test_impossible_values_null_both_columns(self) -> None:
        # Rows seen in the 2026-11 club data, then the valid extremes.
        frame = pl.DataFrame(
            {
                "result": ["127", "107", "+6", None, "300", "-13", "+6", "="],
                "tricks_taken": ["136", "116", "17", "206", "9", "0", "13", "7"],
            }
        )
        out = typed_club_results(frame)
        self.assertEqual(out["Result"].to_list(), [None, None, None, None, None, -13, 6, 0])
        self.assertEqual(out["Tricks"].to_list(), [None, None, None, None, 9, 0, 13, 7])
        self.assertEqual(out.schema["Result"], pl.Int8)
        self.assertEqual(out.schema["Tricks"], pl.UInt8)


class SmallNumbersTests(unittest.TestCase):
    def test_an_impossible_round_becomes_null(self) -> None:
        frame = pl.DataFrame({"Round": ["3", "227744", None], "Table": ["1", "2", "3"]})
        out = small_numbers(frame, ["Round", "Table"])
        self.assertEqual(out["Round"].to_list(), [3, None, None])
        self.assertEqual(out["Table"].to_list(), [1, 2, 3])
        self.assertEqual(out.schema["Round"], pl.UInt8)


class TricksAsTotalTests(unittest.TestCase):
    def test_over_book_tricks_get_six_added_and_unexplained_pairs_are_nulled(self) -> None:
        frame = pl.DataFrame(
            {
                # total tricks; over book (3N=, 1N+1, 3N-1); fits neither; pass; missing values
                "BidLvl": pl.Series([3, 3, 1, 3, 4, 0, 2, 2], dtype=pl.UInt8),
                "Result": pl.Series([0, 0, 1, -1, 1, None, None, 1], dtype=pl.Int8),
                "Tricks": pl.Series([9, 3, 2, 2, 8, None, 8, None], dtype=pl.UInt8),
            }
        )
        out = tricks_as_total(frame)
        self.assertEqual(out["Tricks"].to_list(), [9, 9, 8, 8, None, None, 8, None])
        self.assertEqual(out["Result"].to_list(), [0, 0, 1, -1, None, None, None, 1])
        self.assertEqual(out.schema["Result"], pl.Int8)
        self.assertEqual(out.schema["Tricks"], pl.UInt8)
        self.assertEqual(out.columns, frame.columns)


class PostmortemFrameTests(unittest.TestCase):
    def test_raw_result_strings_are_merged_then_dropped(self) -> None:
        from acbl_club_api_service import _normalize_postmortem_frame

        frame = pl.DataFrame(
            {
                "Result": pl.Series([0, 1, -1], dtype=pl.Int8),
                "result": ["=", "+1", "-1"],
                "Tricks": pl.Series([9, 10, 8], dtype=pl.Int16),
                "tricks_taken": ["9", "10", "8"],
            }
        )
        out = _normalize_postmortem_frame(frame)
        self.assertEqual(out.columns, ["Result", "Tricks"])
        self.assertEqual(out["Result"].to_list(), [0, 1, -1])


if __name__ == "__main__":
    unittest.main()
