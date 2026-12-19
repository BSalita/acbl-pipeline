import unittest

import polars as pl

from acbl_sql_to_hand_records_clean import _dd_string_ok, _parse_acbl_par, clean_hand_records, sort_by_session


class NewFormHandRecordTests(unittest.TestCase):
    """Club hand records from about March 2026 on: spaced cards, ten as T, no ACBL DD/Par."""

    # Raw row of hand-record set 1107741, board 19.
    SPACED = ("S 7 6 5H K 9 5 3D K 6 5C A Q 4S A K Q 8 2H 6D Q J 8C J 8 7 6"
              "S T 9 4 3H Q 8D 9 7 4C T 9 5 3S JH A J T 7 4 2D A T 3 2C K 2")
    OLDER = SPACED.replace(" ", "").replace("T", "10")

    def _clean(self, rows):
        frame = pl.DataFrame(rows, schema={
            "board": pl.Int16, "board_record_string": pl.String, "hand_record_id": pl.String,
            "dealer": pl.String, "vulnerability": pl.String, "double_dummy_ew": pl.String,
            "double_dummy_ns": pl.String, "par": pl.String,
        }, orient="row")
        return clean_hand_records(frame)

    def test_spaced_row_without_dd_is_kept_with_its_pbn(self) -> None:
        out = self._clean([(19, self.SPACED, "1107741", "S", "E-W", "", "", "")])
        self.assertEqual(out["PBN"].to_list(),
                         ["N:765.K953.K65.AQ4 T943.Q8.974.T953 J.AJT742.AT32.K2 AKQ82.6.QJ8.J876"])
        self.assertNotIn("_no_acbl_dd", out.columns)

    def test_older_form_row_without_dd_is_still_dropped(self) -> None:
        out = self._clean([(19, self.OLDER, "1107741", "S", "E-W", "", "", "")])
        self.assertEqual(out.height, 0)


class DDSplitTokenTests(unittest.TestCase):
    """ACBL writes a strain where one partner makes a contract and the other none twice (1/-H with H7/6).
    Until 2026-12-19 those rows were dropped: 10% of tournament hand records."""

    OLDER = NewFormHandRecordTests.OLDER

    def _clean(self, ns, ew):
        frame = pl.DataFrame([(19, self.OLDER, "1107741", "S", "E-W", ew, ns, "Par: 0")], schema={
            "board": pl.Int16, "board_record_string": pl.String, "hand_record_id": pl.String,
            "dealer": pl.String, "vulnerability": pl.String, "double_dummy_ew": pl.String,
            "double_dummy_ns": pl.String, "par": pl.String,
        }, orient="row")
        return clean_hand_records(frame)

    def test_split_tokens_are_kept(self) -> None:
        out = self._clean("NS: 1/-H D4 H7/6 S4 N5 1C", "EW: C6 D5 H6 S5 N5")
        self.assertEqual(out.height, 1)

    def test_plain_five_tokens_are_kept(self) -> None:
        out = self._clean("NS: C6 D5 H6 S5 N5", "EW: 1C 1D H6 S6 N6")
        self.assertEqual(out.height, 1)

    def test_zero_dd_is_kept_without_acbl_dd(self) -> None:
        # 2016 online tournaments: DD and par are all "0", the deal is valid.
        frame = pl.DataFrame([(19, self.OLDER, "1107741", "S", "E-W", "EW: 0", "NS: 0", "Par: 0")], schema={
            "board": pl.Int16, "board_record_string": pl.String, "hand_record_id": pl.String,
            "dealer": pl.String, "vulnerability": pl.String, "double_dummy_ew": pl.String,
            "double_dummy_ns": pl.String, "par": pl.String,
        }, orient="row")
        out = clean_hand_records(frame)
        self.assertEqual(out.height, 1)
        self.assertNotIn("ACBL_double_dummy_ns", out.columns)
        self.assertNotIn("_no_acbl_dd", out.columns)

    def test_missing_space_after_colon_is_kept(self) -> None:
        out = self._clean("NS:H6 N4 4S C3 D3", "EW:1H 2N 1S 2C 1D")
        self.assertEqual(out.height, 1)

    def test_unparsed_par_is_kept(self) -> None:
        for par in ("Par: ", "Par: ?90 1NT-SW"):
            frame = pl.DataFrame([(19, self.OLDER, "1107741", "S", "E-W", "EW: C6 D5 H6 S5 N5", "NS: C6 D5 H6 S5 N5", par)],
                                 schema={"board": pl.Int16, "board_record_string": pl.String, "hand_record_id": pl.String,
                                         "dealer": pl.String, "vulnerability": pl.String, "double_dummy_ew": pl.String,
                                         "double_dummy_ns": pl.String, "par": pl.String}, orient="row")
            self.assertEqual(clean_hand_records(frame).height, 1, par)

    def test_valid_and_malformed_rows_together(self) -> None:
        rows = [(b, self.OLDER, "1107741", "S", "E-W", ew, ns, "Par: 0")
                for b, ns, ew in ((19, "NS: C6 D5 H6 S5 N5", "EW: 1C 1D H6 S6 N6"), (3, "NS: 0", "EW: 0"))]
        frame = pl.DataFrame(rows, schema={
            "board": pl.Int16, "board_record_string": pl.String, "hand_record_id": pl.String,
            "dealer": pl.String, "vulnerability": pl.String, "double_dummy_ew": pl.String,
            "double_dummy_ns": pl.String, "par": pl.String,
        }, orient="row")
        out = clean_hand_records(frame)
        self.assertEqual(sorted(out["Board"].to_list()), [3, 19])

    def test_validator(self) -> None:
        t = pl.DataFrame({"x": ["NS: 1/-H D4 H7/6 S4 N5 1C", "NS: -/1N C6 D6 H5 S6 N6/7", "NS: 4/-N C5 D4 S6 N10/6 2H",
                                "NS: C6 D5 H6 S5 N5", "NS: 0", "NS: C6 D5 H6 S5", "NS: C6 D5 H6 S5 X5"]})
        self.assertEqual(t.select(_dd_string_ok("x", "NS")).to_series().to_list(),
                         [True, True, True, True, False, False, False])


class ParParseTests(unittest.TestCase):
    def test_tournament_all_pass_has_no_contract(self) -> None:
        self.assertEqual(_parse_acbl_par("Par: 0"), (0, [(0, "", "", "", 0)]))

    def test_signed_score_and_slash_contracts(self) -> None:
        self.assertEqual(
            _parse_acbl_par("Par: +140 3H-NS/3S-NS"),
            (140, [(3, "H", "", "NS", 0), (3, "S", "", "NS", 0)]),
        )

    def test_blank_and_unknown_sign_are_dropped(self) -> None:
        self.assertIsNone(_parse_acbl_par("Par: "))
        self.assertIsNone(_parse_acbl_par("Par: ?90 1NT-SW"))

    def test_notrump_doubled_off_one(self) -> None:
        self.assertEqual(
            _parse_acbl_par("Par: -100 5S*-NS-1"),
            (-100, [(5, "S", "*", "NS", -1)]),
        )
        self.assertEqual(
            _parse_acbl_par("Par: -90 1NT-EW/2C-EW"),
            (-90, [(1, "N", "", "EW", 0), (2, "C", "", "EW", 0)]),
        )


class SortBySessionTests(unittest.TestCase):
    ROWS = {
        "Board": [2, 1, 1, 1, 3],
        "hand_record_id": ["9", "9", "7", "7", "100"],
        "session_id": [20, 20, 20, 20, 3],
        "PBN": ["d", "c", "b", "a", "e"],
    }

    def test_orders_by_session_then_board_then_the_rest(self) -> None:
        out = sort_by_session(pl.DataFrame(self.ROWS))
        self.assertEqual(out.columns, list(self.ROWS))
        self.assertEqual(out["session_id"].to_list(), [3, 20, 20, 20, 20])
        self.assertEqual(out["Board"].to_list(), [3, 1, 1, 1, 2])
        # Three rows share session 20, board 1: hand_record_id, then PBN, decide.
        self.assertEqual(out["PBN"].to_list(), ["e", "a", "b", "c", "d"])

    def test_same_result_whatever_the_input_order(self) -> None:
        frame = pl.DataFrame(self.ROWS)
        expected = sort_by_session(frame)
        for seed in range(5):
            shuffled = frame.sample(fraction=1.0, shuffle=True, seed=seed)
            self.assertTrue(sort_by_session(shuffled).equals(expected))


if __name__ == "__main__":
    unittest.main()
