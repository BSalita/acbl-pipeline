import pathlib
import tempfile
import unittest

import polars as pl

from acbl_prediction_train import _input_columns

HELPER = "EV_NS_N_S_4_NV_10_420"


class KeepEvDuplicatesTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.new = pathlib.Path(tmp.name) / "new.parquet"
        self.old = pathlib.Path(tmp.name) / "old.parquet"
        frame = pl.DataFrame({"Contract": ["4SN"], "Probs_NS_N_S_10": [40.0], "EV_NS_N_S_4_NV": [1.0]})
        frame.write_parquet(self.new)
        frame.with_columns(pl.lit(168.0).alias(HELPER)).write_parquet(self.old)

    def test_a_file_without_the_columns_stops_with_a_clear_message(self) -> None:
        with self.assertRaisesRegex(ValueError, "--keep-ev-duplicates: new.parquet .*Train without this option"):
            _input_columns(self.new, "Contract", keep_ev_duplicates=True)

    def test_without_the_option_both_files_give_the_same_columns(self) -> None:
        for file in (self.new, self.old):
            self.assertEqual(_input_columns(file, "Contract", keep_ev_duplicates=False),
                             ["Contract", "Probs_NS_N_S_10", "EV_NS_N_S_4_NV"])

    def test_an_older_file_still_keeps_them_on_request(self) -> None:
        self.assertIn(HELPER, _input_columns(self.old, "Contract", keep_ev_duplicates=True))


if __name__ == "__main__":
    unittest.main()
