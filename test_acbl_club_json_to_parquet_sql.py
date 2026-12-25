"""Step 1b: merging the shards of a table keeps the order of the files and the newest copy of a row."""

import contextlib
import io
import pathlib
import tempfile
import unittest

import polars as pl

from acbl_club_json_to_parquet_sql import _merge_table_shards


class MergeTableShardsTests(unittest.TestCase):
    def merge(self, *shards):
        """The merged table of a list of shards, and the bytes of its file."""
        with tempfile.TemporaryDirectory() as folder:
            parts = [pathlib.Path(folder, f"{i}.parquet") for i in range(len(shards))]
            for part, shard in zip(parts, shards):
                pl.DataFrame(shard).write_parquet(part)
            with contextlib.redirect_stdout(io.StringIO()):
                written = _merge_table_shards({"players": parts}, pathlib.Path(folder))
            out = pathlib.Path(folder, "players.parquet")
            table = pl.read_parquet(out)
            self.assertEqual(written, {"players": table.height})
            return table, out.read_bytes()

    def test_the_rows_keep_the_order_of_the_files(self):
        shards = [{"id": [str((s * 7919 + r * 31) % 1_000_003) for r in range(4000)], "name": [f"{s}-{r}" for r in range(4000)]} for s in range(12)]
        table, first = self.merge(*shards)
        names = [n for shard in shards for n in shard["name"]]
        last = {i: n for shard in shards for i, n in zip(shard["id"], shard["name"])}
        self.assertEqual(table["name"].to_list(), [n for shard in shards for i, n in zip(shard["id"], shard["name"]) if last[i] == n])
        self.assertLessEqual(table.height, len(names))
        self.assertEqual(self.merge(*shards)[1], first)

    def test_the_newest_copy_of_a_row_stays_at_its_own_place(self):
        table, _ = self.merge(
            {"id": ["3", "1"], "name": ["old", "one"]},
            {"id": ["2", "3"], "name": ["two", "newer"], "city": ["here", None]},
            {"id": ["3", "9", "9"], "name": ["newest", "a", "b"]},
        )
        self.assertEqual(table.select("id", "name").rows(), [("1", "one"), ("2", "two"), ("3", "newest"), ("9", "b")])
        self.assertEqual(table.columns, ["id", "name", "city"])

    def test_a_table_without_ids_is_only_joined_together(self):
        table, _ = self.merge({"name": ["a", "a"]}, {"name": ["a", "b"]})
        self.assertEqual(table["name"].to_list(), ["a", "a", "a", "b"])


if __name__ == "__main__":
    unittest.main()
