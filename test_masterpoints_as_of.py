"""Tournament MasterPoints come from the last club game strictly before the session.

    .venv\\Scripts\\python.exe test_masterpoints_as_of.py   (or pytest, where installed)
"""
import pathlib
import tempfile

import polars as pl

from acbl_sql_to_board_results_clean import add_club_masterpoints_as_of, read_club_masterpoints


def _club():
    return pl.DataFrame({
        "Player_ID": [1, 1, 1, 2, 1],
        "MasterPoints": [100.0, 150.0, 400.0, 50.0, 160.0],
        "Date": ["2019-01-10 00:00:00", "2020-05-01 00:00:00", "2026-11-01 00:00:00",
                 "2020-05-01 00:00:00", "2020-05-01 00:00:00"],
    }).with_columns(pl.col("MasterPoints").cast(pl.Float32))


def _tournament():
    return pl.DataFrame({
        "Date": ["2018-06-01", "2020-05-01", "2020-05-02", "2026-12-01"],
        "Player_ID_N": ["1", "1", "1", "1"],
        "Player_ID_E": ["2", "2", "#155", None],
        "Player_ID_S": ["3", "3", "3", "3"],
        "Player_ID_W": ["2", "2", "2", "2"],
        "Board": [1, 2, 3, 4],
    })


def test_values_are_as_of_the_session_date():
    out = add_club_masterpoints_as_of(_tournament(), _club())
    # Before any club game: null. Same day as a club game: the earlier one only.
    # Next day: highest of that day's games. Later: the latest earlier game.
    assert out["MasterPoints_N"].to_list() == [None, 100.0, 160.0, 400.0]
    assert out["MasterPoints_E"].to_list() == [None, None, None, None]
    assert out["MasterPoints_W"].to_list() == [None, None, 50.0, 50.0]
    assert out["MasterPoints_S"].null_count() == 4


def test_rows_and_columns_kept():
    t = _tournament()
    out = add_club_masterpoints_as_of(t, _club())
    assert out.height == t.height
    assert out.columns == t.columns + [f"MasterPoints_{s}" for s in "NESW"]
    assert out.select(t.columns).equals(t)
    assert out["MasterPoints_N"].dtype == pl.Float32


def test_masterpoints_come_from_the_games_whose_pairs_have_a_direction():
    with tempfile.TemporaryDirectory() as folder:
        def table(name, columns, *rows):
            pl.DataFrame(rows, schema=columns, orient="row").write_parquet(pathlib.Path(folder, f"{name}.parquet"))
        table("sessions", ["id", "game_date"], ("50", "2020-05-01 00:00:00"), ("51", "2021-06-01 00:00:00"))
        table("sections", ["id", "session_id"], ("7", "50"), ("8", "51"))
        table("pair_summaries", ["id", "section_id", "direction"], ("1", "7", "NS"), ("2", "7", "EW"), ("3", "8", None))
        table("players", ["id", "pair_summary_id", "id_number", "mp_total"],
              ("11", "1", "1001", "150.25"), ("12", "1", "0", "0"), ("13", "2", "1002", None), ("14", "2", None, "7"), ("15", "3", "1001", "200"))
        out = read_club_masterpoints(folder)
    assert out.schema == {"Player_ID": pl.Int32, "MasterPoints": pl.Float32, "Date": pl.String}
    assert sorted(out.rows()) == [(1001, 150.25, "2020-05-01 00:00:00"), (1002, None, "2020-05-01 00:00:00")]


if __name__ == "__main__":
    test_values_are_as_of_the_session_date()
    test_rows_and_columns_kept()
    test_masterpoints_come_from_the_games_whose_pairs_have_a_direction()
    print("3 passed")
