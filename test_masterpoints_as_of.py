"""Tournament MasterPoints come from the last club game strictly before the session.

    .venv\\Scripts\\python.exe test_masterpoints_as_of.py   (or pytest, where installed)
"""
import polars as pl

from acbl_sql_to_board_results_clean import add_club_masterpoints_as_of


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


if __name__ == "__main__":
    test_values_are_as_of_the_session_date()
    test_rows_and_columns_kept()
    print("2 passed")
