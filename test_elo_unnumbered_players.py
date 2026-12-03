"""Seats without a player number get a name identity for the player Elo kernel.

    .venv\\Scripts\\python.exe test_elo_unnumbered_players.py   (or pytest, where installed)
"""
import polars as pl

from acbl_elo_ratings_create import kernel_player_ids


def _club():
    # Made-up players. Club 11: "Doe, Ann" plays numbered once (101) and
    # unnumbered once; "Roe, Bob" never has a number; "Poe, Cy" has two
    # numbers at club 11, so an unnumbered "Poe, Cy" stays provisional.
    return pl.DataFrame({
        "Club": [11, 11, 11, 22],
        "Player_ID_N": [101, None, 301, None],
        "Player_Name_N": ["Doe, Ann", "Dóe,  ann ", "Poe, Cy", "Roe, Bob"],
        "Player_ID_S": [None, 201, 302, None],
        "Player_Name_S": ["Roe, Bob", "Moe, Di", "Poe, Cy", "  "],
        "Player_ID_E": [401, 402, None, 403],
        "Player_Name_E": ["E1, X", "E2, X", "Poe, Cy", "E3, X"],
        "Player_ID_W": [501, 502, 503, 504],
        "Player_Name_W": ["W1, X", "W2, X", "W3, X", "W4, X"],
    }).with_columns(pl.col(f"Player_ID_{s}").cast(pl.Int32) for s in "NESW")


def test_club_ids():
    out = kernel_player_ids(_club(), "club")
    assert out["_Kid_N"].to_list() == ["101", "101", "301", "U22:roe, bob"]
    assert out["_Kid_S"].to_list() == ["U11:roe, bob", "201", "302", None]
    assert out["_Kid_E"].to_list() == ["401", "402", "U11:poe, cy", "403"]
    assert out["_Kid_W"].to_list() == ["501", "502", "503", "504"]
    # Inputs are untouched.
    assert out.select(_club().columns).equals(_club())


def test_tournament_ids_are_the_numbers():
    t = _club().drop("Club")
    out = kernel_player_ids(t, "tournament")
    for s in "NESW":
        assert out[f"_Kid_{s}"].to_list() == t[f"Player_ID_{s}"].cast(pl.String).to_list()


if __name__ == "__main__":
    test_club_ids()
    test_tournament_ids_are_the_numbers()
    print("2 passed")
