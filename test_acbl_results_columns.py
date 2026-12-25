"""The session tables, their SQL and built postmortems answer with the listed columns only."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl
from fastapi.testclient import TestClient

import acbl_club_api_server as server
import acbl_club_api_service as svc

FULL = {"X-ACBL-Full-Tables": "1"}
# Values that may only appear in a full answer.
EXTRA = ["handle", "9988776", "MANAGER7", "A Director", "2031-01-31", "movie-data", "new-field-value"]


def _player(number: str, name: str) -> dict:
    return {
        "id": int(number), "pair_summary_id": 1, "id_number": number, "name": name, "city": "Town", "state": "CA",
        "country": "US", "mp_total": "123.45", "lifemaster": 1, "bbo_username": f"handle{number}",
        "bbo_playernumber": "9988776", "awards": [], "awards_score": [], "awards_count": 0,
        "field_of_tomorrow": "new-field-value",
    }


def _pair(pair_id: int, direction: str, numbers: list) -> dict:
    players = [{**_player(number, f"Player {number}"), "pair_summary_id": pair_id} for number in numbers]
    return {"id": pair_id, "section_id": 11, "pair_number": 1, "direction": direction, "strat": "1", "score": "1.00",
            "percentage": "50.00", "players": players, "strat_place": [], "session_scores": []}


SESSION = {
    "id": 777001, "name": "Friday Open", "club_name": "Test Club", "club_id_number": "267096", "type": "PAIRS",
    "start_date": "2026-09-26", "club_director_name": "A Director", "employee": False, "document_id": "movie-data",
    "bboGameLinks": {"1": "movie-data"},
    "club": {"id": 267096, "name": "Test Club", "unit_no": 1, "district_no": 2, "manager_no": "MANAGER7",
             "fee_paid": "2031-01-31", "owner": "1"},
    "sessions": [{
        "id": 10, "event_id": 777001, "number": 1, "hand_record_id": 5, "game_date": "2026-09-26",
        "hand_records": [{"id": 5, "board": 1, "dealer": "N", "vulnerability": "None", "north_spades": "AK",
                          "comment": "movie-data", "points": {"N": 10, "E": 10, "S": 10, "W": 10}}],
        "sections": [{
            "id": 11, "session_id": 10, "name": "A",
            "pair_summaries": [_pair(1, "NS", ["1000001", "1000002"]), _pair(2, "EW", ["1000003", "1000004"])],
            "boards": [{"id": 21, "section_id": 11, "board_number": 1, "board_results": [{
                "id": 31, "board_id": 21, "round_number": 1, "table_number": 1, "ns_pair": 1, "ew_pair": 1,
                "ns_score": 420, "ew_score": -420, "contract": "4 S", "declarer": "N", "ns_match_points": 1,
                "ew_match_points": 0, "opening_lead": "2C", "result": "=", "tricks_taken": "10",
                "board_results_add_ons": {"id": 1, "bbo_movie": "movie-data"}}]}],
        }],
    }],
}


class SessionTableTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        cache = Path(self._tmp.name)
        details = cache / "267096" / "details"
        details.mkdir(parents=True)
        (details / "777001.data.json").write_text(json.dumps(SESSION), encoding="utf-8")
        self._patches = [
            patch.object(svc, "CACHE_DIR", cache),
            patch.object(svc, "WRITE_CACHE_DIR", cache),
            patch.object(svc, "CACHE_ROOTS", (cache,)),
            patch.object(svc, "PARQUET_DIR", cache / "none"),
            patch.object(svc, "_historical_postmortem_lazy", return_value=None),
            patch.object(svc, "_SESSION_DF_CACHE", {}),
        ]
        for p in self._patches:
            p.start()
        self.client = TestClient(server.app)

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    def _get(self, path: str, status: int = 200, headers=None, **params):
        answer = self.client.get(f"/sessions/777001{path}", params={"allow_live": False, **params}, headers=headers)
        self.assertEqual(answer.status_code, status, answer.text)
        return answer

    def _sql(self, sql: str, status: int = 200, headers=None):
        return self._get("/sql", status, headers, sql=sql)

    def assertListedOnly(self, answer) -> None:
        for value in EXTRA:
            self.assertNotIn(value, answer.text)

    def test_every_table_is_cut_to_its_list(self) -> None:
        tables = {row["table"]: row["columns"].split(", ") for row in self._get("/tables").json()["rows"]}
        self.assertEqual(set(tables), {"event", "club", "sessions", "sections", "boards", "board_results",
                                       "pair_summaries", "players", "hand_records", "standings"})
        self.assertCountEqual(tables["players"], ["id", "pair_summary_id", "id_number", "name", "city", "state", "mp_total"])
        self.assertCountEqual(tables["club"], ["id", "name", "unit_no", "district_no"])
        for name in tables:
            answer = self._get(f"/tables/{name}")
            self.assertListedOnly(answer)
            self.assertEqual(list(answer.json()["rows"][0]), tables[name])
            self.assertListedOnly(self._sql(f"SELECT * FROM {name}"))
        self.assertListedOnly(self._get("/frames"))
        self.assertListedOnly(self._get(""))

    def test_the_game_itself_is_complete(self) -> None:
        row = self._get("/tables/board_results").json()["rows"][0]
        self.assertEqual((row["contract"], row["declarer"], row["ns_score"], row["opening_lead"]), ("4 S", "N", 420, "2C"))
        pair = self._sql("SELECT * FROM standings WHERE direction = 'NS'").json()["rows"][0]
        self.assertEqual((pair["player_name_1"], pair["player_number_2"], pair["city_1"]), ("Player 1000001", "1000002", "Town"))

    def test_a_query_cannot_name_another_column_or_object(self) -> None:
        for sql in (
            "SELECT bbo_username FROM players",
            "SELECT manager_no FROM club",
            "SELECT club_director_name FROM event",
            "SELECT * FROM dfs",
            "SELECT * FROM frame",
            "SELECT * FROM data",
            "SELECT * FROM bboGameLinks",
            "SELECT * FROM read_text('**/777001.data.json')",
            "SET enable_external_access = true; SELECT * FROM read_text('**/777001.data.json')",
        ):
            self.assertListedOnly(self._sql(sql, status=400))
        self.assertListedOnly(self._get("/tables/players", status=400, columns="name,bbo_username"))
        self.assertListedOnly(self._get("/tables/bboGameLinks", status=404))
        # What the database knows about itself is the listed columns too.
        names = {row["column_name"] for row in self._sql("SELECT column_name FROM duckdb_columns()").json()["rows"]}
        self.assertFalse(names & {"bbo_username", "manager_no", "country", "awards"})

    def test_no_path_of_the_server_in_the_answer(self) -> None:
        self.assertNotIn("cache_file", self._get("/tables").json()["meta"])

    def test_the_raw_file_is_for_full_requests(self) -> None:
        self.assertListedOnly(self._get("/raw", status=403))
        self.assertEqual(self._get("/raw", headers=FULL).json(), SESSION)

    def test_the_header_gives_every_field(self) -> None:
        rows = self._sql("SELECT bbo_username, country FROM players ORDER BY id", headers=FULL).json()["rows"]
        self.assertEqual(rows[0], {"bbo_username": "handle1000001", "country": "US"})
        self.assertEqual(self._get("/tables/club", headers=FULL).json()["rows"][0]["manager_no"], "MANAGER7")
        self.assertIn("cache_file", self._get("/tables", headers=FULL).json()["meta"])
        self.assertListedOnly(self._get("/tables/players", headers={"X-ACBL-Full-Tables": "0"}))
        self.assertFalse(svc.FULL_TABLES.get())  # reset after the request

    def test_the_projection_of_the_historical_file_is_unchanged(self) -> None:
        tables = {"board_results": pl.DataFrame({"Board": [1], "Contract": ["4SN"], "result": ["="]})}
        meta = {"source": svc._PROJECTION_SOURCE}
        with patch.object(svc, "session_frames_from_augmented_parquet", return_value=(tables, meta)):
            row = self._get("/tables/board_results").json()["rows"][0]
        self.assertEqual(row, {"Board": 1, "Contract": "4SN", "result": "="})


def _built() -> pl.DataFrame:
    """A small stand-in for build_club_postmortem()'s frame: computed columns, game facts and ACBL's other fields."""
    seats = {f"Player_ID_{seat}": [str(1000001 + n)] for n, seat in enumerate("NSEW")}
    names = {f"Player_Name_{seat}": [f"Player, {seat}"] for seat in "NSEW"}
    extra = {f"bbo_username_{seat}": ["handle"] for seat in "nesw"} | {
        "manager_no": ["MANAGER7"], "fee_paid": ["2031-01-31"], "club_director_name": ["A Director"],
        "field_of_tomorrow": ["new-field-value"], "players_NS": [[{"bbo_username": "handle"}]],
        "board_results_add_ons.bbo_movie": ["movie-data"],
    }
    return pl.DataFrame({
        "Board": [1], "Contract": ["4SN"], "Pct_NS": [0.5], "DD_N_S": [10], "Pair_Number_NS": [1], "Pair_Number_EW": [1],
        "Declarer_ID": ["1000001"], "Declarer_Direction": ["N"], "section_name": ["A"], "iVul": [0], "mp_total_n": [123.45],
        "opponent_pair_name_n": ["x"], **seats, **names, **extra,
    })


KEPT = ["Board", "Contract", "DD_N_S", "section_name", "iVul", "mp_total_n", "opponent_pair_name_n"]


class WhoDeclaredTests(unittest.TestCase):
    def test_boards_of_a_partner_without_a_number_count(self) -> None:
        declarers = ["N", "S", "S", "E", "W", None]
        for north, south, mine, partners in (("1000001", None, [1], [2, 3]), (None, "1000001", [2, 3], [1]), ("1000001", "1000002", [1], [2, 3])):
            numbers = {"N": north, "S": south, "E": "1000003", "W": None}
            frame = pl.DataFrame({
                "section_name": ["A"] * 6, "Board": [1, 2, 3, 4, 5, 6], "Pair_Number_NS": [1] * 6, "Pair_Number_EW": [1] * 6,
                "Declarer_Direction": declarers, "Declarer_ID": [numbers.get(seat) for seat in declarers],
                **{f"Player_ID_{seat}": [number] * 6 for seat, number in numbers.items()},
                **{f"Player_Name_{seat}": [f"Player {seat}"] * 6 for seat in numbers},
            }, schema_overrides={f"Player_ID_{seat}": pl.String for seat in numbers})
            out, _meta = svc._personalize_postmortem(frame, "1000001")
            declared = {flag: out.filter(pl.col(flag))["Board"].to_list() for flag in ("Boards_I_Declared", "Boards_Partner_Declared", "Boards_We_Declared", "Boards_Opponent_Declared")}
            self.assertEqual(declared, {"Boards_I_Declared": mine, "Boards_Partner_Declared": partners, "Boards_We_Declared": [1, 2, 3], "Boards_Opponent_Declared": [4, 5]})


class BuiltPostmortemTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        self._patches = [
            patch.object(svc, "POSTMORTEM_CACHE_DIR", self.folder),
            patch.object(svc, "_historical_augmented_parquet", return_value=None),
            patch.object(svc, "_historical_postmortem_lazy", return_value=None),
            patch.object(svc, "_with_tournament_listing_meta", side_effect=lambda meta, *_args: meta),
        ]
        for p in self._patches:
            p.start()
        self.client = TestClient(server.app)
        self.file = self.folder / "777001-1000001.parquet"

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    def assertListedOnly(self, frame: pl.DataFrame) -> None:
        self.assertFalse(set(frame.columns) & {"bbo_username_n", "manager_no", "fee_paid", "club_director_name", "players_NS",
                                               "field_of_tomorrow", "board_results_add_ons.bbo_movie"})
        self.assertLessEqual(set(KEPT), set(frame.columns))

    def test_a_new_build_keeps_the_listed_columns(self) -> None:
        with (
            patch.object(svc, "session_dataframes", return_value=({}, {"source": "cache"})),
            patch.object(svc, "build_club_postmortem", return_value=_built()),
        ):
            answer = self.client.get("/postmortems/777001.parquet", params={"player_id": "1000001"})
        self.assertListedOnly(pl.read_parquet(io.BytesIO(answer.content)))
        self.assertListedOnly(pl.read_parquet(self.file))

    def test_a_file_from_before_the_list_is_cut_once(self) -> None:
        _built().write_parquet(self.file)
        os.utime(self.file, (1_700_000_000, 1_700_000_000))
        params = {"player_id": "1000001"}
        rows = self.client.get("/postmortems/777001/sql", params={**params, "sql": "SELECT * FROM self"}).json()["rows"]
        self.assertEqual(rows[0]["Contract"], "4SN")
        self.assertListedOnly(pl.DataFrame(rows))
        schema = self.client.get("/postmortems/777001/schema", params=params).json()["columns"]
        self.assertFalse([name for name in schema if "bbo" in name or "manager" in name])
        answer = self.client.get("/postmortems/777001/boards", params={**params, "columns": "Board,bbo_username_n"}).json()
        self.assertEqual((answer["rows"], answer["missing_columns"]), ([{"Board": 1}], ["bbo_username_n"]))
        self.assertListedOnly(pl.read_parquet(self.file))
        self.assertEqual(self.file.stat().st_mtime, 1_700_000_000)  # still the time it was built


class OutdatedGameTests(unittest.TestCase):
    def test_lists_of_games_leave_out_what_a_corrected_version_replaces(self) -> None:
        games = (501, 502)
        tables = {
            "events": [{"id": str(n), "start_date": "12/01/2026", "name": "Open", "club_name": "Club", "club_id_number": "270001", "type": "PAIRS", "board_scoring_method": "MATCH_POINTS"} for n in games],
            "sessions": [{"id": str(n + 100), "event_id": str(n), "game_date": "2026-12-01 00:00:00"} for n in games],
            "sections": [{"id": str(n + 200), "session_id": str(n + 100)} for n in games],
            "pair_summaries": [{"id": str(n + 300), "section_id": str(n + 200), "percentage": "55.00"} for n in games],
            "players": [{"id_number": "1000001", "pair_summary_id": str(n + 300)} for n in games],
        }

        def lists() -> list:
            return [sorted(row["session_id"] for row in rows) for rows in (svc._club_games_from_parquet("270001"), svc._player_games_from_parquet("1000001"))]

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, rows in tables.items():
                pl.DataFrame(rows).write_parquet(folder / f"{name}.parquet")
            with patch.object(svc, "_parquet_scan", side_effect=lambda name: pl.scan_parquet(folder / f"{name}.parquet")), \
                    patch.object(svc, "AUGMENTED_PARQUET_FILE", folder / "results.parquet"):
                self.assertEqual(lists(), [["501", "502"]] * 2)
                pl.DataFrame({"event_id": [501], "session_id": [601]}).write_parquet(folder / "acbl_club_superseded_games.parquet")
                self.assertEqual(lists(), [["502"]] * 2)


if __name__ == "__main__":
    unittest.main()
