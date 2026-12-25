"""A player who sat both North-South and East-West in a tournament session gets one sentence instead of a report on half his boards."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl
from fastapi.testclient import TestClient

import acbl_club_api_server as server
import acbl_club_api_service as svc

CHAT = {"X-ACBL-History-Only": "1"}
SESSION, ORDINARY = "2601999-03L1-1", "2601999-03L1-2"
WHY = "There is no report for this game because Ann Invented sat both North-South and East-West, and a report covers only one direction; "
AVERAGE, OFFICIAL = WHY + "the average over all 3 boards is 50.00%.", WHY + "ACBL's official result over all the boards is 51.25%."
SHUT = {"unavailable_reason": "both_directions",
        "no_report": "No report for this game: the player sat both North-South and East-West, and a report covers only one direction."}


def _results(session: str, tables) -> list:
    """tables: (board, N-S pair, E-W pair, N-S share). Pair 1 is Ann (1000010) and Bob (1000011)."""
    return [{
        "session_id": session, "section_id": f"{session}-A", "section_name": "A", "event_name": "Pairs", "Date": "2026-01-03", "Board": board,
        "Pair_Number_NS": ns, "Pair_Number_EW": ew, "Pct_NS": share, "Pct_EW": 1 - share, "Declarer_Direction": "N", "Declarer_ID": f"10000{ns}0",
        **{f"Player_ID_{seat}": f"10000{pair}{n}" for pair, seats in ((ns, "NS"), (ew, "EW")) for n, seat in enumerate(seats)},
        **{f"Player_Name_{seat}": f"Invented, {'Ann' if (pair, n) == (1, 0) else f'Pair {pair}'}"
           for pair, seats in ((ns, "NS"), (ew, "EW")) for n, seat in enumerate(seats)},
    } for board, ns, ew, share in tables]


class BothDirectionsTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        published = self.folder / "tournaments.parquet"
        pl.DataFrame(
            _results(SESSION, [(1, 1, 2, 0.75), (2, 1, 3, 0.5), (3, 2, 1, 0.75), (3, 3, 4, 0.25)])      # pair 1: N-S twice, E-W once; pair 4: E-W only
            + _results(ORDINARY, [(1, 1, 2, 0.6), (2, 1, 3, 0.8)])
        ).write_parquet(published)
        for name, value in {
            "TOURNAMENT_AUGMENTED_PARQUET_FILE": published, "TOURNAMENT_CACHE_DIR": self.folder, "POSTMORTEM_CACHE_DIR": self.folder, "CACHE_DIR": self.folder,
            "_AUGMENTED_SESSION_CACHE": {}, "_AUGMENTED_SESSION_MISSES": {}, "_record_tournament_parquet_query": lambda *_args: None,
        }.items():
            patcher = patch.object(svc, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(server.app)

    def ask(self, route: str, player: str = "1000010", session: str = SESSION, **params):
        return self.client.get(f"/postmortems/{session}{route}", params={"player_id": player, **params}, headers=None if route == ".parquet" else CHAT)

    def boards(self, player: str, session: str = SESSION) -> list:
        answer = self.ask("/boards", player, session, columns="Board")
        self.assertEqual(answer.status_code, 200, answer.text)
        return [row["Board"] for row in answer.json()["rows"]]

    def assertSentence(self, detail: str) -> None:
        """The page's route and the routes of the chat tools say the same."""
        for route, params in ((".parquet", {}), ("/boards", {"columns": "Board"}), ("/schema", {}), ("/sql", {"sql": "SELECT Board FROM self"})):
            with self.subTest(route=route):
                answer = self.ask(route, **params)
                self.assertEqual((answer.status_code, answer.json()), (422, {"detail": detail, "hint": "unavailable_reason=both_directions"}))

    def test_one_sentence_with_the_result_over_all_boards(self) -> None:
        self.assertSentence(AVERAGE)
        (self.folder / "1000010.sessions.json").write_text(json.dumps([{"session_id": SESSION, "score": 51.25}]), encoding="utf-8")
        self.assertSentence(OFFICIAL)

    def test_a_stored_report_on_half_the_boards(self) -> None:
        """Built from ACBL's own page earlier: the session is not in the published file."""
        half = pl.DataFrame(_results("2601999-03L1-3", [(1, 1, 2, 0.75), (2, 1, 3, 0.5), (3, 2, 1, 0.75)]))
        half.with_columns(pl.lit(svc._POSTMORTEM_CACHE_VERSION).alias("_api_cache_version")).write_parquet(
            svc._postmortem_cache_file("2601999-03L1-3", "1000010"))
        self.assertEqual(self.ask(".parquet", session="2601999-03L1-3").json()["detail"], AVERAGE)

    def test_everybody_else_keeps_the_report(self) -> None:
        self.assertEqual(self.boards("1000040"), [3])
        self.assertEqual(self.boards("1000010", ORDINARY), [1, 2])
        self.assertEqual(self.ask(".parquet", "1000040").status_code, 200)

    def test_the_boards_stay_visible(self) -> None:
        everything = pl.read_parquet(io.BytesIO(self.ask(".parquet", "").content))
        self.assertEqual(everything["Board"].to_list(), [1, 2, 3, 3])

    def test_the_list_of_sessions_says_it(self) -> None:
        official = [{"session_id": SESSION, "date": "2026-01-03", "score": 51.25, "tournament_name": "Regional", "boards": True, "unavailable_reason": None}]
        for listing in ([], official):
            with self.subTest(listing=len(listing)):
                (self.folder / "1000010.sessions.json").write_text(json.dumps(listing), encoding="utf-8")
                rows = {row["session_id"]: row for row in self.client.get("/tournaments/players/1000010/sessions", headers=CHAT).json()["rows"]}
                self.assertEqual({key: rows[SESSION].get(key) for key in SHUT}, SHUT)
                self.assertEqual((rows[ORDINARY]["unavailable_reason"], rows[ORDINARY].get("no_report"), rows[SESSION]["boards"]), (None, None, True))

    def test_the_switch_brings_the_reports_back(self) -> None:
        with patch("acbl_both_ways.REPORTS_FOR_BOTH_DIRECTIONS", True):
            self.assertEqual(self.boards("1000010"), [1, 2])
            rows = self.client.get("/tournaments/players/1000010/sessions", headers=CHAT).json()["rows"]
            self.assertEqual([row["unavailable_reason"] for row in rows], [None, None])


if __name__ == "__main__":
    unittest.main()
