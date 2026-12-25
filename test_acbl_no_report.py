"""A club game that has no report answers with one sentence that says why, on the page and in the chat tools."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import polars as pl
from fastapi.testclient import TestClient

import acbl_club_api_server as server
import acbl_club_api_service as svc
from test_acbl_results_columns import SESSION

CHAT = {"X-ACBL-History-Only": "1"}
WHY = "There is no report for this game: "
ONE_WINNER = (WHY + "in a one-winner (Howell) game, pairs sit both North-South and East-West, and a report covers only one direction. "
              "ACBL's official result is 50.00%.")
NO_HANDS = WHY + "ACBL does not have the hands, and a report needs them. ACBL's official result is 50.00%."


class NoReportTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.live = None        # what my.acbl.org would answer
        self.asked = 0          # how often it was asked
        for name, value in {
            "CACHE_DIR": self.folder, "WRITE_CACHE_DIR": self.folder, "CACHE_ROOTS": (self.folder,), "POSTMORTEM_CACHE_DIR": self.folder,
            "PARQUET_DIR": self.folder / "lists", "_SESSION_DF_CACHE": {}, "NAV_SLEEP_SECONDS": 0, "SCRAPE_LOCK_WAIT_S": 0, "_ASKED_AGAIN": {},
            "_historical_augmented_parquet": lambda _sid: None, "_historical_postmortem_lazy": lambda _sid: None,
            "_parquet_scan": lambda name: pl.scan_parquet(path) if (path := self.folder / "lists" / f"{name}.parquet").is_file() else None,
            "get_club_results_details_data_playwright": self._acbl,
        }.items():
            self._patch(patch.object(svc, name, value))
        self._patch(patch("acbl_recent_update.remember_session_json"))
        self.client = TestClient(server.app)

    def _patch(self, patcher) -> None:
        patcher.start()
        self.addCleanup(patcher.stop)

    def _acbl(self, *_args, **_kwargs):
        self.asked += 1
        return self.live() if callable(self.live) else self.live

    def _save(self, page: dict, folder: str = ".") -> Path:
        path = self.folder / folder / "267096" / "details" / "777001.data.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(page), encoding="utf-8")
        return path

    def _lists(self, direction: bool, hand_record: str, **change) -> None:
        """ACBL's lists of the game, as on the live server: without boards, results and hands."""
        page = {**copy.deepcopy(SESSION), **change}
        game = page["sessions"][0]
        section = game["sections"][0]
        pairs = [{**pair, "direction": pair["direction"] if direction else None} for pair in section["pair_summaries"]]
        (self.folder / "lists").mkdir(exist_ok=True)
        for name, rows in {
            "events": [page], "sessions": [{**game, "hand_record_id": hand_record}], "sections": [section], "pair_summaries": pairs,
            "players": [player for pair in pairs for player in pair["players"]],
        }.items():
            rows = [{key: None if value is None else str(value) for key, value in row.items() if not isinstance(value, (dict, list))} for row in rows]
            pl.DataFrame(rows).write_parquet(self.folder / "lists" / f"{name}.parquet")

    def assertAnswer(self, detail: str, reason: str, status: int = 422) -> None:
        """The page's route and the routes of the chat tools say the same."""
        for path, headers, params in (
            (".parquet", None, {}), (".parquet", CHAT, {}), ("/boards", CHAT, {}), ("/schema", CHAT, {}), ("/sql", CHAT, {"sql": "SELECT Board FROM self"}),
        ):
            with self.subTest(path=path, chat=headers is not None):
                answer = self.client.get(f"/postmortems/777001{path}", params={"player_id": "1000001", **params}, headers=headers)
                self.assertEqual((answer.status_code, answer.json()), (status, {"detail": detail, "hint": f"unavailable_reason={reason}"}))

    def test_a_saved_page_without_the_hands(self) -> None:
        page = copy.deepcopy(SESSION)
        page["sessions"][0]["hand_records"] = []
        self._save(page)
        self.assertAnswer(NO_HANDS, "no_deals")

    def _aged(self, file: Path, hours: float = 20) -> str:
        """Make a file that old. Returns its day."""
        saved = datetime.now() - timedelta(hours=hours)
        os.utime(file, (saved.timestamp(), saved.timestamp()))
        return f"{saved:%B} {saved.day}, {saved.year}."

    def _game(self, hands: bool = False, days: int = 3, **change) -> dict:
        """The test game, played that many days ago."""
        page = {**copy.deepcopy(SESSION), "start_date": str(date.today() - timedelta(days=days)), **change}
        game = page["sessions"][0]
        game["hand_records"] = [{**game["hand_records"][0], "board_record_string": "the deal"}] if hands else []
        return page

    def _ask(self, player: str = "1000001", headers=None, path: str = ".parquet"):
        answer = self.client.get(f"/postmortems/777001{path}", params={"player_id": player}, headers=headers)
        return "a report" if answer.status_code == 200 else answer.json()["detail"]

    def test_the_hands_came_after_the_page_was_saved(self) -> None:
        """An old page of a recent game is read again before the sentence is given."""
        day = self._aged(self._save(self._game()))
        self.assertEqual(self._ask(headers=CHAT), f"{NO_HANDS} ACBL's page was last read on {day}")       # the chat tools never ask ACBL
        self.live = self._game(hands=True)
        with patch.object(svc, "build_club_postmortem", return_value=pl.DataFrame({"Board": [1]})) as build:
            self.assertEqual(self._ask(), "a report")
        self.assertEqual(build.call_args.args[0]["hand_records"].height, 1)
        self.assertEqual(self.asked, 1)
        # The new page is saved: for the partner's request, too, the hands are there.
        self.assertIn("absent from historical augmented parquet", self._ask("1000003", CHAT, "/boards"))

    def test_the_hands_are_still_missing(self) -> None:
        self._aged(self._save(self._game()))
        self.live = self._game()
        self.assertEqual((self._ask(), self._ask("1000003"), self._ask(headers=CHAT)), (NO_HANDS,) * 3)
        self.assertEqual(self.asked, 1)

    def test_acbl_does_not_answer(self) -> None:
        """Then the sentence says of which day the page is, and ACBL is not asked again in the same visit."""
        def out_of_reach():
            raise RuntimeError("blocked")

        for live in (None, out_of_reach):
            svc._ASKED_AGAIN.clear()
            self.asked, self.live = 0, live
            page = self._save(self._game())
            day = self._aged(page)
            with self.subTest(live=live):
                self.assertEqual((self._ask(), self._ask()), (f"{NO_HANDS} ACBL's page was last read on {day}",) * 2)
                self.assertEqual(self.asked, 1)
                self.assertEqual(json.loads(page.read_text(encoding="utf-8")), self._game())      # nothing in place of the saved page

    def test_acbl_answers_late(self) -> None:
        """The visitor gets the sentence after the time limit. What comes later is there for the next visit."""
        go_on, day = threading.Event(), self._aged(self._save(self._game()))

        def slow() -> dict:
            go_on.wait(20)
            return self._game(hands=True)

        self.live = slow
        self._patch(patch.object(svc, "SCRAPE_RESULT_WAIT_S", 0.1))
        self.assertEqual(self._ask(), f"{NO_HANDS} ACBL's page was last read on {day}")
        go_on.set()
        with svc._SCRAPE_LOCK:      # the fetch holds it to its end
            pass
        with patch.object(svc, "build_club_postmortem", return_value=pl.DataFrame({"Board": [1]})):
            self.assertEqual(self._ask(), "a report")
        self.assertEqual(self.asked, 1)

    def test_when_acbl_is_not_asked_again(self) -> None:
        self.live = self._game(hands=True)
        for what, page, hours, expected in (
            ("a new page", self._game(), 2, NO_HANDS),
            ("an old game", self._game(days=31), 700, NO_HANDS),
            ("a one-winner game", self._game(hands=True, winner_type=1), 20, ONE_WINNER),
            ("a team game", self._game(type="TEAMS"), 20, WHY + "it is a team game, and reports are made for pair games only."),
        ):
            if what == "a one-winner game":
                for pair in page["sessions"][0]["sections"][0]["pair_summaries"]:
                    pair["direction"] = None
            self._aged(self._save(page), hours)
            with self.subTest(what=what):
                self.assertEqual((self._ask(), self._ask(headers=CHAT), self.asked), (expected, expected, 0))

    def test_a_recent_game_known_from_the_lists(self) -> None:
        self._lists(direction=True, hand_record="SHUFFLE", start_date=f"{date.today() - timedelta(days=3):%m/%d/%Y}")
        day = self._aged(self.folder / "lists" / "events.parquet")
        self.assertEqual(self._ask(), f"{NO_HANDS} ACBL's lists were last read on {day}")
        svc._ASKED_AGAIN.clear()
        self.live = self._game(hands=True)
        with patch.object(svc, "build_club_postmortem", return_value=pl.DataFrame({"Board": [1]})):
            self.assertEqual(self._ask(), "a report")

    def test_two_saved_pages(self) -> None:
        """Our own and the one of the last data run: the newer one counts."""
        self._patch(patch.object(svc, "CACHE_ROOTS", (self.folder / "own", self.folder / "run")))
        for lists in (False, True):         # found by the club's number in the lists, or by looking into the folders
            if lists:
                self._lists(direction=True, hand_record="5")
            for older, newer in (("own", "run"), ("run", "own")):
                self._aged(self._save(self._game(), older))
                self._save(self._game(hands=True), newer)
                with self.subTest(lists=lists, newer=newer):
                    self.assertIn("absent from historical augmented parquet", self._ask(headers=CHAT, path="/boards"))

    def test_a_page_that_comes_from_acbl_now(self) -> None:
        self.live = copy.deepcopy(SESSION)
        self.live["sessions"][0]["hand_records"] = []
        answer = self.client.get("/postmortems/777001.parquet", params={"player_id": "1000001"})
        self.assertEqual((answer.status_code, answer.json()["detail"]), (422, NO_HANDS))

    def test_a_team_game(self) -> None:
        page = copy.deepcopy(SESSION)
        page["type"] = "TEAMS"
        del page["sessions"][0]["sections"]
        self._save(page)
        self.assertAnswer(WHY + "it is a team game, and reports are made for pair games only.", "not_a_pair_game")

    def test_a_past_game_known_from_the_lists(self) -> None:
        """Neither its page nor its results are here, and nothing is fetched."""
        self._lists(direction=True, hand_record="SHUFFLE")
        self.assertAnswer(NO_HANDS, "no_deals")
        self._lists(direction=False, hand_record="5")
        self.assertAnswer(ONE_WINNER, "one_winner")

    def test_half_a_report_that_is_stored(self) -> None:
        """Pair 1 is listed N-S. On board 2 it sits E-W, where its names are missing."""
        rows = [{
            "Board": board, "section_name": "A", "winner_type": winners, "Pair_Number_NS": ns, "Pair_Number_EW": ew,
            "direction_NS": "NS" if ns == 1 else None, "direction_EW": "EW" if ew == 2 else None,
            "percentage_NS": "50.00", "percentage_EW": "50.00", "Declarer_Direction": "N", "Declarer_ID": None,
            **{f"Player_ID_{seat}": number if listed else None for seat, number, listed in (
                ("N", "1000001", ns == 1), ("S", "1000002", ns == 1), ("E", "1000003", ew == 2), ("W", "1000005", ew == 2))},
            **{f"Player_Name_{seat}": f"Player {seat}" for seat in "NESW"},
        } for winners in (1, 2) for board, ns, ew in ((1, 1, 2), (2, 2, 1))]
        file = self.folder / "777001-1000001.parquet"
        pl.DataFrame(rows[:2]).write_parquet(file)
        self.assertAnswer(ONE_WINNER, "one_winner")
        self.assertTrue(file.is_file())
        pl.DataFrame(rows[2:]).write_parquet(file)     # two winners, one round with the sides switched: the report stays
        answer = self.client.get("/postmortems/777001/boards", params={"player_id": "1000001", "columns": "Board"}, headers=CHAT)
        self.assertEqual(answer.json()["rows"], [{"Board": 1}])

    def test_a_past_game_that_the_lists_say_nothing_about(self) -> None:
        self._lists(direction=True, hand_record="5")
        answer = self.client.get("/postmortems/777001/boards", params={"player_id": "1000001"}, headers=CHAT)
        self.assertEqual((answer.status_code, answer.json()["detail"]), (404, "Session 777001 is absent from historical augmented parquet and API cache"))


if __name__ == "__main__":
    unittest.main()
