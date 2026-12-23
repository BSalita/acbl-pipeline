"""A browser-loaded ACBL page is cached and served instead of Playwright."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl

import acbl_club_api_service as svc


def _pad(html: str) -> str:
    return f"<!-- {'x' * 240} -->\n{html}"


CLUB_HTML = _pad(
    """
<html><body>
<div class="col-md-8"><h1>Test Club</h1></div>
<table><tr>
<td>09/26/2026</td>
<td><a href="/club-results/details/1513830">Friday</a></td>
</tr></table>
</body></html>
"""
)

PLAYER_HTML = _pad(
    """
<html><body><table><tr>
<td>09/26/2026</td>
<td><a href="/club-results/108571">Test Club</a></td>
<td><a href="/club-results/details/1513830">Friday</a></td>
<td>Open</td>
<td></td>
<td>62%</td>
</tr></table></body></html>
"""
)

SESSION_HTML = """
<html><body>
<result-details v-bind:data='{"id":993420,"club_id_number":"267096","event_name":"Friday Open","boards":[]}'></result-details>
</body></html>
"""


class _HandoffCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        folder = Path(self._tmp.name)
        self.cache = folder / "cache"
        self.archive = folder / "archive"
        for name, value in (
            ("CACHE_DIR", self.cache),
            ("WRITE_CACHE_DIR", self.cache),
            ("CACHE_ROOTS", [self.cache, self.archive]),
            ("POSTMORTEM_CACHE_DIR", self.cache / "_postmortems"),
            ("PARQUET_DIR", folder / "none"),
        ):
            target = patch.object(svc, name, value)
            target.start()
            self.addCleanup(target.stop)
        (self.cache / "_postmortems").mkdir(parents=True)
        history = patch.object(svc, "_historical_augmented_parquet", return_value=None)
        self.history = history.start()
        self.addCleanup(history.stop)


class AcblBrowserHandoffTests(_HandoffCase):
    def test_challenge_page_is_rejected(self) -> None:
        html = "<html><title>Just a moment...</title><p>Checking your browser</p></html>"
        with self.assertRaises(svc.ClubApiError) as caught:
            svc.ingest_browser_handoff("https://my.acbl.org/club-results/108571", html)
        self.assertEqual(caught.exception.status_code, 409)

    def test_club_page_is_served_without_playwright(self) -> None:
        saved = svc.ingest_browser_handoff(
            "https://my.acbl.org/club-results/108571", CLUB_HTML
        )
        self.assertEqual(saved["rows"], 1)
        self.assertEqual(saved["kind"], "club")

        def scrape(*_args, **_kwargs):
            raise AssertionError("playwright")

        with (
            patch.object(svc, "_club_games_from_parquet", return_value=[]),
            patch.object(svc, "_playwright_paginated_html", side_effect=scrape),
        ):
            table = svc.club_games("108571", refresh=True)
        self.assertEqual(table["meta"]["source"], "browser-handoff")
        self.assertEqual(table["rows"][0]["session_id"], "1513830")
        self.assertEqual(table["meta"]["club"]["club_name"], "Test Club")

    def test_fresh_club_page_leads_parquet_history(self) -> None:
        svc.ingest_browser_handoff("https://my.acbl.org/club-results/108571", CLUB_HTML)
        history = [
            {
                "session_id": "100",
                "date": "01/01/2020",
                "event_name": "Old",
                "club_id": "108571",
                "details_url": "https://my.acbl.org/club-results/details/100",
            }
        ]
        with patch.object(svc, "_club_games_from_parquet", return_value=history):
            table = svc.club_games("108571")
        self.assertEqual(table["meta"]["source"], "browser-handoff")
        self.assertEqual(
            [row["session_id"] for row in table["rows"]],
            ["1513830", "100"],
        )

    def test_stale_club_page_does_not_override_parquet(self) -> None:
        svc.ingest_browser_handoff("https://my.acbl.org/club-results/108571", CLUB_HTML)
        html_path = self.cache / "108571" / "108571.handoff.html"
        old = time.time() - svc.HANDOFF_TTL_S - 60
        os.utime(html_path, (old, old))
        history = [
            {
                "session_id": "100",
                "date": "01/01/2020",
                "event_name": "Old",
                "club_id": "108571",
            }
        ]
        with patch.object(svc, "_club_games_from_parquet", return_value=history):
            table = svc.club_games("108571")
        self.assertEqual(table["meta"]["source"], "parquet")
        self.assertEqual(table["rows"][0]["session_id"], "100")

    def test_player_page_is_served_without_playwright(self) -> None:
        saved = svc.ingest_browser_handoff(
            "https://my.acbl.org/club-results/my-results/2663279",
            PLAYER_HTML,
        )
        self.assertEqual(saved["kind"], "player")
        self.assertEqual(saved["rows"], 1)

        def scrape(*_args, **_kwargs):
            raise AssertionError("playwright")

        with (
            patch.object(svc, "_player_games_from_parquet", return_value=[]),
            patch.object(svc, "_playwright_paginated_html", side_effect=scrape),
        ):
            table = svc.player_games("2663279", refresh=True)
        self.assertEqual(table["meta"]["source"], "browser-handoff")
        self.assertEqual(table["rows"][0]["session_id"], "1513830")

    def test_session_page_skips_a_live_refetch(self) -> None:
        saved = svc.ingest_browser_handoff(
            "https://my.acbl.org/club-results/details/993420",
            SESSION_HTML,
        )
        self.assertEqual(saved["kind"], "session")
        self.assertEqual(saved["club_id"], "267096")

        def scrape(*_args, **_kwargs):
            raise AssertionError("playwright")

        with patch.object(
            svc, "get_club_results_details_data_playwright", side_effect=scrape
        ):
            data, cached, path = svc._fetch_session_json("993420", refresh=True)
        self.assertTrue(cached)
        self.assertEqual(data["event_name"], "Friday Open")
        self.assertEqual(path.name, "993420.data.json")

    def test_session_page_lets_a_club_postmortem_build(self) -> None:
        seen = {}

        def augmented(session_id, player_id=None, refresh=False, allow_build=True):
            seen["allow_build"] = allow_build
            raise svc.ClubApiError("stop", status_code=418)

        with patch.object(svc, "session_augmented_parquet", side_effect=augmented):
            with self.assertRaises(svc.ClubApiError):
                svc.postmortem_dataframe("993420", "2663279")
            self.assertFalse(seen["allow_build"])
            svc.ingest_browser_handoff(
                "https://my.acbl.org/club-results/details/993420",
                SESSION_HTML,
            )
            with self.assertRaises(svc.ClubApiError):
                svc.postmortem_dataframe("993420", "2663279")
        self.assertTrue(seen["allow_build"])


REAL = {"id": 993420, "club_id_number": "267096", "name": "Friday Open", "score": "real"}
INVENTED = {**REAL, "score": "invented"}


def _no_browser(*_args, **_kwargs):
    raise AssertionError("playwright")


class HandedOverPagesAreGuestsTests(_HandoffCase):
    """A page from a browser fills a gap; it never replaces what we have ourselves."""

    def _hand_over(self, data: dict, session_id: str = "993420") -> dict:
        page = f"<result-details v-bind:data='{json.dumps(data)}'></result-details>"
        return svc.ingest_browser_handoff(f"https://my.acbl.org/club-results/details/{session_id}", page)

    def _own_file(self, root: Path, data: dict = REAL) -> Path:
        path = root / "267096" / "details" / "993420.data.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def _files(self) -> list:
        return sorted(p.relative_to(self.cache.parent).as_posix() for p in self.cache.parent.rglob("*") if p.is_file())

    def _age(self, path: Path, seconds: float = svc.HANDOFF_TTL_S + 60) -> None:
        old = time.time() - seconds
        os.utime(path, (old, old))

    def _refused(self, data: dict) -> None:
        with self.assertRaises(svc.ClubApiError) as caught:
            self._hand_over(data)
        self.assertEqual(caught.exception.status_code, 422, data)
        self.assertEqual(self._files(), [])

    def test_the_numbers_of_the_page_must_fit(self) -> None:
        for page_id in (993421, "993421", "0993420", {"a": 1}, None, ""):
            self._refused({**REAL, "id": page_id})
        for club in ("../../outside", "..", "267096/..", "C:/outside", "267096\n", "_handoff", "\u0662", "9" * 40, "", None, [1],
                     "../../acbl-stage/club-results-recent/267096"):
            self._refused({**REAL, "club_id_number": club})

    def test_our_own_copy_wins_over_right_numbers_with_invented_results(self) -> None:
        for root in (self.cache, self.archive):
            path = self._own_file(root)
            before = path.read_bytes()
            self.assertIn("saved already", self._hand_over(INVENTED)["message"])
            with patch.object(svc, "get_club_results_details_data_playwright", side_effect=_no_browser):
                for refresh in (False, True):
                    data, _cached, used = svc._fetch_session_json("993420", refresh=refresh)
                    self.assertEqual((data["score"], used), ("real", path))
            self.assertEqual(path.read_bytes(), before)  # the file itself, in the cache and in the archive
            self.assertFalse(svc._session_handoff_copy("993420").exists())
            path.unlink()

    def test_our_own_copy_wins_when_it_comes_later(self) -> None:
        self._hand_over(INVENTED)
        self.assertEqual(svc._fetch_session_json("993420")[0]["score"], "invented")
        self._own_file(self.archive)
        self.assertEqual(svc._fetch_session_json("993420")[0]["score"], "real")

    def test_a_game_of_the_history_is_not_stored_again(self) -> None:
        self.history.return_value = (b"", {})
        self.assertIn("saved already", self._hand_over(INVENTED)["message"])
        self.assertEqual(self._files(), ["cache/_handoff/993420.session"])

    def test_a_page_of_an_unknown_game_is_used_for_a_while(self) -> None:
        self._hand_over(REAL)
        self.assertEqual(self._files(), ["cache/_handoff/993420.data.json", "cache/_handoff/993420.session"])
        with patch.object(svc, "get_club_results_details_data_playwright", side_effect=_no_browser):
            data, cached, path = svc._fetch_session_json("993420", refresh=True)
        self.assertEqual((data, cached), (REAL, True))
        self.assertEqual(svc.session_raw_with_source("993420")[1], "browser handoff")
        # It is not one of our files: not counted, not listed, not searched.
        self.assertEqual((svc.cached_session_count(), svc._games_from_cached_details("267096")), (0, []))
        self._age(path)
        with self.assertRaises(svc.ClubApiError):
            svc._fetch_session_json("993420", allow_live=False)
        self._hand_over({**REAL, "id": 5}, "5")  # the next page clears the old ones away
        self.assertFalse(path.exists())

    def _postmortem(self, player: str = "2663279", refresh: bool = False):
        """Value of the built postmortem, how often it was built so far."""
        payload, _meta = svc.session_augmented_parquet("993420", player_id=player, refresh=refresh)
        return pl.read_parquet(payload)["Score_From"][0], self.builds

    def _building(self):
        self.builds = 0

        def frames(session_id, refresh=False, allow_live=True):
            data, cached, path = svc._fetch_session_json(session_id, refresh=refresh, allow_live=False)
            source = svc.HANDOFF_SOURCE if path == svc._session_handoff_copy(session_id) else "cache"
            return {"x": pl.DataFrame({"Score_From": [data["score"]]})}, {"source": source}

        def build(tables, player_id, **_kwargs):
            self.builds += 1
            return tables["x"].with_columns(pl.lit(player_id).alias("Player_ID_N"))

        return patch.multiple(svc, session_dataframes=frames, build_club_postmortem=build)

    def test_a_postmortem_of_a_handed_over_page_goes_with_the_page(self) -> None:
        with self._building():
            self._hand_over(INVENTED)
            self.assertEqual(self._postmortem(), ("invented", 1))
            self.assertEqual(self._postmortem(), ("invented", 1))  # kept meanwhile
            self.assertEqual(list((self.cache / "_postmortems").iterdir()), [])  # but not among ours
            self._own_file(self.archive)
            self.assertEqual(self._postmortem(), ("real", 2))
            self.assertEqual(self._postmortem(), ("real", 2))
            self.assertEqual([p.name for p in (self.cache / "_postmortems").iterdir()], ["993420-2663279.parquet"])
            self._hand_over(INVENTED)
            self.assertEqual(self._postmortem(refresh=True)[0], "real")

    def test_a_page_sent_again_gives_a_new_postmortem(self) -> None:
        with self._building():
            self._hand_over({**REAL, "score": "first"})
            self.assertEqual(self._postmortem(), ("first", 1))
            self._age(svc._handoff_postmortem_file("993420", "2663279"), 5)
            self._hand_over({**REAL, "score": "second"})
            self.assertEqual(self._postmortem(), ("second", 2))

    # --- lists ---------------------------------------------------------------------------

    def _club_list(self, history: list) -> dict:
        with (
            patch.object(svc, "_club_games_from_parquet", return_value=history),
            patch.object(svc, "_playwright_paginated_html", side_effect=_no_browser),
        ):
            return svc.club_games("108571")

    def test_a_club_page_adds_games_and_changes_none(self) -> None:
        page = CLUB_HTML.replace("</table>", """<tr><td>01/01/2031</td>
            <td><a href="/club-results/details/100">Changed</a></td></tr><tr><td>01/01/2031</td>
            <td><a href="/club-results/details/200">Changed too</a></td></tr></table>""").replace(
            "<h1>Test Club</h1>", "<h1>Other name</h1><a href='https://example.org/other'>x</a>")
        history = [{"session_id": "100", "date": "2020-01-01", "event_name": "Old", "club_id": "108571", "club_name": "Our name"}]
        own = self.cache / "108571" / "108571.games.json"
        own.parent.mkdir(parents=True)
        own.write_text(json.dumps({"info": {"club_id": "108571", "club_name": "Our name"}, "complete": True, "games": [
            {"session_id": "200", "date": "12/20/2026", "event_name": "From our own list", "club_id": "108571"}]}), encoding="utf-8")
        before = own.read_bytes()
        svc.ingest_browser_handoff("https://my.acbl.org/club-results/108571", page)
        table = self._club_list(history)
        self.assertEqual([(r["session_id"], r["event_name"]) for r in table["rows"]],
                         [("1513830", "Friday"), ("100", "Old"), ("200", "From our own list")])
        self.assertEqual(table["meta"]["club"], {"club_id": "108571", "club_name": "Our name"})
        self.assertEqual(own.read_bytes(), before)
        # Afterwards our own list is what it was.
        self._age(self.cache / "108571" / "108571.handoff.html")
        self.assertEqual([r["session_id"] for r in self._club_list([])["rows"]], ["200"])

    def test_a_player_page_adds_games_and_changes_none(self) -> None:
        page = PLAYER_HTML.replace("</table>", """<tr><td>01/01/2020</td><td><a href="/club-results/108571">Test Club</a></td>
            <td><a href="/club-results/details/100">Old</a></td><td>Open</td><td></td><td>99%</td></tr></table>""")
        history = [{"session_id": "100", "date": "2020-01-01", "event": "Old", "score": "48%"}]
        svc.ingest_browser_handoff("https://my.acbl.org/club-results/my-results/2663279", page)
        with patch.object(svc, "_player_games_from_parquet", return_value=history):
            rows = svc.player_games("2663279")["rows"]
        self.assertEqual([(r["session_id"], r["score"]) for r in rows], [("1513830", "62%"), ("100", "48%")])
        self.assertFalse((self.cache / "_players" / "2663279.games.json").exists())

    def test_a_list_that_an_earlier_version_saved_from_a_page_is_not_used(self) -> None:
        path = self.cache / "_players" / "2663279.games.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"games": [{"session_id": "7"}], "complete": False, "handoff": True}), encoding="utf-8")
        with (
            patch.object(svc, "_playwright_paginated_html", side_effect=svc.ClubApiError("blocked", status_code=502)),
            self.assertRaises(svc.ClubApiError),
        ):
            svc.player_games("2663279")


class HistoricalSessionMissTests(unittest.TestCase):
    def test_absent_session_is_scanned_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            monolith = Path(tmp) / "augmented.parquet"
            monolith.write_bytes(b"x")
            with (
                patch.object(svc, "AUGMENTED_PARQUET_FILE", monolith),
                patch.object(svc, "_AUGMENTED_SESSION_MISSES", {}),
                patch.object(svc, "_record_club_parquet_query"),
                patch.object(
                    svc, "_scan_historical_session", return_value=None
                ) as scan,
            ):
                self.assertIsNone(svc._historical_augmented_parquet("777"))
                self.assertIsNone(svc._historical_augmented_parquet("777"))
                self.assertIsNone(svc._historical_postmortem_lazy("777"))
        self.assertEqual(scan.call_count, 1)


class HandedPagesAndOurTablesTests(_HandoffCase):
    """A game that only our tables hold (no boards here), written as small parquet files."""

    def setUp(self) -> None:
        super().setUp()
        folder = Path(self._tmp.name) / "tables"
        folder.mkdir()
        for name, row in (
            ("events", {"id": "993420", "club_id_number": "267096", "name": "Friday", "start_date": "09/26/2024",
                        "club_name": "Test Club", "type": "PAIRS", "board_scoring_method": "MATCH_POINTS"}),
            ("sessions", {"id": "1", "event_id": "993420"}),
            ("sections", {"id": "2", "session_id": "1"}),
            ("pair_summaries", {"id": "3", "section_id": "2", "percentage": "58.18"}),
        ):
            pl.DataFrame([row]).write_parquet(folder / f"{name}.parquet")

        def scan(name: str):
            path = folder / f"{name}.parquet"
            return pl.scan_parquet(path) if path.is_file() else None

        tables = patch.object(svc, "_parquet_scan", scan)
        tables.start()
        self.addCleanup(tables.stop)

    @staticmethod
    def _page(percentage: str, club: str = "267096") -> str:
        pair = {"id": 3, "percentage": percentage}
        data = {"id": 993420, "club_id_number": club, "sessions": [{"sections": [{"pair_summaries": [pair]}]}]}
        return _pad(f"<script>var data = {json.dumps(data)};</script>")

    def test_a_page_must_agree_with_the_saved_scores(self) -> None:
        url = "https://my.acbl.org/club-results/details/993420"
        for html in (self._page("11.11"), self._page("58.18", club="5")):
            with self.assertRaises(svc.ClubApiError) as caught:
                svc.ingest_browser_handoff(url, html)
            self.assertEqual(caught.exception.status_code, 422)
        self.assertIsNone(svc._fresh_session_handoff_path("993420"))
        self.assertTrue(svc.ingest_browser_handoff(url, self._page("58.18"))["ok"])
        self.assertIsNotNone(svc._fresh_session_handoff_path("993420"))

    def test_a_list_page_adds_no_saved_game_of_others_and_no_foreign_address(self) -> None:
        link = '<tr><td>12/31/2026</td><td>C</td><td><a href="{}/club-results/details/{}">E</a></td></tr>'
        html = _pad("<table>" + link.format("", 993420) + link.format("@x.example", 7) + "</table>")
        for url, read in (
            ("https://my.acbl.org/club-results/108571", lambda: svc.club_games("108571")),
            ("https://my.acbl.org/club-results/my-results/2663279", lambda: svc.player_games("2663279")),
        ):
            svc.ingest_browser_handoff(url, html)
            (row,) = read()["rows"]
            self.assertEqual(row["session_id"], "7")
            self.assertEqual(row["details_url"], "https://my.acbl.org/club-results/details/7")
            self.assertEqual(row["listing_source"], "browser handoff")


class HandedPageFilesTests(_HandoffCase):
    def test_only_plain_numbers_are_ids(self) -> None:
        for ident in ("0993420", "9" * 13, "\u0661\u0662"):
            with self.assertRaises(svc.ClubApiError) as caught:
                svc.ingest_browser_handoff(f"https://my.acbl.org/club-results/details/{ident}", SESSION_HTML)
            self.assertEqual(caught.exception.status_code, 400)

    def test_a_long_page_without_results_is_read_at_once(self) -> None:
        began = time.monotonic()
        self.assertIsNone(svc.session_details_from_html("var data={" * 100_000))
        self.assertLess(time.monotonic() - began, 10)

    def test_files_are_compact_limited_in_total_and_removed(self) -> None:
        url = "https://my.acbl.org/club-results/details/993420"
        svc.ingest_browser_handoff(url, SESSION_HTML)
        svc.ingest_browser_handoff("https://my.acbl.org/club-results/108571", CLUB_HTML)
        self.assertNotIn("\n", svc._session_handoff_copy("993420").read_text(encoding="utf-8"))
        with patch.object(svc, "HANDOFF_MAX_TOTAL_BYTES", 10), self.assertRaises(svc.ClubApiError) as caught:
            svc.ingest_browser_handoff(url, SESSION_HTML)
        self.assertEqual(caught.exception.status_code, 503)
        old = time.time() - svc.HANDOFF_TTL_S - 60
        for path in [p for p in self.cache.rglob("*") if p.is_file()]:
            os.utime(path, (old, old))
        self.assertEqual(svc._drop_old_handoffs(), 0)
        self.assertEqual([p for p in self.cache.rglob("*") if p.is_file()], [])
