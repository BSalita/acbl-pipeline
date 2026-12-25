from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from acbl_club_download_to_json import _is_cloudflare_challenge, _wait_through_cloudflare
from acbl_tournament_live_download import (
    build_session_payload,
    download_sessions_from_web,
    parse_events_page,
    parse_handrecords_page,
    parse_scorecard,
    parse_tournament_list,
    split_session_id,
)

EVENTS_HTML = """
<table id="events">
<tr role="row"><th>Date</th></tr>
<tr role="row" class="odd">
  <td class="sorting_1">04/11/2026</td><td>Saturday</td>
  <td class="sorting_2">Open Swiss Teams</td><td class="sorting_3">10:00 am</td><td></td>
  <td class="links"><a href="/event/2604346/1101/2/recap">Recaps</a></td>
</tr>
<tr role="row" class="even">
  <td>04/10/2026</td><td>Friday</td><td>Open Pairs</td><td>10:00 am</td><td></td>
  <td class="links">
    <a href="/event/2604346/1001/1/summary">Summary</a>
    <a href="/handrecords/2604346/04101000">Hands</a>
  </td>
</tr>
<tr role="row">
  <td>04/10/2026</td><td>Friday</td><td>Open Pairs</td><td>3:00 pm</td><td></td>
  <td><a href="/event/2604346/1001/2/recap">Recaps</a></td>
</tr>
</table>
"""

HAND_HTML = """
<div id="board-1" class="board">
  <div class="board-data"><span>Dlr: N</span><span>Vul: None</span></div>
  <div class="hand">
    <span class=""><span class="spades symbol"></span> J 9 8 6 3 2</span>
    <span class=""><span class="hearts symbol"></span> 3</span>
    <span class=""><span class="diams symbol"></span> 10 5</span>
    <span class=""><span class="clubs symbol"></span> A J 10 6</span>
  </div>
  <div class="hand middle">
    <div class="inner-slice left">
      <span class=""><span class="spades symbol"></span> Q</span>
      <span class=""><span class="hearts symbol"></span> J 10</span>
      <span class=""><span class="diams symbol"></span> A K Q 9 8 6 4 2</span>
      <span class=""><span class="clubs symbol"></span> 8 3</span>
    </div>
    <div class="inner-slice right">
      <span class=""><span class="spades symbol"></span> A 10 4</span>
      <span class=""><span class="hearts symbol"></span> A K 8 4</span>
      <span class=""><span class="diams symbol"></span> J 7 3</span>
      <span class=""><span class="clubs symbol"></span> 9 5 2</span>
    </div>
  </div>
  <div class="hand">
    <span class=""><span class="spades symbol"></span> K 7 5</span>
    <span class=""><span class="hearts symbol"></span> Q 9 7 6 5 2</span>
    <span class=""><span class="diams symbol"></span> \u2014</span>
    <span class=""><span class="clubs symbol"></span> K Q 7 4</span>
  </div>
  <div class="double-dummy">
    <span>NS:  3<span class="clubs symbol"></span>  2<span class="hearts symbol"></span>  4<span class="spades symbol"></span>
      <div class="reverse"><span class="diams symbol"></span>2</div>
      <div class="reverse">NT2</div></span>
    <span>EW:  5<span class="diams symbol"></span> 3NT
      <div class="reverse"><span class="clubs symbol"></span>4/3</div>
      <div class="reverse"><span class="hearts symbol"></span>5</div>
      <div class="reverse"><span class="spades symbol"></span>3</div></span>
  </div>
  <div class="par-score"><span>-100 5S*-NS-1</span></div>
  <div class="bid-section"></div>
</div>
"""

RECAP_HTML = """
<h1>Apr 10, 2026 - Friday 10:00 am</h1>
<h2>Open Pairs Scores</h2>
<a href="/handrecords/2604346/04101000">Hands</a>
<a href="/event/2604346/1001/1/scores/A/N/1">NS</a>
<a href="/event/2604346/1001/1/scores/A/E/7">EW</a>
"""

SCORE_NS = """
<h4 title="3402819 | 4692195"><span class="orange-text">1NS</span> - Susan McCoy &amp; Ingeborg Dickerson</h4>
<table class="tablesorter scorecard">
<tr>
  <td><a href="https://www.bridgebase.com/tools/handviewer.html?b=15&amp;p={Optimal Contract: -100 5%21Sx-NS-1}">Play</a></td>
  <td><a href="/event/2604346/1001/1/board-detail/A?board_num=15">15</a></td>
  <td> 4<span class="spades symbol contract"></span>x</td>
  <td>S</td><td>790</td><td></td><td>11.5</td><td>96</td>
  <td class="vs" title="5006279 | 3391809">7 - Daryl Sallaz - Tony Cardoni</td>
</tr>
</table>
"""

SCORE_EW = """
<h4 title="5006279 | 3391809"><span>7EW</span> - Daryl Sallaz &amp; Tony Cardoni</h4>
<table class="tablesorter scorecard">
<tr>
  <td><a href="https://www.bridgebase.com/tools/handviewer.html?b=15">Play</a></td>
  <td><a href="/event/2604346/1001/1/board-detail/A?board_num=15">15</a></td>
  <td> 4<span class="spades symbol contract"></span>x</td>
  <td>S</td><td></td><td>-790</td><td>0.5</td><td>4</td>
  <td class="vs" title="3402819 | 4692195">1 - Susan McCoy - Ingeborg Dickerson</td>
</tr>
</table>
"""


class LiveTournamentParseTests(unittest.TestCase):
    def test_split_session_id(self) -> None:
        self.assertEqual(split_session_id("2604346-1001-1"), ("2604346", "1001", 1))
        self.assertEqual(split_session_id("NABC262-OSHL-2"), ("NABC262", "OSHL", 2))

    def test_events_page_groups_sessions(self) -> None:
        events = {event["id"]: event for event in parse_events_page(EVENTS_HTML, "2604346")}
        self.assertEqual(events["2604346-1001"]["session_count"], 2)
        self.assertEqual(events["2604346-1001"]["start_date"], "2026-04-10")
        self.assertEqual(events["2604346-1001"]["game_type"], "Pairs")
        self.assertEqual(events["2604346-1101"]["game_type"], "Teams")
        self.assertEqual(events["2604346-1101"]["session_count"], 2)

    def test_hand_and_scorecard_match_api_fields(self) -> None:
        hand = parse_handrecords_page(HAND_HTML, box_number="04101000")[0]
        self.assertEqual(hand["north_spades"], "J 9 8 6 3 2")
        self.assertEqual(hand["south_diamonds"], "-----")
        self.assertEqual(hand["dealer"], "North")
        self.assertEqual(hand["vulnerability"], "None")
        self.assertEqual(hand["double_dummy_north_south"], "3C D2 2H 4S NT2")
        self.assertEqual(hand["double_dummy_east_west"], "C4/3 5D H5 S3 3NT")

        card = parse_scorecard(SCORE_NS, page_url="/event/2604346/1001/1/scores/A/N/1")
        row = card["rows"][0]
        self.assertEqual(row["contract"], "4Sx")
        self.assertEqual(row["declarer"], "S")
        self.assertEqual(row["score"], 790)
        self.assertEqual(row["orientation"], "N-S")
        self.assertEqual(row["pair_acbl"], [3402819, 4692195])
        self.assertEqual(row["opponent_pair_names"], ["Daryl Sallaz", "Tony Cardoni"])

    def test_a_star_marks_the_scores_of_a_one_winner_pair_sitting_e_w(self) -> None:
        """All pairs of such a section have an N in their address."""
        url = "/event/2604346/1001/1/scores/A/N/7"
        for minus, plus, contract, expected in (
            ("-790*", "", "4", ("E-W", "-790*")),
            ("", "100*", "4", ("E-W", "100*")),
            ("-790", "", "4", ("N-S", -790)),
            ("", "", "", ("N-S", "PASS")),
        ):
            page = SCORE_EW.replace("<td></td><td>-790</td>", f"<td>{plus}</td><td>{minus}</td>")
            if not contract:
                page = page.replace('4<span class="spades symbol contract"></span>x', "")
            with self.subTest(minus=minus, plus=plus):
                row = parse_scorecard(page, page_url=url)["rows"][0]
                self.assertEqual((row["orientation"], row["score"]), expected)

    def test_session_payload_has_both_orientations(self) -> None:
        payload = build_session_payload(
            "2604346-1001-1",
            RECAP_HTML,
            HAND_HTML,
            [
                ("/event/2604346/1001/1/scores/A/N/1", SCORE_NS),
                ("/event/2604346/1001/1/scores/A/E/7", SCORE_EW),
            ],
            tournament_name="Ontario Sectional",
        )
        assert payload is not None
        self.assertEqual(payload["id"], "2604346-1001-1")
        self.assertEqual(payload["start_date"], "20260410")
        self.assertEqual(payload["handrecord"][0]["double_dummy_par_score"], "-100 5S*-NS-1")
        boards = payload["sections"][0]["board_results"]
        self.assertEqual(sorted(row["orientation"] for row in boards), ["E-W", "N-S"])
        self.assertEqual(boards[0]["contract"], "4Sx")

    def test_webpage_download_skips_404_and_writes_json(self) -> None:
        pages = {
            "/event/2604346/1001/1/recap": RECAP_HTML,
            "/handrecords/2604346/04101000": HAND_HTML,
            "/event/2604346/1001/1/scores/A/N/1": SCORE_NS,
            "/event/2604346/1001/1/scores/A/E/7": SCORE_EW,
            "/event/2604346/1001/2/recap": "<html><title>404 Not Found</title>A 404 error occurred</html>",
        }

        def fetch(url: str) -> str:
            path = url
            if "://" in url:
                path = "/" + url.split("/", 3)[-1]
            return pages[path]

        with tempfile.TemporaryDirectory() as tmp:
            stats = download_sessions_from_web(
                ["2604346-1001-2", "2604346-1001-1"],
                Path(tmp),
                fetch=fetch,
            )
            written = json.loads((Path(tmp) / "2604346-1001-1.session.json").read_text(encoding="utf-8"))
        self.assertEqual(stats.written, 1)
        self.assertEqual(stats.unavailable, 1)
        self.assertEqual(stats.errors, 0)
        self.assertFalse(stats.failed())
        self.assertEqual(written["sections"][0]["board_results"][0]["match_points"], 0.5)

    def test_aborted_navigation_skips_session_and_continues(self) -> None:
        pages = {
            "/event/2604346/1001/1/recap": RECAP_HTML,
            "/handrecords/2604346/04101000": HAND_HTML,
            "/event/2604346/1001/1/scores/A/N/1": SCORE_NS,
            "/event/2604346/1001/2/recap": "<html><title>404 Not Found</title>A 404 error occurred</html>",
        }

        def fetch(url: str) -> str:
            if "scores/" in url and url.endswith("/E/7"):
                raise RuntimeError(
                    "Page.goto: net::ERR_ABORTED at "
                    "https://live.acbl.org/event/2604346/1001/1/scores/A/E/7"
                )
            return pages[url]

        with tempfile.TemporaryDirectory() as tmp:
            stats = download_sessions_from_web(
                ["2604346-1001-1", "2604346-1001-2"],
                Path(tmp),
                fetch=fetch,
            )
            self.assertFalse((Path(tmp) / "2604346-1001-1.session.json").exists())
        self.assertEqual(stats.written, 0)
        self.assertEqual(stats.unavailable, 2)
        self.assertEqual(stats.errors, 0)
        self.assertFalse(stats.aborted)
        self.assertFalse(stats.failed())

    def test_sign_in_page_is_not_reported_as_no_results(self) -> None:
        import acbl_tournament_live_download as live

        pages = {
            "/event/2604346/1001/1/recap": RECAP_HTML,
            "/handrecords/2604346/04101000": HAND_HTML,
            "/event/2604346/1001/1/scores/A/N/1": SCORE_NS,
            "/event/2604346/1001/1/scores/A/E/7": SCORE_EW,
        }

        def fetch(url: str) -> str:
            if url not in pages:
                raise live.SignInRequiredError("ACBL sign-in page")
            return pages[url]

        ids = [f"1606017-0{n}01-1" for n in range(1, 8)] + ["2604346-1001-1"]
        with tempfile.TemporaryDirectory() as tmp:
            stats = download_sessions_from_web(ids, Path(tmp), fetch=fetch)
            self.assertTrue((Path(tmp) / "2604346-1001-1.session.json").exists())
        # Seven sign-in pages in a row do not stop the run or count as page failures.
        self.assertEqual(stats.sign_in_required, 7)
        self.assertEqual(stats.unavailable, 7)
        self.assertEqual(stats.written, 1)
        self.assertFalse(stats.aborted)
        self.assertFalse(stats.failed())

    def test_sign_in_page_on_a_scorecard_skips_the_session(self) -> None:
        import acbl_tournament_live_download as live

        def fetch(url: str) -> str:
            if "/scores/" in url:
                raise live.SignInRequiredError("ACBL sign-in page")
            return {"/event/2604346/1001/1/recap": RECAP_HTML, "/handrecords/2604346/04101000": HAND_HTML}[url]

        with tempfile.TemporaryDirectory() as tmp:
            stats = download_sessions_from_web(["2604346-1001-1"], Path(tmp), fetch=fetch)
            self.assertFalse((Path(tmp) / "2604346-1001-1.session.json").exists())
        self.assertEqual(stats.sign_in_required, 1)
        self.assertEqual(stats.written, 0)
        self.assertFalse(stats.failed())

    def test_sign_in_addresses(self) -> None:
        from acbl_tournament_live_download import is_sign_in_url

        self.assertTrue(is_sign_in_url("https://login.acbl.org/login"))
        self.assertTrue(is_sign_in_url("https://web3.acbl.org/login?target=%2Fevent%2F1606017%2FSS03%2F4%2Frecap"))
        self.assertFalse(is_sign_in_url("https://web3.acbl.org/event/1606017/SS03/4/recap"))
        self.assertFalse(is_sign_in_url("https://live.acbl.org/event/1606017/SS03/4/scores/ZZ/A/1"))
        self.assertFalse(is_sign_in_url(""))

    def test_default_fetch_reports_a_sign_in_page_that_got_past_the_wait(self) -> None:
        import acbl_tournament_live_download as live

        calls = {"fetch": 0}

        def fake_fetch(url: str) -> str:
            calls["fetch"] += 1
            return "<html>page</html>"

        saved = (live.fetch_acbl_page, live.last_fetched_url)
        live.fetch_acbl_page = fake_fetch
        try:
            live.last_fetched_url = lambda: "https://web3.acbl.org/event/1606017/SS03/4/recap"
            self.assertEqual(live._default_fetch("/event/1606017/SS03/4/recap"), "<html>page</html>")
            live.last_fetched_url = lambda: "https://login.acbl.org/login"
            with self.assertRaises(live.SignInRequiredError):
                live._default_fetch("/event/1606017/SS03/4/recap")
            self.assertEqual(calls["fetch"], 2)  # no Chrome restart, no second try
        finally:
            live.fetch_acbl_page, live.last_fetched_url = saved


class _SignInPage:
    """Fake page: on the ACBL sign-in page until ``signed_in_after`` one-second waits."""

    LOGIN = "https://login.acbl.org/login"

    def __init__(self, signed_in_after: int | None, landed: str = "https://my.acbl.org/") -> None:
        self.signed_in_after = signed_in_after
        self.waits = 0
        self.reloads = 0
        self.gotos: list[str] = []
        self.closed = False
        self.url = self.LOGIN
        self._landed = landed

    def content(self) -> str:
        if self.url == self.LOGIN:
            return "<html><head><title>Login</title></head><body><form></form></body></html>"
        return '<html><table id="events"></table><h1>ACBL Live</h1></html>'

    def title(self) -> str:
        return "Login" if self.url == self.LOGIN else "ACBL Live"

    def is_closed(self) -> bool:
        return self.closed

    def wait_for_timeout(self, _ms: int) -> None:
        self.waits += 1
        if self.signed_in_after is not None and self.waits >= self.signed_in_after:
            self.url = self._landed

    def wait_for_load_state(self, *_args, **_kwargs) -> None:
        return None

    def reload(self, **_kwargs) -> None:
        self.reloads += 1

    def goto(self, url: str, **_kwargs) -> None:
        self.gotos.append(url)
        self.url = url


class SignInWaitTests(unittest.TestCase):
    def setUp(self) -> None:
        import acbl_club_download_to_json as club

        self.club = club
        self.saved_given_up = club._sign_in_given_up
        club._sign_in_given_up = False

    def tearDown(self) -> None:
        self.club._sign_in_given_up = self.saved_given_up

    def test_sign_in_error_is_a_block_that_is_not_retried(self) -> None:
        error = self.club.SignInRequiredError("x")
        self.assertIsInstance(error, self.club.Forbidden403Error)
        self.assertFalse(error.rate_limited)

    def test_waits_without_reloading_then_loads_the_page_asked_for(self) -> None:
        page = _SignInPage(signed_in_after=5)
        wanted = "https://live.acbl.org/events/2608114"
        self.assertTrue(_wait_through_cloudflare(page, timeout_ms=60_000, reload_after_s=0, requested_url=wanted))
        self.assertEqual(page.reloads, 0)  # never reloaded under someone typing a password
        self.assertEqual(page.gotos, [wanted])
        self.assertEqual(page.url, wanted)

    def test_warm_up_does_not_wait_for_sign_in(self) -> None:
        page = _SignInPage(signed_in_after=None)
        self.assertTrue(_wait_through_cloudflare(page, timeout_ms=60_000, reload_after_s=0, sign_in=False))
        self.assertEqual(page.waits, 0)

    def test_announced_wait_returns_once_signed_in(self) -> None:
        page = _SignInPage(signed_in_after=3)
        self.club._wait_for_sign_in(page, "https://live.acbl.org/events/2608114", timeout_s=60, quiet_s=0)
        self.assertEqual(page.waits, 3)
        self.assertFalse(self.club._sign_in_given_up)

    def test_wait_runs_out_then_later_sign_in_pages_fail_at_once(self) -> None:
        page = _SignInPage(signed_in_after=None)
        with self.assertRaises(self.club.SignInRequiredError):
            self.club._wait_for_sign_in(page, timeout_s=0, quiet_s=0)
        self.assertTrue(self.club._sign_in_given_up)
        later = _SignInPage(signed_in_after=None)
        with self.assertRaises(self.club.SignInRequiredError):
            self.club._wait_for_sign_in(later, timeout_s=3600, quiet_s=0)
        self.assertEqual(later.waits, 0)

    def test_closing_the_window_during_the_wait_reopens_chrome(self) -> None:
        page = _SignInPage(signed_in_after=None)
        page.closed = True
        with self.assertRaises(RuntimeError) as caught:
            self.club._wait_for_sign_in(page, timeout_s=60, quiet_s=0)
        # fetch_acbl_page retries this error on a fresh Chrome.
        self.assertTrue(self.club._closed_target_error(caught.exception))
        self.assertFalse(self.club._sign_in_given_up)

    def test_club_details_page_on_sign_in_is_waited_on(self) -> None:
        wanted = "https://my.acbl.org/club-results/details/100"
        page = _SignInPage(signed_in_after=2)
        page.content = lambda: (  # type: ignore[method-assign]
            "<html><title>Login</title></html>" if page.url == page.LOGIN
            else '<html><script>var data = {"x": 1};</script></html>'
        )
        page.wait_for_selector = lambda *_a, **_k: None  # type: ignore[attr-defined]
        self.assertEqual(self.club._session_json_from_page(page, wanted), {"x": 1})
        self.assertEqual(page.gotos, [wanted])

    def test_team_scorecards_without_boards_stop_after_three(self) -> None:
        links = "".join(f'<a href="/event/1606017/SS03/4/scores/ZZ/A/{n}">{n}</a>' for n in range(1, 61))
        recap = f"<h1>Jun 5, 2016 - Sunday 10:00 am</h1><h2>Swiss Teams Scores</h2>{links}"
        fetched: list[str] = []

        def fetch(url: str) -> str:
            fetched.append(url)
            if url.endswith("/recap"):
                return recap
            return "<h4>Team 1</h4><table><tr><td>Match 1</td><td>20</td></tr></table>"

        with tempfile.TemporaryDirectory() as tmp:
            stats = download_sessions_from_web(["1606017-SS03-4"], Path(tmp), fetch=fetch)
        self.assertEqual(len(fetched), 4)  # the recap and three scorecards, not all sixty
        self.assertEqual(stats.unavailable, 1)
        self.assertEqual(stats.written, 0)
        self.assertFalse(stats.failed())

    def test_five_consecutive_page_failures_stop_the_run(self) -> None:
        def fetch(url: str) -> str:
            raise RuntimeError("Page.goto: net::ERR_ABORTED")

        ids = [f"2610104-29GP-{n}" for n in range(1, 8)]
        with tempfile.TemporaryDirectory() as tmp:
            stats = download_sessions_from_web(ids, Path(tmp), fetch=fetch)
        self.assertEqual(stats.unavailable, 5)
        self.assertTrue(stats.aborted)
        self.assertTrue(stats.failed())
        self.assertEqual(stats.errors, 0)

    def test_tournament_list_links(self) -> None:
        html = (
            '<a href="/events/2609385"><b>Charleston, SC</b>'
            '<span class="tourn-date"><i>Sep 26, 2026 - Sep 27, 2026</i></span></a>'
            '<a data-page="3"></a>'
        )
        found, pages = parse_tournament_list(html)
        self.assertEqual(found[0]["sanction"], "2609385")
        self.assertEqual(pages, 3)

    def test_reload_clears_a_stuck_challenge(self) -> None:
        class Page:
            def __init__(self) -> None:
                self.reloads = 0

            def content(self) -> str:
                if self.reloads:
                    return '<html><table id="events"></table><h1>ACBL Live</h1></html>'
                return "<html>cf-turnstile challenge-platform</html>"

            def title(self) -> str:
                return "ACBL Live"

            def reload(self, **_kwargs) -> None:
                self.reloads += 1

            def wait_for_timeout(self, _ms: int) -> None:
                return None

            def wait_for_load_state(self, *_args, **_kwargs) -> None:
                return None

        page = Page()
        self.assertTrue(_wait_through_cloudflare(page, timeout_ms=60_000, reload_after_s=0))
        self.assertEqual(page.reloads, 1)

    def test_waf_interstitial_is_still_a_challenge(self) -> None:
        page = SimpleNamespace(title=lambda: "")
        waf = "<html><script>var gokuProps = {};</script><div id='challenge-container'></div></html>"
        self.assertTrue(_is_cloudflare_challenge(page, waf))
        live = '<html><table id="events"></table><h1>ACBL Live</h1></html>'
        self.assertFalse(_is_cloudflare_challenge(page, live))
        club = '<html><script>var data = {"x": 1};</script></html>'
        self.assertFalse(_is_cloudflare_challenge(page, club))

    def test_cloudflare_script_on_an_ordinary_page_is_not_a_challenge(self) -> None:
        # Cloudflare adds this script to every acbl.org page. A recap page has
        # no other known marker and was waited on for hours (2026-11-12).
        injected = (
            "<script>window.__CF$cv$params={r:'x'};"
            "var u='/cdn-cgi/challenge-platform/scripts/jsd/main.js';</script>"
        )
        page = SimpleNamespace(title=lambda: "ACBL Live")
        recap = f'<html><a href="/event/YNABC21/17Y/2/scores/A/N/1">1</a>{injected}</html>'
        self.assertFalse(_is_cloudflare_challenge(page, recap))
        not_found = f"<html><h1>A 404 error occurred</h1>{injected}</html>"
        self.assertFalse(_is_cloudflare_challenge(page, not_found))
        check = (
            "<html><script>window._cf_chl_opt={};</script>"
            '<script src="/cdn-cgi/challenge-platform/h/g/orchestrate/chl_page/v1"></script></html>'
        )
        self.assertTrue(_is_cloudflare_challenge(page, check))

    def test_forbidden_page_is_not_a_club_listing(self) -> None:
        from acbl_club_download_to_json import _page_has_acbl_payload

        forbidden = "<html><head><title>403 Forbidden</title></head><body><h1>403 Forbidden</h1></body></html>"
        self.assertFalse(_page_has_acbl_payload(forbidden))
        listing = '<html><a href="/club-results/details/100">Mon</a></html>'
        self.assertTrue(_page_has_acbl_payload(listing))


class SavedLivePageTests(unittest.TestCase):
    def test_probed_events_hands_and_scorecard(self) -> None:
        temp = Path(__import__("os").environ.get("TEMP", ""))
        events = temp / "live_events_cleared2.html"
        hands = temp / "live_hr.html"
        score = temp / "live_score.html"
        if not (events.is_file() and hands.is_file() and score.is_file()):
            self.skipTest("saved live.acbl.org probes are not in TEMP")
        parsed = {event["id"]: event for event in parse_events_page(events.read_text(encoding="utf-8"), "2604346")}
        self.assertGreaterEqual(parsed["2604346-1001"]["session_count"], 1)
        self.assertIn("2604346-1101", parsed)
        board = parse_handrecords_page(hands.read_text(encoding="utf-8"), box_number="04101000")[0]
        self.assertEqual(board["board_number"], 1)
        self.assertEqual(board["south_diamonds"], "-----")
        self.assertEqual(board["double_dummy_north_south"], "3C D2 2H 4S NT2")
        card = parse_scorecard(score.read_text(encoding="utf-8"))
        row = next(item for item in card["rows"] if item["board_number"] == 15)
        self.assertEqual(row["contract"], "4Sx")
        self.assertEqual(row["score"], 790)
        self.assertEqual(row["pair_names"][0], "Susan McCoy")


if __name__ == "__main__":
    unittest.main()
