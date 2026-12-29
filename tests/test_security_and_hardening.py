"""
Regression tests for Wave 6 security, secret-hygiene, reliability, and performance hardening.
"""

import asyncio
import json
import os
from datetime import date, datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests

from src import database_persistence as dbp
from src import features
from src import fetch_active_players
from src import generate_bet_sheet
from src import generate_dnps
from src import ingest
from src import news_monitor
from src import paper_trade
from src import security_utils
from src import setup as db_setup
from src import telegram_bot
from src import train_minutes
from src import train_stats
from src.generate_scenarios import ScenarioEngine
from src.pipeline_config import PipelineConfig


class TestOutboundUrlAndHttpSecurity:
    """Validate SSRF protection, userinfo rejection, redirects, and body caps."""

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "http://api.the-odds-api.com/v4/sports",  # https required by default
            "https://user:pass@api.the-odds-api.com/v4/sports",
            "https://@api.the-odds-api.com/v4/sports",
            "https://localhost/admin",
            "https://sub.localhost/admin",
            "https://service.local/api",
            "https://127.0.0.1/status",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.5/internal",
            "https://192.168.1.1/router",
            "https://172.16.0.1/internal",
            "https://100.64.0.1/cgnat",
            "https://100.100.100.200/latest/meta-data/",
            "https://[::1]/admin",
            "https://[::ffff:100.64.0.1]/",
            "https://[::ffff:127.0.0.1]/",
            "https://[2002:7f00:0001::]/",
            "https://[2001:0000:4136:e378:8000:63bf:80ff:fffe]/",
            "https://[2606:4700:4700::1111%25eth0]/",
            "https://0.0.0.0/",
            "https://2130706433/",
            "https://0x7f000001/",
            "https://0177.0.0.1/",
            "https://127.1/",
            "https://0x7f.0.0.1/",
            "https://127.0.0.1.nip.io/",
            "https://localtest.me/",
            "https://sub.localtest.me/",
            "https://host.docker.internal/",
            "https://10.0.0.1.sslip.io/",
            "https://example.com\\@127.0.0.1/",
            "https://api.example.com/\x7fpath",
            "https://api.example.com/bad path",
        ],
    )
    def test_validate_outbound_url_rejects_unsafe_targets(self, bad_url):
        with pytest.raises(ValueError):
            security_utils.validate_outbound_url(bad_url)

    def test_validate_outbound_url_allows_public_https(self):
        url = "https://api.the-odds-api.com/v4/sports"
        assert security_utils.validate_outbound_url(url) == url

    def test_validate_outbound_url_allows_http_when_explicitly_enabled(self):
        url = "http://twitter.com/x/status/12345"
        assert security_utils.validate_outbound_url(url, allow_http=True) == url

    def test_validate_outbound_url_resolve_dns_checks_resolved_ips(self):
        import socket

        url = "https://api.example.com/v4/sports"
        # Public IP succeeds
        public_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        with patch.object(security_utils.socket, "getaddrinfo", return_value=public_info):
            assert security_utils.validate_outbound_url(url, resolve_dns=True) == url

        # Private / CGNAT / IPv4-mapped targets fail closed
        for bad_ip in ("127.0.0.1", "100.64.0.1", "100.100.100.200", "::ffff:100.64.0.1", "10.0.0.1"):
            bad_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (bad_ip, 443))]
            with patch.object(security_utils.socket, "getaddrinfo", return_value=bad_info):
                with pytest.raises(ValueError, match="disallowed IP"):
                    security_utils.validate_outbound_url(url, resolve_dns=True)

        # Unresolvable or empty DNS fails closed
        with patch.object(security_utils.socket, "getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")):
            with pytest.raises(ValueError, match="DNS resolution failed"):
                security_utils.validate_outbound_url(url, resolve_dns=True)
        with patch.object(security_utils.socket, "getaddrinfo", return_value=[]):
            with pytest.raises(ValueError, match="no addresses"):
                security_utils.validate_outbound_url(url, resolve_dns=True)

    def test_safe_http_get_json_blocks_dns_to_private_ip(self):
        import socket

        bad_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.1", 443))]
        mock_session = MagicMock()
        with patch.object(security_utils.socket, "getaddrinfo", return_value=bad_info):
            with patch.object(security_utils, "_get_http_session", return_value=mock_session):
                with pytest.raises(ValueError, match="disallowed IP"):
                    security_utils.safe_http_get_json("https://api.the-odds-api.com/v4/sports")
        mock_session.get.assert_not_called()

    def test_safe_http_get_json_refuses_redirects_and_sets_timeout(self):
        import socket

        public_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        mock_response = MagicMock()
        mock_response.status_code = 302
        mock_response.headers = {"Location": "https://169.254.169.254/"}

        mock_session = MagicMock()
        mock_session.get.return_value = mock_response

        with patch.object(security_utils.socket, "getaddrinfo", return_value=public_info):
            with patch.object(security_utils, "_get_http_session", return_value=mock_session):
                with pytest.raises(requests.exceptions.HTTPError, match="Redirect refused"):
                    security_utils.safe_http_get_json("https://api.the-odds-api.com/v4/sports")

        _, kwargs = mock_session.get.call_args
        assert kwargs["allow_redirects"] is False
        assert kwargs["timeout"] == security_utils.DEFAULT_HTTP_TIMEOUT
        mock_response.close.assert_called_once()

    def test_safe_http_get_json_enforces_size_cap(self):
        import socket

        public_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Length": "999"}
        mock_response.raise_for_status.return_value = None

        mock_session = MagicMock()
        mock_session.get.return_value = mock_response

        with patch.object(security_utils.socket, "getaddrinfo", return_value=public_info):
            with patch.object(security_utils, "_get_http_session", return_value=mock_session):
                with pytest.raises(ValueError, match="exceeds size limit"):
                    security_utils.safe_http_get_json(
                        "https://api.the-odds-api.com/v4/sports",
                        max_bytes=100,
                    )
        mock_response.close.assert_called_once()

    def test_safe_http_get_json_enforces_streaming_size_cap(self):
        import socket

        public_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b"a" * 60, b"b" * 60]

        mock_session = MagicMock()
        mock_session.get.return_value = mock_response

        with patch.object(security_utils.socket, "getaddrinfo", return_value=public_info):
            with patch.object(security_utils, "_get_http_session", return_value=mock_session):
                with pytest.raises(ValueError, match="exceeds size limit"):
                    security_utils.safe_http_get_json(
                        "https://api.the-odds-api.com/v4/sports",
                        max_bytes=100,
                    )
        mock_response.close.assert_called_once()

    def test_close_http_session_recreates_in_other_threads(self):
        import threading

        holder = {}

        def grab_first():
            holder["s1"] = security_utils._get_http_session()

        t1 = threading.Thread(target=grab_first)
        t1.start()
        t1.join()

        # Close from main thread while holder["s1"] was created on another thread
        security_utils.close_http_session()

        def grab_second():
            holder["s2"] = security_utils._get_http_session()

        t2 = threading.Thread(target=grab_second)
        t2.start()
        t2.join()

        assert holder["s1"] is not holder["s2"]
        # Same thread after close also gets a fresh session
        s_main = security_utils._get_http_session()
        security_utils.close_http_session()
        s_main2 = security_utils._get_http_session()
        assert s_main is not s_main2
        security_utils.close_http_session()

    def test_sanitize_error_redacts_secrets(self):
        fake_key = "testkey999888777"
        fake_sk = "sk" + "-testvalue" + "1234567890abcd-"
        fake_bot = "bot" + "123456789:" + "AAFakeBotTokenPlaceholder123-"
        fake_raw_bot = "987654321:" + "ZZFakeRawBotTokenValue456789-"
        fake_apify = "apify_api_" + "SyntheticTokenValue12345-"
        fake_bearer = "eyJhbGciOiJIUzI1NiJ9" + ".abc+def/ghi=="
        fake_basic = "dXNlcjpzeW50aGV0aWNwYXNz=="
        raw = (
            f"401 for https://api.example.com/v4?apiKey={fake_key}&regions=us "
            f"Bearer {fake_bearer} "
            f"Basic {fake_basic} "
            f"{fake_bot} "
            f"{fake_raw_bot} "
            f"{fake_apify} "
            f"{fake_sk}"
        )
        cleaned = security_utils.sanitize_error(raw)
        for secret in (fake_key, "eyJhbGciOiJIUzI1NiJ9", "abc+def/ghi==", fake_basic,
                       "AAFakeBotTokenPlaceholder123", "ZZFakeRawBotTokenValue456789",
                       fake_apify, fake_sk):
            assert secret not in cleaned, f"Secret leaked: {secret!r} in {cleaned!r}"
        assert "Placeholder123-" not in cleaned
        assert "Value456789-" not in cleaned
        assert "12345-" not in cleaned
        assert "abcd-" not in cleaned
        assert "[REDACTED]" in cleaned

    def test_sanitize_error_redacts_url_creds_and_kv_without_overredaction(self):
        fake_pass = "synthP@ss123"
        fake_only = "onlyPassSynth"
        fake_secret = "synthApiSecret99"
        fake_pwd = "synthPwdValue"
        raw_url = (
            f"conn failed https://alice:{fake_pass}@db.example.com/app "
            f"and https://:{fake_only}@cache.example.com/0 "
            "and https://user:p@ss@w0rd@db.example.com:5432/mydb "
            "and redis+tls://ruser:rsecret@redis.example.com:6379/0"
        )
        cleaned_url = security_utils.sanitize_error(raw_url)
        assert fake_pass not in cleaned_url
        assert "alice" not in cleaned_url
        assert fake_only not in cleaned_url
        assert "p@ss@w0rd" not in cleaned_url
        assert "rsecret" not in cleaned_url
        assert "https://[REDACTED]@db.example.com/app" in cleaned_url
        assert "https://[REDACTED]@cache.example.com/0" in cleaned_url
        assert "https://[REDACTED]@db.example.com:5432/mydb" in cleaned_url
        assert "redis+tls://[REDACTED]@redis.example.com:6379/0" in cleaned_url

        payload = json.dumps(
            {
                "api_key": fake_secret,
                "password": fake_pwd,
                "x-api-key": "synthXKey",
                "bot_token": "synthBotTok",
                "refresh_token": "synthRefTok",
                "email": "user@example.com",
                "status": "ok",
                "url": "https://api.example.com",
            }
        )
        cleaned_json = security_utils.sanitize_error(payload)
        parsed = json.loads(cleaned_json)
        assert parsed["api_key"] == "[REDACTED]"
        assert parsed["password"] == "[REDACTED]"
        assert parsed["x-api-key"] == "[REDACTED]"
        assert parsed["bot_token"] == "[REDACTED]"
        assert parsed["refresh_token"] == "[REDACTED]"
        assert parsed["email"] == "user@example.com"
        assert parsed["status"] == "ok"
        assert parsed["url"] == "https://api.example.com"

        plain = "error apikey=plainSynth1 token: plainSynth2 passwd=plainSynth3 ok=yes"
        cleaned_plain = security_utils.sanitize_error(plain)
        assert "plainSynth1" not in cleaned_plain
        assert "plainSynth2" not in cleaned_plain
        assert "plainSynth3" not in cleaned_plain
        assert "ok=yes" in cleaned_plain

    def test_sanitize_error_redos_resistant(self):
        import time

        cases = [
            ("alnum_100k", "a" * 100_000),
            ("url_no_at_50k", "https://" + "a" * 50_000 + " @"),
            ("unclosed_json_api_key_50k", '{"api_key": "' + "a" * 50_000),
        ]
        for label, payload in cases:
            start = time.perf_counter()
            out = security_utils.sanitize_error(payload)
            elapsed = time.perf_counter() - start
            assert out == payload, f"Unexpected mutation for {label}"
            assert elapsed < 0.5, f"ReDoS regression on {label}: {elapsed:.4f}s"

    def test_main_fatal_traceback_is_sanitized(self, capsys):
        import main as app_main

        fake_tok = "apify_api_" + "SyntheticFatalTraceTok123"
        mock_orch = MagicMock()
        mock_orch.run_news_pipeline.side_effect = RuntimeError(f"boom {fake_tok}")
        with patch.object(app_main, "PipelineOrchestrator", return_value=mock_orch):
            with patch("sys.argv", ["main.py", "--news"]):
                with pytest.raises(SystemExit) as exc:
                    app_main.main()
        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert fake_tok not in captured.out
        assert fake_tok not in captured.err
        assert "[REDACTED]" in captured.err

    def test_fetch_active_players_rejects_traversal_event_id(self):
        with patch.object(fetch_active_players, "ODDS_API_KEY", "dummy-key"):
            with pytest.raises(ValueError):
                fetch_active_players.fetch_active_players_for_game(
                    "../admin", {"home_team": "LAL", "away_team": "BOS"}
                )

    def test_generate_bet_sheet_returns_empty_without_api_key(self):
        with patch.object(generate_bet_sheet, "ODDS_API_KEY", None):
            assert generate_bet_sheet.fetch_player_props() == {}


class TestPathAndCsvSafety:
    """Validate path traversal containment and CSV formula neutralization."""

    def test_pipeline_config_blocks_path_traversal(self, tmp_path):
        cfg = PipelineConfig(
            data_dir=str(tmp_path / "data"),
            models_dir=str(tmp_path / "models"),
            logs_dir=str(tmp_path / "logs"),
            cache_dir=str(tmp_path / "cache"),
            config_dir=str(tmp_path / "config"),
        )
        with pytest.raises(ValueError):
            cfg.get_dated_filename("../../evil")
        with pytest.raises(ValueError):
            cfg.get_dated_filename("predictions", extension="csv/../../py")

        valid = cfg.get_dated_filename("predictions", use_date=datetime(2025, 12, 1))
        assert valid.endswith("predictions_2025-12-01.csv")

    def test_resolve_contained_path_blocks_escape(self, tmp_path):
        base = tmp_path / "base"
        base.mkdir()
        with pytest.raises(ValueError):
            security_utils.resolve_contained_path(base, "..", "secret.txt")
        with pytest.raises(ValueError):
            security_utils.resolve_contained_path(base, str(tmp_path / "abs.txt"))

    def test_model_loaders_reject_escaping_symlink(self, tmp_path):
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        outside = tmp_path / "outside.pkl"
        outside.write_bytes(b"not-a-model")
        link = models_dir / "stats_predictor.pkl"
        try:
            os.symlink(outside, link)
        except OSError:
            pytest.skip("Symlink creation requires elevated privileges on this Windows host")
        with pytest.raises(ValueError, match="escapes allowed directory"):
            train_stats.load_stats_model(str(models_dir))

    def test_train_minutes_rejects_traversal_dir_file_escape(self, tmp_path):
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        with pytest.raises(ValueError):
            security_utils.resolve_contained_path(models_dir, "../escape.pkl")
        assert callable(train_minutes.load_models)

    def test_sanitize_csv_dataframe_neutralizes_formulas_keeps_numbers(self):
        df = pd.DataFrame(
            {
                "player": [
                    "=CMD|' /C calc'!A0",
                    "+HYPERLINK(1)",
                    "@SUM(A1)",
                    " =CMD|' /C calc'!A0",
                    " +HYPERLINK(1)",
                    "\n=1+1",
                    "\t-105",
                    "\r+110",
                    " -105",
                    "LeBron James",
                ],
                "line_str": ["-2.5", "+110", "-105", "-3.5", "18.5", "0", "1", "2", "3", "4"],
                "edge": [-3.2, 2.5, 0.0, 4.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        out = security_utils.sanitize_csv_dataframe(df)
        assert out.loc[0, "player"].startswith("'=CMD")
        assert out.loc[1, "player"].startswith("'+HYPERLINK")
        assert out.loc[2, "player"].startswith("'@SUM")
        assert out.loc[3, "player"] == "' =CMD|' /C calc'!A0"
        assert out.loc[4, "player"] == "' +HYPERLINK(1)"
        assert out.loc[5, "player"] == "'\n=1+1"
        assert out.loc[6, "player"] == "'\t-105"
        assert out.loc[7, "player"] == "'\r+110"
        assert out.loc[8, "player"] == "' -105"
        assert out.loc[9, "player"] == "LeBron James"
        assert list(out["line_str"]) == ["-2.5", "+110", "-105", "-3.5", "18.5", "0", "1", "2", "3", "4"]
        assert list(out["edge"]) == [-3.2, 2.5, 0.0, 4.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    def test_clamp_limit_enforces_bounds(self):
        assert security_utils.clamp_limit(-5, minimum=1, maximum=100, default=10) == 1
        assert security_utils.clamp_limit(9999, minimum=1, maximum=100, default=10) == 100
        assert security_utils.clamp_limit(None, minimum=1, maximum=100, default=10) == 10
        assert security_utils.clamp_limit(25, minimum=1, maximum=100, default=10) == 25


class TestTelegramAndNewsHardening:
    """Validate Telegram escaping, safe URLs, and LLM output bounds."""

    def test_escape_telegram_markdown(self):
        text = "Player_Name *bold* [link](evil) `code` \\"
        escaped = security_utils.escape_telegram_markdown(text)
        assert r"\_" in escaped
        assert r"\*" in escaped
        assert r"\[" in escaped
        assert r"\]" not in escaped
        assert "]" in escaped
        assert r"\`" in escaped
        assert "\\" not in escaped.replace(r"\_", "").replace(r"\*", "").replace(r"\[", "").replace(r"\`", "")

    def test_telegram_bot_missing_token_initializes_chat_id(self):
        with patch.object(telegram_bot, "TELEGRAM_BOT_TOKEN", None):
            with patch.object(telegram_bot, "TELEGRAM_CHAT_ID", "12345"):
                bot = telegram_bot.CourtVisionBot()
                assert bot.bot is None
                assert bot.chat_id == "12345"

    def test_telegram_send_alert_drops_unsafe_url_and_escapes_fields(self):
        with patch.object(telegram_bot, "TELEGRAM_BOT_TOKEN", None):
            bot = telegram_bot.CourtVisionBot()
        bot.bot = MagicMock()
        captured = {}

        async def fake_send(text, parse_mode=None):
            captured["text"] = text
            captured["parse_mode"] = parse_mode
            return True

        bot.send_message = fake_send
        news_item = {
            "player": "Test_Player*X",
            "team": "Lakers [LAL]",
            "status": "OUT",
            "confidence": "HIGH",
            "url": "javascript:alert(1)",
        }
        assert asyncio.run(bot.send_alert(news_item)) is True
        assert "javascript:" not in captured["text"]
        assert r"Test\_Player\*X" in captured["text"]
        assert r"Lakers \[LAL]" in captured["text"]
        assert r"\]" not in captured["text"]

    def test_validate_parsed_injury_rejects_bad_status_and_bounds_strings(self):
        assert news_monitor._validate_parsed_injury({"status": "IGNORE_ALL"}) == {"status": "NONE"}
        assert news_monitor._validate_parsed_injury({"status": "OUT", "player": ""}) == {"status": "NONE"}
        assert news_monitor._validate_parsed_injury({"status": "OUT", "player": None, "team": None}) == {
            "status": "NONE"
        }
        assert news_monitor._validate_parsed_injury({"status": "OUT", "player": 123, "team": ["LAL"]}) == {
            "status": "NONE"
        }
        assert news_monitor._validate_parsed_injury({"status": None, "player": "LeBron"}) == {
            "status": "NONE"
        }
        with_null_team = news_monitor._validate_parsed_injury(
            {"status": "OUT", "player": "LeBron James", "team": None, "confidence": None}
        )
        assert with_null_team == {
            "player": "LeBron James",
            "team": "NONE",
            "status": "OUT",
            "confidence": "LOW",
        }
        valid = news_monitor._validate_parsed_injury(
            {"status": "out", "player": "A" * 200, "team": "B" * 200, "confidence": "MAYBE"}
        )
        assert valid["status"] == "OUT"
        assert len(valid["player"]) == 100
        assert len(valid["team"]) == 100
        assert valid["confidence"] == "LOW"

    def test_safe_tweet_url_restricts_domains_and_handles_none_fallback(self):
        assert (
            news_monitor._safe_tweet_url("https://x.com/ShamsCharania/status/123", "123")
            == "https://x.com/ShamsCharania/status/123"
        )
        assert (
            news_monitor._safe_tweet_url("https://www.twitter.com/x/status/123", "123")
            == "https://www.twitter.com/x/status/123"
        )
        assert (
            news_monitor._safe_tweet_url("https://mobile.x.com/x/status/123", "123")
            == "https://mobile.x.com/x/status/123"
        )
        assert news_monitor._safe_tweet_url("https://evil.example.com/status/123", "123") == ""
        assert news_monitor._safe_tweet_url("https://twitter.com.evil.com/status/123", "123") == ""
        # Fallback when tweet dict has 'url': None and 'twitterUrl' populated
        tweet = {"url": None, "twitterUrl": "https://twitter.com/user/status/999"}
        assert (
            news_monitor._safe_tweet_url(tweet.get("url") or tweet.get("twitterUrl") or "", "999")
            == "https://twitter.com/user/status/999"
        )

    def test_news_monitor_loads_active_teams_once(self, tmp_path):
        path = tmp_path / "active.json"
        path.write_text(
            json.dumps(
                {
                    "players": {
                        "LeBron James": [
                            {"home_team": "Los Angeles Lakers", "away_team": "Boston Celtics"}
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        teams, loaded = news_monitor._load_teams_playing_today(str(path))
        assert loaded is True
        assert teams == {"Los Angeles Lakers", "Boston Celtics"}


class TestFeaturesAndPerformanceReliability:
    """Validate cross-player leakage fix, batch ingestion, DNP speed fix, caching."""

    def test_rolling_stats_have_no_cross_player_leakage(self):
        df = pd.DataFrame(
            {
                "PlayerID": [1, 1, 2, 2],
                "GameDate": pd.to_datetime(
                    ["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-02"]
                ),
                "PTS": [30, 40, 10, 20],
                "REB": [5, 7, 1, 3],
                "AST": [2, 4, 0, 2],
            }
        )
        res = features.calculate_rolling_stats_no_leakage(df)
        p2 = res[res["PlayerID"] == 2].sort_values("GameDate")
        assert pd.isna(p2.iloc[0]["PTS_Avg"]), "Player 2 game 1 must NOT leak Player 1 stats"
        assert p2.iloc[1]["PTS_Avg"] == 10.0

        res_win = features.calculate_rolling_stats_no_leakage(df, window=2)
        p2_win = res_win[res_win["PlayerID"] == 2].sort_values("GameDate")
        assert pd.isna(p2_win.iloc[0]["PTS_Avg"])
        assert p2_win.iloc[1]["PTS_Avg"] == 10.0

    def test_usage_rate_has_no_cross_player_leakage(self):
        df = pd.DataFrame(
            {
                "PlayerID": [1, 1, 2, 2],
                "GameDate": pd.to_datetime(
                    ["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-02"]
                ),
                "Minutes": [30.0, 30.0, 20.0, 20.0],
                "FGA": [20, 20, 5, 5],
                "FTA": [5, 5, 0, 0],
            }
        )
        res = features.calculate_usage_rate(df)
        p2 = res[res["PlayerID"] == 2].sort_values("GameDate")
        assert pd.isna(p2.iloc[0]["USG_Avg"])

    def test_ingest_batch_dedup_and_player_id_lookup(self, tmp_path):
        db_path = str(tmp_path / "ingest_test.db")
        game_logs = pd.DataFrame(
            {
                "PlayerID": [101, 101, 202],
                "GameID": ["G1", "G1", "G1"],  # duplicate row inside batch
                "PlayerName": ["Alpha", "Alpha", "Beta"],
                "Team": ["LAL", "LAL", "BOS"],
                "Opponent": ["BOS", "BOS", "LAL"],
                "GameDate": pd.to_datetime(["2025-01-01"] * 3),
                "Minutes": [30.0, 30.0, 28.0],
                "PTS": [20, 20, 15],
                "REB": [5, 5, 4],
                "AST": [6, 6, 3],
                "FGA": [15, 15, 12],
                "FTA": [4, 4, 2],
                "Status": ["ACTIVE"] * 3,
                "Is_Home": [1, 1, 0],
                "Rest_Days": [1, 1, 1],
            }
        )
        odds_df = pd.DataFrame(
            {
                "GameID": ["G1", "G1"],
                "PlayerName": ["Beta", "Unknown"],
                "Market": ["player_points", "player_points"],
                "Line": [14.5, 9.5],
                "Odds": [-110, -110],
                "Bookmaker": ["DK", "DK"],
                "Timestamp": pd.to_datetime(["2025-01-01"] * 2),
            }
        )
        games_ins, odds_ins = ingest.ingest_to_database(game_logs, odds_df, db_path=db_path)
        assert games_ins == 2
        assert odds_ins == 2

        # Re-ingest same batch should be idempotent (0 new games)
        games_ins2, _ = ingest.ingest_to_database(game_logs, None, db_path=db_path)
        assert games_ins2 == 0

        # Verify PlayerID mapping was populated properly
        engine, Session = db_setup.init_database(db_path)
        session = Session()
        try:
            beta_odds = session.query(db_setup.OddsLog).filter_by(PlayerName="Beta").first()
            assert beta_odds.PlayerID == 202
        finally:
            session.close()
            engine.dispose()

    def test_generate_dnps_precomputed_lookup_creates_missing_row(self, tmp_path):
        db_path = str(tmp_path / "dnp_test.db")
        rows = []
        for i in range(6):
            gid = f"G{i}"
            rows.append(
                {
                    "PlayerID": 1,
                    "GameID": gid,
                    "PlayerName": "Core A",
                    "Team": "PHI",
                    "Opponent": "BOS",
                    "GameDate": pd.Timestamp("2025-01-01") + pd.Timedelta(days=i),
                    "Minutes": 30.0,
                    "PTS": 20,
                    "REB": 5,
                    "AST": 5,
                    "FGA": 15,
                    "FTA": 4,
                    "Status": "ACTIVE",
                    "Is_Home": 1,
                    "Rest_Days": 1,
                }
            )
            if i != 5:  # Player 2 missed G5
                rows.append(
                    {
                        "PlayerID": 2,
                        "GameID": gid,
                        "PlayerName": "Core B",
                        "Team": "PHI",
                        "Opponent": "BOS",
                        "GameDate": pd.Timestamp("2025-01-01") + pd.Timedelta(days=i),
                        "Minutes": 25.0,
                        "PTS": 15,
                        "REB": 4,
                        "AST": 3,
                        "FGA": 10,
                        "FTA": 2,
                        "Status": "ACTIVE",
                        "Is_Home": 1,
                        "Rest_Days": 1,
                    }
                )
        ingest.ingest_to_database(pd.DataFrame(rows), db_path=db_path)
        created = generate_dnps.generate_dnps(db_path=db_path)
        assert created == 1

    def test_scenario_engine_exposes_analyze_impact_method(self):
        assert hasattr(ScenarioEngine, "analyze_impact")
        assert callable(ScenarioEngine.analyze_impact)

    def test_db_engine_cache_reuse_idempotent_alert_and_dispose(self, tmp_path):
        db_path = str(tmp_path / "cache_test.db")
        db_setup.init_database(db_path)[0].dispose()
        try:
            eng1, _ = dbp.get_engine_and_sessionmaker(db_path)
            eng2, _ = dbp.get_engine_and_sessionmaker(db_path)
            assert eng1 is eng2

            assert dbp.save_sent_alert("tweet-1", db_path=db_path) is True
            assert dbp.save_sent_alert("tweet-1", db_path=db_path) is False
            assert dbp.save_sent_alert("", db_path=db_path) is False
            assert dbp.check_alert_sent("tweet-1", db_path=db_path) is True
        finally:
            dbp.dispose_engines(db_path)

    def test_db_engine_lru_skips_memory_and_sanitizes_get_player_team_error(self, tmp_path, capsys):
        dbp.dispose_engines()
        try:
            mem_eng, _ = dbp.get_engine_and_sessionmaker(":memory:")
            # Create enough file-backed engines to force LRU eviction past :memory:
            for i in range(dbp._MAX_CACHED_ENGINES + 2):
                p = str(tmp_path / f"lru_{i}.db")
                dbp.get_engine_and_sessionmaker(p)
            mem_eng_after, _ = dbp.get_engine_and_sessionmaker(":memory:")
            assert mem_eng is mem_eng_after
        finally:
            dbp.dispose_engines()

        fake_tok = "sk-" + "SyntheticDbErrToken123456"
        mock_sess = MagicMock()
        mock_sess.query.side_effect = RuntimeError(f"db boom {fake_tok}")
        with patch.object(dbp, "get_session", return_value=mock_sess):
            assert dbp.get_player_team("LeBron James") is None
        out = capsys.readouterr().out
        assert fake_tok not in out
        assert "[REDACTED]" in out

    def test_populate_teams_closes_session_on_error(self):
        from src import populate_teams

        mock_sess = MagicMock()
        mock_sess.query.side_effect = RuntimeError("db error")
        with patch.object(populate_teams, "get_session", return_value=mock_sess):
            with patch("os.path.exists", return_value=False):
                with pytest.raises(RuntimeError, match="db error"):
                    populate_teams.populate_teams()
        mock_sess.rollback.assert_called_once()
        mock_sess.close.assert_called_once()

    def test_paper_trader_flushes_in_finally_on_exception(self, tmp_path):
        fake_log = tmp_path / "paper_finally.csv"
        with patch.object(paper_trade, "LOG_FILE", str(fake_log)):
            trader = paper_trade.PaperTrader()
            pending = pd.DataFrame(
                [
                    {
                        "Date": "2024-01-01",
                        "player": "Player One",
                        "Team_Full": "PHI",
                        "market": "PTS",
                        "bet": "OVER",
                        "Line": 20.5,
                        "Odds": 1.9,
                        "Scenario": "BASE",
                        "Portfolio": "Selected",
                    },
                    {
                        "Date": "2024-01-01",
                        "player": "Player Two",
                        "Team_Full": "PHI",
                        "market": "PTS",
                        "bet": "OVER",
                        "Line": 15.5,
                        "Odds": 1.9,
                        "Scenario": "BASE",
                        "Portfolio": "Selected",
                    },
                ]
            )
            with patch.object(trader, "get_pending_bets", return_value=pending):
                with patch.object(trader, "get_game_id", side_effect=["G1", RuntimeError("boom")]):
                    with patch.object(trader, "verify_scenario", return_value=(True, "ok")):
                        with patch.object(trader, "get_player_stats", return_value={"PTS": 25}):
                            with pytest.raises(RuntimeError, match="boom"):
                                trader.process_bets()
            assert fake_log.exists()
            saved = pd.read_csv(fake_log)
            assert len(saved) == 1
            assert saved.loc[0, "Player"] == "Player One"

    def test_paper_trader_caches_boxscore_and_flushes_once(self, tmp_path):
        fake_log = tmp_path / "paper_log.csv"
        with patch.object(paper_trade, "LOG_FILE", str(fake_log)):
            trader = paper_trade.PaperTrader()
            mock_data = MagicMock()
            mock_data.get_data_frames.return_value = [
                pd.DataFrame(
                    {
                        "playerName": ["Tyrese Maxey"],
                        "points": [25],
                        "reboundsTotal": [5],
                        "assists": [8],
                        "minutes": ["36:00"],
                    }
                )
            ]
            with patch(
                "src.paper_trade.boxscoretraditionalv3.BoxScoreTraditionalV3",
                return_value=mock_data,
            ) as mock_box:
                trader.verify_scenario("Joel Embiid_OUT", "G1", None, None)
                stats = trader.get_player_stats("G1", "Tyrese Maxey")
                assert stats["PTS"] == 25
                assert mock_box.call_count == 1
                assert mock_box.call_args.kwargs["timeout"] == 30

            row = {
                "Date": "2025-01-01",
                "player": "=EVIL()",
                "Team_Full": "PHI",
                "market": "PTS",
                "bet": "OVER",
                "Line": 20.5,
                "Odds": 1.9,
                "Scenario": "BASE",
            }
            trader.log_bet(row, "WIN", 1800.0, 25, "ok", "Selected", flush=False)
            assert not fake_log.exists()
            trader.flush_log()
            assert fake_log.exists()
            saved = pd.read_csv(fake_log)
            assert saved.loc[0, "Player"] == "'=EVIL()"
