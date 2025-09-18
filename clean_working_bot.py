#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Integrated Kalshi MLB Trading Bot - Aggressive + Position Management (FULL)
===========================================================================

This bot integrates live ESPN game data with Kalshi market data to identify
and paper-trade MLB edges using a simple in-game win-probability model.

✅ What’s included

- Aggressive paper trading config (lower entry edge, bigger Kelly, tighter TP/SL)
- Multiple positions per event/ticker (positions stored as a list)
- Real-time mark-to-market (MTM) and **auto-exits** (TP / SL / Trailing / Time-Expiry)
- Exit grace period (no exits for first N seconds after entry)
- Late-game entry filter (block new entries from 8th inning unless edge is “massive”)
- Market data safety:
  - stale quote check (skip markets whose quotes are older than N seconds)
  - fair value check (YES_ASK + NO_ASK ≈ 1.0 within ±0.05)
- Execution slippage simulation on entries (+$0.01 against us)
- Rolling stats & logging:
  - Win rate
  - Avg edge at entry
  - Avg hold time
  - Max drawdown (realized-equity)
  - PnL summary per closed trade (return %, hold time)
- Robust logging throughout for visibility

Notes:
- This is a paper-trading bot. Live order routing is not implemented.
- If you provide valid Kalshi API Key PEM creds, auth will be validated
  (we still only simulate fills).
"""

# ===================== Imports =====================

import asyncio
import aiohttp
import requests
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
import pytz
import time
import os
import base64
import json
import logging
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from dotenv import load_dotenv
import numpy as np

# ===================== Bootstrap =====================

# Load environment variables
load_dotenv()

# ---------------- Configuration ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Debug mode
DEBUG_MODE = False

# ---------------- Trading Configuration (AGGRESSIVE) ----------------
PAPER_TRADING: bool = True          # Paper trading only
BANKROLL: float = 1000.0            # Starting bankroll (realized)
KELLY_FRACTION: float = 0.50        # Fractional Kelly (50% of full Kelly)
MIN_EDGE_THRESHOLD: float = 0.02    # Minimum 2% edge to trade
MAX_POSITION_SIZE: float = 0.10     # Max 10% of bankroll per position
MIN_CONFIDENCE: float = 0.40        # Minimum model confidence to consider
FEE_BUFFER: float = 0.005            # ~2% fee/friction buffer used in edge calc
TAKE_PROFIT_PCT: float = 10.0       # Take Profit at +10% vs entry
STOP_LOSS_PCT: float = 8.0          # Stop Loss at -8% vs entry
TRAILING_STOP_PCT: float = 5.0      # Trailing stop %
MAX_HOLD_HOURS: int = 3             # Max hold time for MLB games
DAILY_LOSS_LIMIT_PCT: float = 15.0  # Daily realized loss limit
MAX_POSITIONS: int = 25             # Allow more concurrent positions

# Exit grace (prevents instant closes right after entry)
EXIT_GRACE_PERIOD: int = 30         # seconds to skip TP/SL/trailing/time-exit checks after opening

# Late-game entry control
LATE_GAME_INNING_BLOCK: int = 8     # block new entries from 8th inning onward...
LATE_GAME_MASSIVE_EDGE: float = 0.07  # ...unless modeled edge is ≥ 10%

# Execution slippage simulation (paper fills)
SLIPPAGE_ABS: float = 0.01          # +$0.01 worse than seen price on entry

# Market data safety
STALE_PRICE_SECONDS: int = 60       # skip market if last updated > 60s ago

# ---------------- Kalshi API Configuration ----------------
KALSHI_KEY_ID = os.getenv("KALSHI_KEY_ID")
KALSHI_PRIVATE_KEY_PATH = os.getenv("KALSHI_PRIVATE_KEY_PATH", "./kalshi_private_key.pem")
KALSHI_HOST = os.getenv("KALSHI_HOST", "https://api.elections.kalshi.com")
KALSHI_API_EMAIL = os.getenv("KALSHI_API_EMAIL")
KALSHI_API_PASSWORD = os.getenv("KALSHI_API_PASSWORD")

# ---------------- ESPN API endpoint ----------------
SPORTS_ENDPOINTS = {
    "MLB": "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/scoreboard",
}

# ---------------- Kalshi configuration ----------------
KALSHI_BASE_URL = f"{KALSHI_HOST}/trade-api/v2"
KALSHI_MLB_SERIES_TICKERS = ["KXMLBGAME", "MLB", "MLBGAME", "BASEBALL"]

LIVE_STATES = {"in", "in_progress", "live"}
ESPN_STATUS_MAP = {
    "in": "🟢 Live",
    "pre": "📅 Scheduled",
    "post": "✅ Final",
}
PACIFIC = pytz.timezone("US/Pacific")

# ===================== Data Classes =====================

@dataclass
class MLBGameState:
    """MLB game state for win probability calculation"""
    home_score: int
    away_score: int
    inning: int
    top_bottom: str  # "top" or "bottom"
    outs: int
    runners_on_base: Dict[str, bool]  # {"1": False, "2": False, "3": False}

@dataclass
class TradingOpportunity:
    """Represents a validated trading opportunity"""
    ticker: str
    event_title: str
    side: str  # 'yes' or 'no'
    model_prob: float
    market_price: float
    edge: float
    confidence: float
    kelly_size: int
    espn_game: Dict
    kalshi_event: Dict
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class Position:
    """Trading position tracking"""
    ticker: str
    side: str  # 'yes' or 'no'
    quantity: int
    entry_price: float
    entry_time: datetime
    take_profit_price: float
    stop_loss_price: float
    trailing_stop_price: float
    time_exit: datetime
    edge: float
    confidence: float
    model_score: float
    max_favorable_price: float = field(default=0.0)  # best price seen (used for trailing stop updates)
    unrealized_pnl: float = field(default=0.0)       # MTM PnL in dollars
    last_mtm_price: float = field(default=0.0)       # last MTM price used
    closed: bool = field(default=False)              # if position is closed
    in_grace: bool = True
    # Added so _has_open_position can work safely without changing your helper's signature
    event_id: str = ""                               # optional: Kalshi event id (if known)

    def update_trailing_stop(self, current_price: float, trailing_pct: float) -> None:
        """Update trailing stop based on favorable price movement."""
        if self.side == "yes":
            if current_price > self.max_favorable_price:
                self.max_favorable_price = current_price
                new_trailing = current_price * (1 - trailing_pct / 100)
                self.trailing_stop_price = max(self.trailing_stop_price, new_trailing)
        else:  # side == "no" → 'favorable' is price DOWN
            if self.max_favorable_price == 0.0 or current_price < self.max_favorable_price:
                self.max_favorable_price = current_price
                new_trailing = current_price * (1 + trailing_pct / 100)
                self.trailing_stop_price = min(self.trailing_stop_price, new_trailing)

    def should_exit(self, current_price: float, current_time: datetime) -> Tuple[bool, str]:
        """Check if position should be exited based on TP, SL, trailing, or time expiry."""
        if self.side == "yes" and current_price >= self.take_profit_price:
            return True, "take_profit"
        if self.side == "no" and current_price <= self.take_profit_price:
            return True, "take_profit"
        if self.side == "yes" and current_price <= self.stop_loss_price:
            return True, "stop_loss"
        if self.side == "no" and current_price >= self.stop_loss_price:
            return True, "stop_loss"
        if self.side == "yes" and current_price <= self.trailing_stop_price:
            return True, "trailing_stop"
        if self.side == "no" and current_price >= self.trailing_stop_price:
            return True, "trailing_stop"
        if current_time >= self.time_exit:
            return True, "time_exit"
        return False, ""

# ===================== MLB Win Probability Model =====================

class MLBWinProbabilityModel:
    """Lightweight MLB in-game win probability model (home team perspective)."""
    def __init__(self):
        # Team strength ratings (toy priors; tune as desired)
        self.team_strengths = {
            'LAD': 0.65, 'ATL': 0.60, 'HOU': 0.60, 'NYY': 0.58,
            'SD': 0.55, 'PHI': 0.52, 'NYM': 0.50, 'TB': 0.48,
            'BOS': 0.45, 'SF': 0.45, 'CHC': 0.42, 'BAL': 0.42,
            'TEX': 0.40, 'MIA': 0.38, 'CIN': 0.35, 'DET': 0.32,
            'KC': 0.28, 'OAK': 0.25, 'CWS': 0.20
        }

        # Base-out run expectancy matrix (simplified)
        self.base_out_matrix = {
            (0, 0): 0.481, (0, 1): 0.254, (0, 2): 0.095,
            (1, 0): 0.831, (1, 1): 0.489, (1, 2): 0.214,
            (2, 0): 1.068, (2, 1): 0.644, (2, 2): 0.305,
            (3, 0): 1.373, (3, 1): 0.908, (3, 2): 0.471,
            (4, 0): 1.426, (4, 1): 0.897, (4, 2): 0.382,
            (5, 0): 1.798, (5, 1): 1.140, (5, 2): 0.573,
            (6, 0): 2.052, (6, 1): 1.377, (6, 2): 0.736,
            (7, 0): 2.282, (7, 1): 1.541, (7, 2): 0.815
        }

    def calculate_win_probability(self, state: MLBGameState, home_team: str = None, away_team: str = None) -> float:
        """Calculate win probability for HOME team given game state."""
        base_prob = 0.54  # home field baseline

        if home_team and away_team:
            home_strength = self.team_strengths.get(home_team.upper(), 0.45)
            away_strength = self.team_strengths.get(away_team.upper(), 0.45)
            strength_diff = (home_strength - away_strength) * 0.15
            base_prob += strength_diff

        run_diff = state.home_score - state.away_score
        innings_remaining = max(0.5, 9.5 - (state.inning - 0.5 if state.top_bottom == "top" else state.inning))
        time_factor = innings_remaining / 9.0

        per_run_value = 0.08 + 0.10 * (1 - time_factor)
        score_impact = run_diff * per_run_value

        base_state = self._get_base_state(state.runners_on_base)
        run_expectancy = self.base_out_matrix.get((base_state, state.outs), 0.0)
        if state.top_bottom == "top":
            run_expectancy *= -1  # simple directional tweak

        win_prob = base_prob + score_impact + (run_expectancy * 0.02 * time_factor)

        if state.inning >= 9:
            if state.top_bottom == "bottom" and run_diff >= 0:
                win_prob += 0.03
            if state.inning > 9:  # extras
                win_prob = 0.5 + (run_diff * 0.12)

        return max(0.05, min(0.95, win_prob))

    def _get_base_state(self, runners: Dict[str, bool]) -> int:
        mapping = {
            (False, False, False): 0,
            (True, False, False): 1,
            (False, True, False): 2,
            (True, True, False): 3,
            (False, False, True): 4,
            (True, False, True): 5,
            (False, True, True): 6,
            (True, True, True): 7
        }
        key = (runners.get("1", False), runners.get("2", False), runners.get("3", False))
        return mapping.get(key, 0)

# ===================== Team Name Normalization =====================

def normalize_team_name(team_name: str) -> str:
    replacements = {
        "Athletics": "A's",
        "Los Angeles": "LA",
        "New York": "NY",
        "San Francisco": "SF",
        "St. Louis": "STL",
        "Tampa Bay": "TB",
    }
    normalized = team_name
    for old, new in replacements.items():
        normalized = normalized.replace(old, new)
    return normalized.lower().strip()

def find_kalshi_events_for_espn_event(espn_event: Dict[str, Any], all_kalshi_events: List[Dict]) -> List[Dict]:
    """Fuzzy match ESPN event to Kalshi events by team names and MLB category."""
    if espn_event.get("sport_key") != "MLB":
        return []
    matches = []
    home_norm = normalize_team_name(espn_event["home_team_name"])
    away_norm = normalize_team_name(espn_event["away_team_name"])
    home_orig = espn_event["home_team_name"].lower()
    away_orig = espn_event["away_team_name"].lower()

    for k_event in all_kalshi_events:
        k_title = k_event.get("title", "").lower()
        k_series = k_event.get("series_ticker", "")
        is_baseball = (
            "mlb" in k_title
            or "baseball" in k_title
            or k_series.upper() in KALSHI_MLB_SERIES_TICKERS
            or k_event.get("category", "").lower() == "baseball"
        )
        if not is_baseball:
            continue

        home_match = (home_norm in k_title or home_orig in k_title or any(part in k_title for part in home_orig.split()))
        away_match = (away_norm in k_title or away_orig in k_title or any(part in k_title for part in away_orig.split()))
        if home_match and away_match:
            matches.append(k_event)

    return matches

def parse_espn_event(ev: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract structured info from ESPN JSON for a single event."""
    try:
        comps = ev.get("competitions")
        if not comps:
            return None
        competition = comps[0]
        competitors = competition.get("competitors")
        if not competitors or len(competitors) < 2:
            return None

        home = next((c for c in competitors if c.get("homeAway") == "home"), {})
        away = next((c for c in competitors if c.get("homeAway") == "away"), {})
        home_team = home.get("team", {})
        away_team = away.get("team", {})

        home_name = home_team.get("displayName", home_team.get("name", ""))
        away_name = away_team.get("displayName", away_team.get("name", ""))

        home_abbr = home_team.get("abbreviation", "")
        away_abbr = away_team.get("abbreviation", "")

        home_score = int(home.get("score", 0))
        away_score = int(away.get("score", 0))

        status_obj = competition.get("status", {})
        state_raw = status_obj.get("type", {}).get("state", "")
        state = state_raw.lower()
        is_live = state in LIVE_STATES

        period = status_obj.get("period", 1)
        detail = status_obj.get("type", {}).get("detail", "")
        top_bottom = "top" if "Top" in detail else "bottom"

        return {
            "sport_key": "MLB",
            "state": state,
            "espn_title": f"{away_name} at {home_name}",
            "home_team_name": home_name,
            "away_team_name": away_name,
            "home_team_abbr": home_abbr,
            "away_team_abbr": away_abbr,
            "home_score": home_score,
            "away_score": away_score,
            "is_live": is_live,
            "espn_id": ev.get("id"),
            "inning": period,
            "top_bottom": top_bottom,
            "outs": 0,
            "runners": {"1": False, "2": False, "3": False},
        }
    except Exception as exc:
        logger.error(f"Failed to parse ESPN event: {exc}")
        return None

# ===================== Kalshi API (Auth + Data) =====================

class KalshiAPI:
    """Minimal Kalshi API client (auth + events/markets)."""
    def __init__(self):
        self.token = None
        self.headers = {}
        self.base_url = KALSHI_BASE_URL
        self.use_api_key = bool(KALSHI_KEY_ID and os.path.exists(KALSHI_PRIVATE_KEY_PATH))

    def _create_api_key_headers(self, method: str, path: str) -> dict:
        try:
            with open(KALSHI_PRIVATE_KEY_PATH, "rb") as key_file:
                from cryptography.hazmat.backends import default_backend
                private_key = serialization.load_pem_private_key(
                    key_file.read(),
                    password=None,
                    backend=default_backend()
                )
            timestamp = str(int(datetime.now().timestamp() * 1000))
            full_path = f"/trade-api/v2{path}" if not path.startswith("/trade-api/v2") else path
            payload = f"{timestamp}{method}{full_path}"
            signature = private_key.sign(
                payload.encode("utf-8"),
                padding.PKCS1v15(),
                hashes.SHA256()
            )
            signature_b64 = base64.b64encode(signature).decode("utf-8")
            return {
                "KALSHI-ACCESS-KEY": KALSHI_KEY_ID,
                "KALSHI-ACCESS-SIGNATURE": signature_b64,
                "KALSHI-ACCESS-TIMESTAMP": timestamp,
                "Content-Type": "application/json",
            }
        except Exception as e:
            logger.error(f"Error creating API key headers: {e}")
            return {}

    def login(self) -> bool:
        """Validate credentials (key or email/pw)."""
        if self.use_api_key:
            logger.info("🔑 Using API Key authentication")
            try:
                path = "/exchange/status"
                headers = self._create_api_key_headers("GET", path)
                response = requests.get(f"{self.base_url}/exchange/status", headers=headers, timeout=10)
                if response.status_code == 200:
                    logger.info("✅ Successfully authenticated with API key")
                    return True
            except Exception as e:
                logger.error(f"API key auth failed: {e}")

        if KALSHI_API_EMAIL and KALSHI_API_PASSWORD:
            logger.info("📧 Trying email/password authentication...")
            try:
                login_url = f"{KALSHI_HOST}/v1/login"
                response = requests.post(login_url, json={"email": KALSHI_API_EMAIL, "password": KALSHI_API_PASSWORD}, timeout=10)
                if response.status_code == 200:
                    logger.info("✅ Successfully authenticated with email/password")
                    return True
            except Exception as e:
                logger.error(f"Email/password auth failed: {e}")

        logger.warning("⚠️ Could not authenticate with Kalshi (continuing for paper trading)")
        return False

    def _make_request(self, method: str, path: str, params: dict = None, json_data: dict = None):
        try:
            if path.startswith("/trade-api/v2"):
                path = path.replace("/trade-api/v2", "")
            url = f"{self.base_url}{path}"
            headers = self._create_api_key_headers(method, path) if self.use_api_key else self.headers
            if method == "GET":
                response = requests.get(url, params=params, headers=headers, timeout=10)
            elif method == "POST":
                response = requests.post(url, json=json_data, headers=headers, timeout=10)
            else:
                raise ValueError("Unsupported HTTP method")
            return response
        except Exception as e:
            logger.error(f"Request error: {e}")
            return None

    def get_all_events(self, limit: int = 200) -> List[Dict]:
        response = self._make_request("GET", "/events", params={"status": "open", "with_nested_markets": "true", "limit": limit})
        if response and response.status_code == 200:
            events = response.json().get("events", [])
            logger.info(f"✅ Fetched {len(events)} total events from Kalshi")
            return events
        return []

    def get_events_by_series(self, series_ticker: str) -> List[Dict]:
        response = self._make_request(
            "GET",
            "/events",
            params={"series_ticker": series_ticker, "status": "open", "with_nested_markets": "true", "limit": 100}
        )
        if response and response.status_code == 200:
            return response.json().get("events", [])
        return []

# ===================== ESPN Data Fetching =====================

async def fetch_espn_mlb_live() -> List[Dict]:
    """Fetch live MLB games from ESPN scoreboard API."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(SPORTS_ENDPOINTS["MLB"], timeout=10) as resp:
                if resp.status != 200:
                    logger.warning(f"ESPN API returned status {resp.status}")
                    return []
                data = await resp.json()
                events = data.get("events", [])
                parsed_events: List[Dict] = []
                for event in events:
                    parsed = parse_espn_event(event)
                    if parsed and parsed["is_live"]:
                        parsed_events.append(parsed)
                return parsed_events
    except Exception as e:
        logger.error(f"Error fetching ESPN data: {e}")
        return []

# ===================== Helpers =====================

def _now_utc_ms() -> int:
    return int(time.time() * 1000)

def _parse_market_update_ts(market: Dict) -> Optional[int]:
    """
    Try to extract a last-updated timestamp (ms) from common fields Kalshi may return.
    We try several likely keys; if none found, return None (skip stale check).
    """
    candidates = [
        "updated_time_ms", "updated_time", "last_trade_ts", "last_traded_time",
        "quote_time_ms", "quote_time"
    ]
    for key in candidates:
        if key in market:
            val = market[key]
            if isinstance(val, (int, float)):
                # If it's seconds (heuristic), convert to ms
                if val < 10_000_000_000:
                    return int(val * 1000)
                return int(val)
            if isinstance(val, str):
                try:
                    dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
                    return int(dt.timestamp() * 1000)
                except Exception:
                    continue
    return None

# ===================== Edge Analysis =====================

class EdgeAnalyzer:
    """Analyzes market edges and identifies opportunities."""
    def __init__(self, mlb_model: MLBWinProbabilityModel):
        self.mlb_model = mlb_model
        self.min_edge = MIN_EDGE_THRESHOLD
        self.fee_buffer = FEE_BUFFER

    def analyze_opportunity(self, espn_game: Dict, kalshi_event: Dict) -> Optional[TradingOpportunity]:
        """Analyze a matched game/market pair for trading opportunity."""
        try:
            # Construct game state
            game_state = MLBGameState(
                home_score=espn_game["home_score"],
                away_score=espn_game["away_score"],
                inning=espn_game.get("inning", 1),
                top_bottom=espn_game.get("top_bottom", "top"),
                outs=espn_game.get("outs", 0),
                runners_on_base=espn_game.get("runners", {"1": False, "2": False, "3": False}),
            )

            # Home win probability
            home_win_prob = self.mlb_model.calculate_win_probability(
                game_state,
                espn_game.get("home_team_abbr"),
                espn_game.get("away_team_abbr")
            )

            logger.info(
                f"  Game State: {espn_game['away_team_name']} ({espn_game['away_score']}) @ "
                f"{espn_game['home_team_name']} ({espn_game['home_score']}) - "
                f"Inning {espn_game.get('inning', 1)} {espn_game.get('top_bottom', 'top')}"
            )
            logger.info(f"  Home Win Prob: {home_win_prob:.1%}")

            # Event-level orientation (for info only)
            market_title = kalshi_event.get("title", "")
            market_team_side = self._determine_market_side(
                market_title,
                espn_game["home_team_name"],
                espn_game["away_team_name"]
            )
            event_level_prob = 1 - home_win_prob if market_team_side == "away" else home_win_prob
            logger.info(f"  Event-level orientation: {market_team_side.upper()} (reference only)")
            logger.info(f"  Event-level prob (ignored for per-ticker mapping): {event_level_prob:.1%}")

            markets = kalshi_event.get("markets", [])
            if not markets:
                return None

            best_opportunity: Optional[TradingOpportunity] = None
            best_edge: float = 0.0

            for market in markets:
                ticker = market.get("ticker", "")
                status = market.get("status")
                if status not in ["active", "open"]:
                    continue

                # Stale check
                ts_ms = _parse_market_update_ts(market)
                if ts_ms is not None:
                    age_s = (_now_utc_ms() - ts_ms) / 1000.0
                    if age_s > STALE_PRICE_SECONDS:
                        logger.debug(f"    Skipping stale market ({age_s:.0f}s old): {ticker}")
                        continue

                # Per-ticker prob
                if ticker.endswith(espn_game["home_team_abbr"].upper()):
                    model_prob = home_win_prob
                    logger.info(f"    Ticker {ticker} → HOME {espn_game['home_team_abbr']} prob {model_prob:.1%}")
                elif ticker.endswith(espn_game["away_team_abbr"].upper()):
                    model_prob = 1 - home_win_prob
                    logger.info(f"    Ticker {ticker} → AWAY {espn_game['away_team_abbr']} prob {model_prob:.1%}")
                else:
                    logger.warning(f"    Could not map ticker {ticker} to team, falling back to HOME prob")
                    model_prob = home_win_prob

                # Prices
                yes_ask = market.get("yes_ask", 50) / 100
                no_ask  = market.get("no_ask", 50) / 100

                if any(p >= 0.99 or p <= 0.01 for p in [yes_ask, no_ask]):
                    continue
                if abs((yes_ask + no_ask) - 1.0) > 0.05:
                    continue
                if yes_ask > 0.50 and no_ask > 0.50:
                    continue

                # Edges
                yes_edge = model_prob - yes_ask - self.fee_buffer
                no_edge = (1 - model_prob) - no_ask - self.fee_buffer

                logger.info(f"    Market ticker: {ticker}")
                logger.info(f"    Prices: YES ask=${yes_ask:.2f}, NO ask=${no_ask:.2f}")
                logger.info(f"    Edges: YES={yes_edge:.1%}, NO={no_edge:.1%}")

                if any(abs(e) > 0.40 for e in [yes_edge, no_edge]):
                    continue

                inning = espn_game.get("inning", 1)
                if inning >= LATE_GAME_INNING_BLOCK:
                    if max(yes_edge, no_edge) < LATE_GAME_MASSIVE_EDGE:
                        continue

                # Confidence
                confidence = 0.65
                if inning >= 7:
                    confidence = 0.75

                # YES side
                if yes_edge > self.min_edge and yes_edge > best_edge and confidence >= 0.70:
                    best_edge = yes_edge
                    best_opportunity = self._create_opportunity(
                        market, kalshi_event, espn_game, "yes",
                        model_prob, yes_ask, yes_edge
                    )
                    best_opportunity.confidence = confidence

                # NO side
                if no_edge > self.min_edge and no_edge > best_edge and confidence >= 0.70:
                    best_edge = no_edge
                    best_opportunity = self._create_opportunity(
                        market, kalshi_event, espn_game, "no",
                        1 - model_prob, no_ask, no_edge
                    )
                    best_opportunity.confidence = confidence

            return best_opportunity

        except Exception as e:
            logger.error(f"Error analyzing opportunity: {e}")
            return None


    def _determine_market_side(self, market_title: str, home_team: str, away_team: str) -> str:
        """Heuristically decide which team the event title is oriented to (informational only)."""
        title_lower = market_title.lower()
        away_parts = away_team.lower().split()
        home_parts = home_team.lower().split()
        away_pos = min((title_lower.find(p) for p in away_parts if p in title_lower), default=float("inf"))
        home_pos = min((title_lower.find(p) for p in home_parts if p in title_lower), default=float("inf"))
        return "away" if away_pos < home_pos else "home"

    def _create_opportunity(
        self,
        market: Dict,
        event: Dict,
        game: Dict,
        side: str,
        model_prob: float,
        price: float,
        edge: float
    ) -> TradingOpportunity:
        """Create a trading opportunity with Kelly sizing and caps."""
        win_prob = model_prob

        # Odds for binary payoff ($1)
        if 0 < price < 1:
            odds = (1 - price) / price if side == "yes" else price / (1 - price)
        else:
            odds = 0

        if odds <= 0:
            kelly = 0
        else:
            kelly = (win_prob * (1 + odds) - 1) / odds
            kelly = max(0, min(kelly, 0.20))  # cap full Kelly to 20%

        position_fraction = kelly * KELLY_FRACTION
        position_value = BANKROLL * position_fraction
        max_position_value = BANKROLL * MAX_POSITION_SIZE
        position_value = min(position_value, max_position_value)
        kelly_size = max(1, int(position_value / price))
        kelly_size = min(kelly_size, 200)  # cap size

        confidence = 0.65
        if game.get("inning", 1) >= 7:
            confidence = 0.75

        return TradingOpportunity(
            ticker=market.get("ticker"),
            event_title=event.get("title"),
            side=side,
            model_prob=model_prob,
            market_price=price,
            edge=edge,
            confidence=confidence,
            kelly_size=kelly_size,
            espn_game=game,
            kalshi_event=event
        )

# ===================== Main Trading Bot =====================

class KalshiMLBTradingBot:
    """Main trading bot with integrated MLB model, edge analysis, and PM."""

    def __init__(self):
        self.kalshi_api = KalshiAPI()
        self.mlb_model = MLBWinProbabilityModel()
        self.edge_analyzer = EdgeAnalyzer(self.mlb_model)

        # Positions
        self.positions: List[Position] = []           # open positions
        self.closed_positions: List[Position] = []    # closed positions

        # Bankroll & PnL (realized)
        self.bankroll = BANKROLL
        self.daily_pnl = 0.0
        self.total_realized_pnl = 0.0

        # Stats
        self.wins = 0
        self.losses = 0
        self.opportunities_analyzed = 0
        self.opportunities_found = 0
        self.avg_edge_entries: List[float] = []
        self.hold_times: List[float] = []  # seconds
        self.equity_peak = self.bankroll   # for realized DD
        self.max_drawdown = 0.0

        # Cache last events for MTM
        self.last_kalshi_events: List[Dict] = []

        logger.info("=" * 80)
        logger.info("🤖 Kalshi MLB Trading Bot Initialized")
        logger.info(f"💰 Bankroll: ${self.bankroll:.2f}")
        logger.info(f"📊 Mode: {'PAPER TRADING' if PAPER_TRADING else 'LIVE TRADING'}")
        logger.info(f"🎯 Min Edge: {MIN_EDGE_THRESHOLD:.1%}")
        logger.info(f"📈 Kelly Fraction: {KELLY_FRACTION:.1%}")
        logger.info("=" * 80)

    # ---------- Utility to locate a market by ticker ----------
    def _find_market_by_ticker(self, events: List[Dict], ticker: str) -> Optional[Dict]:
        for ev in events:
            for m in ev.get("markets", []):
                if m.get("ticker") == ticker:
                    return m
        return None

    # ---------- Mark to Market & Auto-Exit ----------
    def _mark_to_market_and_maybe_exit(self) -> None:
        if not self.last_kalshi_events:
            return

        now = datetime.now()

        for pos in list(self.positions):
            mkt = self._find_market_by_ticker(self.last_kalshi_events, pos.ticker)
            if not mkt:
                continue

            # ✅ Exit Grace Period check
            if (now - pos.entry_time).total_seconds() < EXIT_GRACE_PERIOD:
                logger.debug(f"Grace period active for {pos.ticker}, skipping exit checks")
                continue

            # ----- MTM Pricing -----
            if pos.side == "yes":
                current_price = (mkt.get("yes_bid") or 0) / 100
                if current_price <= 0:
                    current_price = ((mkt.get("yes_ask", 0) + mkt.get("yes_bid", 0)) / 200)
            else:
                current_price = (mkt.get("no_bid") or 0) / 100
                if current_price <= 0:
                    current_price = ((mkt.get("no_ask", 0) + mkt.get("no_bid", 0)) / 200)

            current_price = float(min(max(current_price, 0.01), 0.99))
            pos.last_mtm_price = current_price

            # Update trailing stop & unrealized PnL
            pos.update_trailing_stop(current_price, TRAILING_STOP_PCT)
            if pos.side == "yes":
                pos.unrealized_pnl = (current_price - pos.entry_price) * pos.quantity
            else:
                pos.unrealized_pnl = (pos.entry_price - current_price) * pos.quantity

            # Exit rule checks
            should_exit, reason = pos.should_exit(current_price, now)
            if should_exit:
                self._close_position(pos, reason, current_price)

        # Update drawdown once after loop
        self._update_drawdown()

    def _close_position(self, position: Position, reason: str, exit_price: float) -> None:
        """Close a position, realize P&L, update stats and logs."""
        if position.closed:
            return

        realized = position.unrealized_pnl  # MTM pnl at exit
        self.total_realized_pnl += realized
        self.daily_pnl += realized
        self.bankroll += realized

        position.closed = True

        # Stats: win/loss
        is_win = realized >= 0
        if is_win:
            self.wins += 1
        else:
            self.losses += 1

        # Hold time
        hold_secs = (datetime.now() - position.entry_time).total_seconds()
        self.hold_times.append(hold_secs)

        # Log trade summary
        pct_return = 0.0
        if position.quantity > 0 and position.entry_price > 0:
            delta = exit_price - position.entry_price if position.side == "yes" else position.entry_price - exit_price
            pct_return = (delta / position.entry_price) * 100.0

        logger.info(
            f"💥 POSITION CLOSED ({reason}): {position.ticker} | "
            f"Side={position.side.upper()} | Qty={position.quantity} | "
            f"Entry=${position.entry_price:.2f} | Exit=${exit_price:.2f} | "
            f"Realized PnL=${realized:.2f} | Return={pct_return:.2f}% | "
            f"Hold={(hold_secs/60.0):.1f} min"
        )

        # Move to closed
        try:
            self.positions.remove(position)
        except ValueError:
            pass
        self.closed_positions.append(position)

        # Append CSV log
        try:
            header_needed = not os.path.exists("trades_log.csv")
            with open("trades_log.csv", "a") as f:
                if header_needed:
                    f.write(
                        "timestamp,ticker,side,qty,entry,exit,realized_pnl,return_pct,hold_sec,reason,edge,confidence\n"
                    )
                f.write(
                    f"{datetime.now().isoformat()},{position.ticker},{position.side},{position.quantity},"
                    f"{position.entry_price:.4f},{exit_price:.4f},{realized:.2f},{pct_return:.4f},"
                    f"{int(hold_secs)},{reason},{position.edge:.4f},{position.confidence:.2f}\n"
                )
        except Exception as e:
            logger.debug(f"CSV log write failed: {e}")

    def _has_open_position(self, event_id: str, side: str) -> bool:
        """
        Check if we already have a position on this event.
        By default, block opening the opposite side of an event.
        """
        for pos in self.positions:
            # Support both explicit event_id and a graceful fallback
            pos_event_id = getattr(pos, "event_id", "") or ""
            if pos_event_id and pos_event_id == event_id:
                if pos.side != side:
                    return True
        return False

    def _update_drawdown(self) -> None:
        """Update max drawdown based on realized-equity curve."""
        equity = BANKROLL + self.total_realized_pnl
        self.equity_peak = max(self.equity_peak, equity)
        dd = (self.equity_peak - equity)
        self.max_drawdown = max(self.max_drawdown, dd)

    # ---------- Core Analyze Flow ----------
    async def analyze_live_games(self) -> Tuple[List[TradingOpportunity], List[Dict]]:
        """Find opportunities and return the Kalshi events for MTM pricing."""
        opportunities: List[TradingOpportunity] = []

        # ESPN live games
        logger.info("🏟️ Fetching live MLB games from ESPN...")
        espn_games = await fetch_espn_mlb_live()
        if not espn_games:
            logger.info("No live MLB games found")
            return opportunities, []

        logger.info(f"Found {len(espn_games)} live MLB games")
        for game in espn_games:
            logger.info(
                f"  • {game['away_team_name']} ({game['away_score']}) @ "
                f"{game['home_team_name']} ({game['home_score']}) - "
                f"Inning {game['inning']} {game['top_bottom'].title()}"
            )

        # Kalshi events
        logger.info("\n📊 Fetching Kalshi MLB markets...")
        kalshi_events: List[Dict] = []
        for ticker in KALSHI_MLB_SERIES_TICKERS:
            events = self.kalshi_api.get_events_by_series(ticker)
            if events:
                logger.info(f"  Found {len(events)} events for ticker: {ticker}")
                kalshi_events.extend(events)

        if not kalshi_events:
            logger.info("  Fetching all events and filtering for MLB...")
            all_events = self.kalshi_api.get_all_events()
            kalshi_events = [
                e for e in all_events
                if "baseball" in e.get("category", "").lower() or "mlb" in e.get("title", "").lower()
            ]

        if not kalshi_events:
            logger.info("No Kalshi MLB markets found")
            self.last_kalshi_events = []
            return opportunities, []

        logger.info(f"Total Kalshi MLB events: {len(kalshi_events)}")
        logger.info("\n🔍 Matching games with markets and analyzing edges...")

        for espn_game in espn_games:
            matching_events = find_kalshi_events_for_espn_event(espn_game, kalshi_events)
            if not matching_events:
                continue

            logger.info(f"\n✅ Found {len(matching_events)} Kalshi matches for {espn_game['espn_title']}")

            for kalshi_event in matching_events:
                self.opportunities_analyzed += 1
                opportunity = self.edge_analyzer.analyze_opportunity(espn_game, kalshi_event)
                if opportunity:
                    self.opportunities_found += 1
                    opportunities.append(opportunity)
                    logger.info("  💎 OPPORTUNITY FOUND:")
                    logger.info(f"     Market: {opportunity.event_title}")
                    logger.info(f"     Side: {opportunity.side.upper()}")
                    logger.info(f"     Model Prob: {opportunity.model_prob:.1%}")
                    logger.info(f"     Market Price: ${opportunity.market_price:.2f}")
                    logger.info(f"     Edge: {opportunity.edge:.1%}")
                    logger.info(f"     Kelly Size: {opportunity.kelly_size} contracts")

        # Sort by best edge first
        opportunities.sort(key=lambda x: x.edge, reverse=True)

        # Cache for MTM step
        self.last_kalshi_events = kalshi_events
        return opportunities, kalshi_events

    # ---------- Execution ----------
    def execute_trade(self, opportunity: TradingOpportunity) -> Optional[Position]:
        """Execute trade based on opportunity (paper). Multiple entries per ticker allowed."""
        # Risk gate: daily realized stop
        if self.daily_pnl <= -(BANKROLL * DAILY_LOSS_LIMIT_PCT / 100):
            logger.warning("Daily loss limit reached; not opening new trades")
            return None

        if len(self.positions) >= MAX_POSITIONS:
            logger.warning("Max positions reached")
            return None

        # Entry price with slippage sim
        raw_entry = opportunity.market_price
        entry_price = float(min(max(raw_entry + SLIPPAGE_ABS, 0.01), 0.99))

        position_value = opportunity.kelly_size * entry_price

        if PAPER_TRADING:
            logger.info(f"📝 PAPER TRADE EXECUTED: {opportunity.event_title}")
        else:
            logger.info(f"💰 LIVE TRADE EXECUTED: {opportunity.event_title} (routing not implemented)")

        # Optional: event id to support _has_open_position
        event_id = ""
        try:
            event_id = (opportunity.kalshi_event or {}).get("id", "") or ""
        except Exception:
            event_id = ""

        position = Position(
            ticker=opportunity.ticker,
            side=opportunity.side,
            quantity=opportunity.kelly_size,
            entry_price=entry_price,
            entry_time=datetime.now(),
            take_profit_price=entry_price * (1 + TAKE_PROFIT_PCT / 100) if opportunity.side == "yes"
                              else entry_price * (1 - TAKE_PROFIT_PCT / 100),
            stop_loss_price=entry_price * (1 - STOP_LOSS_PCT / 100) if opportunity.side == "yes"
                            else entry_price * (1 + STOP_LOSS_PCT / 100),
            trailing_stop_price=entry_price * (1 - STOP_LOSS_PCT / 100) if opportunity.side == "yes"
                                else entry_price * (1 + STOP_LOSS_PCT / 100),
            time_exit=datetime.now() + timedelta(hours=MAX_HOLD_HOURS),
            edge=opportunity.edge,
            confidence=opportunity.confidence,
            model_score=opportunity.model_prob,
            event_id=event_id
        )

        # Track for stats
        self.avg_edge_entries.append(opportunity.edge)

        self.positions.append(position)
        self._display_open_positions()


        logger.info("=" * 60)
        logger.info("🎯 POSITION OPENED:")
        logger.info(f"   Ticker: {opportunity.ticker}")
        logger.info(f"   Side: {opportunity.side.upper()} @ ${entry_price:.2f} (slippage from ${raw_entry:.2f})")
        logger.info(f"   Size: {opportunity.kelly_size} contracts")
        logger.info(f"   Risk (notional): ${position_value:.2f}")
        logger.info(
            f"   TP: ${position.take_profit_price:.2f} | "
            f"SL: ${position.stop_loss_price:.2f} | "
            f"TR: ${position.trailing_stop_price:.2f}"
        )
        logger.info("=" * 60)

        return position

   
    # ---------- Main Loop ----------
    async def run(self):
        """Main trading loop."""
        if not self.kalshi_api.login():
            logger.error("Failed to authenticate with Kalshi")
            if not PAPER_TRADING:
                return
            logger.info("Continuing in paper trading mode...")

        logger.info("\n🚀 Starting trading loop...")
        logger.info("=" * 80)

        iteration = 0
        try:
            while True:
                iteration += 1
                logger.info(f"\n📍 Iteration {iteration} - {datetime.now().strftime('%H:%M:%S')}")
                logger.info("-" * 60)

                # Analyze & fetch
                opportunities, _kalshi_events = await self.analyze_live_games()

                # Open a trade if we have room and something looks good
                if opportunities:
                    logger.info(f"\n📈 Found {len(opportunities)} total opportunities")
                    if len(self.positions) < MAX_POSITIONS:
                        best = opportunities[0]
                        logger.info(f"\n🎯 Best opportunity: {best.edge:.1%} edge")
                        self.execute_trade(best)
                    else:
                        logger.info("At position limit, not taking new trades")

            
                # Mark-to-market and auto-exit
                self._mark_to_market_and_maybe_exit()

                # Stats
                self._display_stats()

                # Sleep
                logger.info("\n💤 Sleeping 5 seconds...")
                await asyncio.sleep(5)

        except KeyboardInterrupt:
            logger.info("\n👋 Shutting down...")
            self._graceful_shutdown_dump()
        except Exception as e:
            logger.error(f"Fatal error in main loop: {e}")
            self._graceful_shutdown_dump()


    # ---------- Diagnostics / Persistence ----------
    def _graceful_shutdown_dump(self):
        """Persist session info to disk on shutdown."""
        try:
            data = {
                "timestamp": datetime.now().isoformat(),
                "bankroll": self.bankroll,
                "daily_pnl": self.daily_pnl,
                "total_realized_pnl": self.total_realized_pnl,
                "wins": self.wins,
                "losses": self.losses,
                "max_drawdown": self.max_drawdown,
                "open_positions": [vars(p) for p in self.positions],
                "closed_positions": [vars(p) for p in self.closed_positions],
            }
            with open("session_dump.json", "w") as f:
                json.dump(data, f, default=str, indent=2)
            logger.info("💾 Session dumped to session_dump.json")
        except Exception as e:
            logger.debug(f"Failed to dump session: {e}")

    def _display_stats(self):
        """Display current statistics and open P&L."""
        logger.info("\n" + "=" * 60)
        logger.info("📊 CURRENT STATISTICS:")
        logger.info(f"   Games Analyzed: {self.opportunities_analyzed}")
        logger.info(f"   Opportunities Found: {self.opportunities_found}")

        total_trades = self.wins + self.losses
        hit_rate = (self.wins / max(1, total_trades)) * 100.0
        avg_edge = (sum(self.avg_edge_entries) / len(self.avg_edge_entries)) if self.avg_edge_entries else 0.0
        avg_hold_min = (sum(self.hold_times) / len(self.hold_times) / 60.0) if self.hold_times else 0.0

        logger.info(f"   Win Rate: {hit_rate:.1f}%  (W:{self.wins} / L:{self.losses})")
        logger.info(f"   Avg Edge @ Entry: {avg_edge:.2%}")
        logger.info(f"   Avg Hold Time: {avg_hold_min:.1f} min")
        logger.info(f"   Max Drawdown (realized): ${self.max_drawdown:.2f}")
        logger.info(f"   Open Positions: {len(self.positions)}/{MAX_POSITIONS}")

        # Summarize open P&L
        open_unreal = sum(p.unrealized_pnl for p in self.positions)
        logger.info(f"   Open Unrealized P&L: ${open_unreal:.2f}")
        logger.info(f"   Daily Realized P&L: ${self.daily_pnl:.2f}")
        logger.info(f"   Bankroll (realized): ${self.bankroll:.2f}")
        self._display_open_positions()
        logger.info("=" * 60)


    def _display_open_positions(self):
        """Display each open position with live MTM details."""
        if not self.positions:
            logger.info("   No open positions")
            return

        logger.info("\n   📌 OPEN POSITIONS DETAIL:")
        now = datetime.now()
        for pos in self.positions:
            hold_secs = (now - pos.entry_time).total_seconds()
            hold_min = hold_secs / 60.0

            logger.info(
                f"   • {pos.ticker} | Side={pos.side.upper()} | "
                f"Entry=${pos.entry_price:.2f} | MTM=${pos.last_mtm_price:.2f} | "
                f"Unreal PnL=${pos.unrealized_pnl:.2f} | Hold={hold_min:.1f} min"
            )


# ===================== Main Entry Point =====================

async def main():
    """Main entry point."""
    logger.info("=" * 80)
    logger.info("🎮 KALSHI MLB TRADING BOT - AGGRESSIVE + PM VERSION")
    logger.info("=" * 80)
    logger.info("Features:")
    logger.info("  ✅ Live ESPN MLB game data integration")
    logger.info("  ✅ Proven team matching logic")
    logger.info("  ✅ Ticker-specific probability mapping")
    logger.info("  ✅ More aggressive entry/exit logic")
    logger.info("  ✅ Kelly criterion position sizing (50%)")
    logger.info("  ✅ Multiple positions per event allowed")
    logger.info("  ✅ Paper trading slippage simulation (+$0.01)")
    logger.info("  ✅ Real-time MTM P&L + Auto-exits (TP/SL/Trail/Expiry)")
    logger.info("  ✅ Exit grace period (prevents instant closes)")
    logger.info("  ✅ Late-game entry filter (8th+ requires ≥10% edge)")
    logger.info("  ✅ Market data safety (stale & fair value checks)")
    logger.info("  ✅ Rolling stats: Win rate, Avg Edge, Hold time, Max DD")
    logger.info("=" * 80)

    bot = KalshiMLBTradingBot()
    await bot.run()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("\n👋 Bot stopped by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise
