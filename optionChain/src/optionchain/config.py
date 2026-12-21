"""Configuration for the optionchain live-order bridge.

Values come from environment variables; ``.env`` / ``.env.local`` /
``.env.example`` files in the project root (or CWD) are loaded as fallbacks
(existing environment variables always win).

Every bridge setting can be overridden with a ``BRIDGE_*`` environment
variable, e.g. ``BRIDGE_DRY_RUN=false``, ``BRIDGE_OPTION_SYMBOL=BANKNIFTY``.
Dhan credentials use the same names as the EMA framework
(``DHAN_CLIENT_ID`` / ``DHAN_ACCESS_TOKEN``).
"""

import os
from dataclasses import dataclass, fields
from pathlib import Path

from dotenv import load_dotenv

# Both projects live in the same root ("old"), so the framework's exports
# directory is derived from this file's location instead of a hardcoded path:
#   <root>/optionChain/src/optionchain/config.py  ->  <root>/ema_backtesting_framework/exports
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXPORTS_DIR = str(_PROJECT_ROOT.parent / "ema_backtesting_framework" / "exports")


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _load_env_files() -> None:
    candidates = [
        Path.cwd() / ".env",
        Path.cwd() / ".env.local",
        Path.cwd() / ".env.example",
        _project_root() / ".env",
        _project_root() / ".env.local",
        _project_root() / ".env.example",
    ]
    for path in candidates:
        if path.is_file():
            load_dotenv(path, override=False)


@dataclass
class BridgeConfig:
    """Live-order bridge settings."""

    # Dhan credentials (shared names with the EMA framework)
    dhan_client_id: str = ""
    dhan_access_token: str = ""

    # Where the framework writes its live exports
    exports_dir: str = DEFAULT_EXPORTS_DIR
    # Explicit execution_state JSON path; auto-detected when empty
    execution_state_path: str = ""

    # Bridge state location
    state_dir: str = "data"
    scrip_master_cache_dir: str = ""  # defaults to state_dir
    scrip_master_url: str = "https://images.dhan.co/api-data/api-scrip-master.csv"

    # Option contract selection
    option_symbol: str = "NIFTY"
    option_expiry: str = "monthly"   # "weekly" | "monthly" | DD-MMM-YYYY | YYYY-MM-DD
    option_expiry_max_days: int = 45  # weekly: cap on nearest expiry; monthly: window for furthest expiry
    strike_tolerance: float = 50.0  # points up/down around the strike target
    strike_offset: float = 120.0    # points ITM from entry_price (PE: above spot,
                                    # CE: below spot). 0 = legacy nearest-strike.
                                    # Deep-ITM picks cut theta/vega bleed so the
                                    # option tracks the index ~1:1 intraday.
    default_lot_size: int = 75      # fallback when scrip master is unavailable

    # Order parameters
    exchange_segment: str = "NSE_FNO"
    product_type: str = "INTRADAY"
    order_type: str = "MARKET"
    validity: str = "DAY"

    # Loop / safety
    poll_seconds: float = 2.0       # polling fallback interval (watcher mode is event-driven)
    watch_debounce_ms: int = 100    # coalesce file-change events (watcher mode)
    phantom_exit_ticks: int = 3     # ticks a position may be missing from both
                                    # framework lists before it is retired
    once: bool = False
    dry_run: bool = True            # NEVER place real orders unless set false
    record_premiums: bool = True    # auto-fill OptionEntryPr/OptionExitPr
    max_open_positions: int = 3
    max_daily_orders: int = 20
    entry_retry_attempts: int = 3
    # Skip open_positions whose entry_time is older than this many minutes.
    # When the framework promotes a new winner mid-session, that winner's
    # whole-day simulation lands in open_positions at once - without this
    # guard the bridge would enter hours-old signals at current prices.
    # 0 or negative disables the filter.
    max_entry_age_minutes: int = 10
    eod_square_off: bool = True
    eod_square_off_time: str = "15:20"  # IST

    @classmethod
    def load(cls) -> "BridgeConfig":
        _load_env_files()
        cfg = cls()
        for f in fields(cls):
            env = os.getenv(f"BRIDGE_{f.name.upper()}", None)
            if env is None:
                continue
            default = f.default
            if isinstance(default, bool):
                setattr(cfg, f.name, env.strip().lower() in ("1", "true", "yes", "on"))
            elif isinstance(default, int):
                try:
                    setattr(cfg, f.name, int(env))
                except ValueError:
                    pass
            elif isinstance(default, float):
                try:
                    setattr(cfg, f.name, float(env))
                except ValueError:
                    pass
            else:
                setattr(cfg, f.name, env)
        cfg.dhan_client_id = os.getenv("DHAN_CLIENT_ID", "").strip()
        cfg.dhan_access_token = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
        return cfg
