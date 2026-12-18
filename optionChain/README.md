# optionChain 👋

Welcome! This repo does two jobs:

1. **Option chain analysis** - fetch NSE option chain data (indices and stocks) and export it to CSV with key metrics: total OI, PCR (OI and volume), IV and per-strike quotes.
2. **Live order bridge** - mirror the EMA framework's paper `execution_state_*.json` into real-market Dhan orders (buy CE/PE on open signals, square off on close signals).

> NSE data comes from `nseindia.com`'s public endpoints. Respect their rate limits; for any serious trading use, rely on a licensed feed.

## Live order bridge (Dhan)

Every day the EMA framework (`ema_backtesting_framework`) writes
`exports/live_feed_YYYYMMDD/execution_state_YYYY-MM-DD.json` while the live
market run is active. The bridge watches that file and mirrors it to your
real Dhan account:

| framework JSON | bridge action |
|---|---|
| position appears in `open_positions` | **buy** the option: `direction BUY` -> CE, `direction SELL` -> PE, strike at `BRIDGE_STRIKE_OFFSET` points ITM of `entry_price` (`0` = nearest strike, within `BRIDGE_STRIKE_TOLERANCE` points), `quantity` in lots (Dhan qty = lots x lot size from the Dhan scrip master) |
| position moves to `closed_positions` (matched by `entry_time` + `entry_price`) | **sell** the same contract to square off |
| after `BRIDGE_EOD_SQUARE_OFF_TIME` (IST) | square off everything still open |

### Flowchart

```mermaid
flowchart TD
    START([Start bridge]) --> WATCH[Wait for execution_state file change<br/>event-driven file watcher<br/>fallback: poll every BRIDGE_POLL_SECONDS]
    WATCH --> FIND{execution_state JSON found?<br/>exports/live_feed_YYYYMMDD/}
    FIND -- no --> WATCH
    FIND -- yes --> LOAD[Load open_positions + closed_positions]

    LOAD --> EACH{For each open position}
    EACH -- "new (not tracked)" --> RESOLVE[Resolve option contract<br/>BUY = CE | SELL = PE<br/>nearest strike within ±50 pts<br/>weekly expiry, lot size from scrip master]
    RESOLVE --> RESOK{Contract resolved?}
    RESOK -- no --> RETRY[Mark RETRY<br/>retry next tick]
    RESOK -- yes --> DRY{DRY_RUN?}
    DRY -- yes --> LOGB[Log: would BUY qty=lots x lot size]
    DRY -- no --> CAPS{Safety caps OK?<br/>max open positions<br/>max daily orders}
    CAPS -- no --> SKIP[Skip + warning]
    CAPS -- yes --> BUY[Place BUY order on Dhan]
    BUY -- success --> OPEN[status = OPEN<br/>save orderId]
    BUY -- failure --> RETRY

    EACH -- "already tracked" --> CHECK{Tracked position<br/>still OPEN?}
    OPEN --> CHECK
    LOGB --> CHECK
    SKIP --> CHECK

    CHECK -- "still in open_positions" --> KEEP[Keep OPEN]
    CHECK -- "moved to closed_positions<br/>matched by entry_time + entry_price" --> VERIFY[Verify broker long position]
    VERIFY -- "position exists" --> SELL[Place SELL order on Dhan]
    SELL --> EXITED[status = EXITED<br/>record framework exit info]
    VERIFY -- "no broker position" --> NOSELL[EXITED without selling<br/>never create a short]
    CHECK -- "missing from both lists" --> WAIT[Wait - file mid-rewrite]
    CHECK -- "EOD time reached" --> EOD[EOD square-off SELL]

    KEEP --> SAVE[Save bridge_state_<date>.json]
    EXITED --> SAVE
    NOSELL --> SAVE
    WAIT --> SAVE
    EOD --> SAVE
    SAVE --> WATCH
```

## How to use

```powershell
cd C:\Users\ADMIN\Desktop\old\optionChain
Copy-Item .env.example .env   # then add DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN
.\.venv\Scripts\python.exe main.py bridge --dry-run       # watch: prints every order it WOULD place
.\.venv\Scripts\python.exe main.py bridge --once --dry-run # single scan test
.\.venv\Scripts\python.exe main.py bridge --live           # REAL orders
```

Run it in a second terminal while your live framework run is active. The
bridge uses an **event-driven file watcher** (`watchfiles`): it reacts the
instant the framework rewrites `execution_state_*.json` - no polling delay.
If `watchfiles` is missing it automatically falls back to polling every
`BRIDGE_POLL_SECONDS`. Two reminders: **Dhan order APIs require your static
IP whitelisted** in the Dhan portal, and the default `product_type=INTRADAY`
means the broker auto-squares-off at EOD even if the bridge misses an exit.

## Safety built in

- **Dry run by default** — nothing reaches Dhan until you say `--live`
- **Idempotent across restarts** (`data/bridge_state_YYYY-MM-DD.json`) — never duplicates an order
- **Never creates a short**: checks broker positions before selling
- Caps: `BRIDGE_MAX_OPEN_POSITIONS=3`, `BRIDGE_MAX_DAILY_ORDERS=20`
- **EOD auto-square-off** at 15:20 IST; entry retries on failure

## Setup details

```powershell
cd C:\Users\ADMIN\Desktop\old\optionChain
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
```

`.env` settings (copy from `.env.example`):

```ini
DHAN_CLIENT_ID=...
DHAN_ACCESS_TOKEN=...
BRIDGE_EXPORTS_DIR=C:\Users\ADMIN\Desktop\old\ema_backtesting_framework\exports
BRIDGE_OPTION_SYMBOL=NIFTY
BRIDGE_OPTION_EXPIRY=monthly        # weekly | monthly | explicit date (e.g. 11-DEC-2026)
BRIDGE_OPTION_EXPIRY_MAX_DAYS=45    # monthly: window for the furthest expiry
BRIDGE_STRIKE_OFFSET=120            # points ITM of entry_price; 0 = nearest strike
BRIDGE_STRIKE_TOLERANCE=50
BRIDGE_DRY_RUN=true                 # !!! keep true until you are sure
```

One-off scan against a specific execution_state file:

```powershell
python main.py bridge --once --state-file C:\path\to\execution_state_2026-12-04.json
```

Bridge state lives in `data/bridge_state_YYYY-MM-DD.json` (one file per trading
day) so restarts never duplicate orders and each day keeps its own record.

## Dhan requirements

- Order APIs require your calling IP to be **whitelisted** in the Dhan
  developer portal (static IP).
- F&O `quantity` must be a multiple of the lot size - the bridge multiplies
  framework lots by the lot size from the Dhan scrip master automatically.

## Tests

```powershell
.\.venv\Scripts\python -m pytest
```

## Troubleshooting

- **HTTP 403 from NSE**: NSE's firewall (Akamai) blocks datacenter, VPN and
  non-Indian IPs. Run from a residential Indian IP. It also rate-limits
  aggressive polling, so add delays if you run this on a schedule.
- **No data for a symbol**: check the symbol spelling and instrument type
  (`index` vs `stock`).
- **Bridge "contract resolution failed"**: check the scrip-master cache
  (`data/scrip_master_YYYYMMDD.csv`), the symbol name and the expiry format.

## Project layout

```
optionChain/
├── main.py                      # entry point (adds src/ to sys.path)
├── src/optionchain/
│   ├── models.py                # dataclasses for quotes
│   ├── chain.py                 # option chain parsing + summary metrics
│   ├── config.py                # .env based configuration
│   ├── dhan_client.py           # minimal Dhan API v2 client (orders/positions)
│   ├── scrip_master.py          # Dhan scrip-master CSV -> option contracts
│   ├── execution_state.py       # framework execution_state reading/diffing
│   ├── bridge.py                # live order bridge core
│   └── cli.py                   # argparse CLI
├── tests/
├── data/                        # CSV/state outputs (gitignored)
├── .env.example
└── requirements.txt
```
