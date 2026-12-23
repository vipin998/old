# Troubleshooting

## "Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN"

The Dhan config loader could not find credentials. Copy `.env.example` to
`.env`, fill both values, and keep the file out of version control. The Free
Plan returns `DH-902 Invalid_Access` — market data requires the Data APIs
plan.

## Feed connects but no bars arrive

* The NIFTY index segment has no `Full` packets; the client automatically
  degrades `full` → `quote`. Do not rely on `full` for indices.
* Check `security_id`/`exchange_segment` (`13` / `IDX_I` for NIFTY 50).
* `805` disconnect = active WebSocket connection limit exceeded (another
  process is using the feed).

## "File not found: max_target_template.json"

The answers flow resolves the path relative to the working directory
(preserved original behaviour). Run from the project root and answer
`config/max_target_template.json`, or copy the template next to your working
directory. TOML mode fails loudly instead.

## Market closed at start → snapshot prompt

When the engine starts outside market hours it offers `[W]ait / [S]napshot /
[E]xit`. With a piped answers file, EOF selects `S` (one-shot snapshot on the
latest REST data) — the same behaviour as the original.

## "Insufficient trade bars … (Warning only in live mode)"

The indicator warm-up consumed most of the fetched range. Increase
`LIVE_FEED_WARMUP_DAYS` or reduce the timeframe set. In live mode this is a
warning; in historical mode (original project) it aborts.

## Reconnect loop / "feed thread stopped; reconnecting"

* Transient disconnects retry with exponential backoff
  (`LIVE_FEED_RECONNECT_BACKOFF_SEC` → `…_MAX_SEC`), up to
  `LIVE_FEED_RECONNECT_MAX` attempts.
* Stale ticks (`LIVE_FEED_STALE_TIMEOUT_SEC`, default 30 s) force a
  reconnect.
* Fatal codes (806-809) stop the client: subscription required, token
  expired, invalid client ID, auth failed.

## Tests fail with date-dependent values

The regression suite pins the recorded window and freezes the clock. If you
re-run it after changing fixtures or source, the pinned drift in
`tests/regression/test_live_session_equivalence.py` will fail loudly — read
`docs/EXTRACTION.md` before touching the pins.

## Windows file-lock errors during scans

Config/CSV reads go through `storage/file_io.py`, which uses sharing-friendly
open flags and retries transient `PermissionError`s — the original's
worker-file-lock protection is preserved.

## Execution-state JSON not updating

`RESEARCH_MODE=1` suppresses every execution-state write by design. The
ledger is written atomically (`.tmp` + `os.replace`); watchers must ignore
`*.tmp` files.
