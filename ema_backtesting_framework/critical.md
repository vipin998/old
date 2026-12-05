# Code Fixes — Prioritized (Highest First)

Sorted by impact: issues that invalidate results > silently produce wrong results > crashes/data loss > performance/resilience > edge cases.

---

## TIER 1: FUNDAMENTALLY INVALIDATES BACKTEST RESULTS

> These issues make all backtest/optimization output unreliable or unreproducible.

| # | Title | Severity | Why Critical |
|---|---|---|---|
| **52** | Look-Ahead Bias in Resampled Data | **CRITICAL** | HTF bars placed at interval start leak future data into every bar's decisions. All backtest PnL is fake. |
| **96** | HTF Anchoring Uses Future Data (Backtest/Live Asymmetry) | **CRITICAL** | Backtest looks at unclosed HTF bars that don't exist in live mode. Shows profits live mode can never replicate. |
| **211** | `.shift(-1)` Reading Future Data via Negative Shift | **CRITICAL** | Any negative shift in backtest loop = future data leak. Instantly invalidates all results. |
| **286** | Data Normalization Applied Before Train/Test Split | **CRITICAL** | Min-max/standardization on full dataset leaks future distribution into past. Look-ahead in optimization. |
| **507** | StandardScaler Fitted on Full Dataset | **CRITICAL** | Same as #286 — future data leaks into scaling parameters. |
| **321** | `pd.merge_asof()` Wrong Direction Returns Future Bar | **CRITICAL** | `direction='forward'` vs `'backward'` — wrong setting = future data merge. |

---

## TIER 2: SILENTLY PRODUCES WRONG RESULTS (NO ERROR, NO CRASH)

> Most dangerous class — backtest completes with no warnings but numbers are wrong.

| # | Title | Severity | Why Critical |
|---|---|---|---|
| **61** | Pandas SettingWithCopy — Silent DataFrame Corruption | **CRITICAL** | Chained assignment writes to temp copy, not original. Original DataFrame unchanged. Zero warning. |
| **51** | NaN / Inf Propagation Guard | **CRITICAL** | One NaN at any indicator level silently propagates through ALL downstream calculations. |
| **62** | Floating Point Equality in SL/TP Exit Triggers | **CRITICAL** | `price == sl_price` can be False at 22500.350000000002 vs 22500.35. SL never hits → max loss. |
| **69** | In-Place Shared DataFrame Corruption | **HIGH** | Multiple components share same DataFrame ref. Modification in one bleeds into another silently. |
| **73** | Multi-Preset Backtest State Leak via Global/Singleton | **HIGH** | Preset N's state bleeds into preset N+1. Same config produces different results depending on run order. |
| **95** | BacktestConfig Mutation by Reference Mid-Run | **HIGH** | Frozen config needed. Optimizer's next combination gets mutated value from prior run. Non-reproducible. |
| **103** | Signal DataFrame Row Order Non-Deterministic | **HIGH** | Signal order varies between Python runs due to hash randomization. Same backtest → different trades. |
| **71** | Trade P&L Accounting in Partial Exit & Multi-TP Paths | **CRITICAL** | Wrong P&L from partial exits — slippage on wrong qty, double-counted costs, phantom profits. |
| **85** | Trade Exit Order on Same-Bar SL+TP | **HIGH** | Bar hits both SL and TP. Which fires first depends on undefined OHLC traversal order. Opposite P&L. |
| **91** | Trailing Stop Corrupted After Partial Exit | **HIGH** | After 50% exit, trailing stop resets to entry instead of continuing from current level. |
| **105** | Slippage Accounting Inconsistency (Entry vs Exit vs Partial) | **HIGH** | Slippage applied differently on entry, full exit, partial exit. P&L doesn't match any real account. |
| **63** | Resampled ATR Period Mismatch Across Timeframes | **HIGH** | ATR(14) on 1m = 14 min; on 15m = 3.5 hrs. Same config, wildly different risk. Optimization picks widest stop (survivorship bias). |
| **64** | Indicator Calculation Before Minimum Warm-Up Bars | **HIGH** | EMA(9) needs ~27 bars for convergence. Signals fire on bar 1 → garbage slope/ATR values → random entries. |
| **80** | Live Mode Trading on Partially-Formed Bar | **HIGH** | Signal on 5-second-old candle treated as complete. #1 cause of live whipsaws that backtest doesn't show. |
| **111** | Next-Bar Confirmation Entry at Wrong Price | **HIGH** | Backtest uses `next.open` (good price), live uses `current_price` mid-bar (worse). Systematic P&L drift. |
| **113** | Multiple TP Levels Both Hit by Same Gap Bar | **HIGH** | Gap jumps past both TP1 and TP2. Backtest fills at staged levels → 20+ pts phantom profit. |
| **54** | Orphaned Position Recovery on Crash/Restart | **HIGH** | Open positions CSV not reconciled. Restart with positions that "exist" locally but not at broker. |
| **60** | Concurrent State Race Condition in Live Scanner | **HIGH** | Threads read/write CSVs simultaneously. Partial writes, corrupted rows. Stability engine reads garbage. |
| **82** | Exception Swallowing → Silent Zero-Signal Output | **HIGH** | Strategy crashes on every bar internally, exceptions caught silently, backtest shows "0 trades". |
| **102** | Paper Fill vs Live Execution P&L Drift | **HIGH** | Backtest assumes `next.open` fill. Live fills are worse. 1.5 PF in backtest → 1.1 PF live. |
| **108** | Order Fill Not Validated Before Marking Trade Active | **HIGH** | Dhan returns `status: 'pending'` or `filled_qty: 0`. Code marks ACTIVE anyway. Paper book ≠ broker reality. |
| **101** | Daily Loss Limit Bypassed on Unrealized P&L | **HIGH** | Only checks closed PnL. Open position -16K bleeding, but closed PnL shows +6K → limit NOT triggered. |
| **110** | Intra-Bar Price Path Affects P&L & Trailing Stop | **HIGH** | Trailing stop updated by `high` vs `close` yields different levels. MFE/MAE inconsistent. |
| **55** | Config Validation & Parameter Sanity Checker | **HIGH** | 100+ params, invalid combos (SL > TP, negative slippage) silently produce garbage. Users debug for hours. |
| **57** | Data Integrity Checks on Fetch | **HIGH** | Price spikes (25000 instead of 22500), duplicate timestamps, partial data silently used. |
| **59** | Timestamp Alignment & IST TZ Edge Cases | **HIGH** | API timestamps in UTC vs IST auto-detected wrong. All times shifted by 5.5 hrs = wrong bars. |
| **84** | Column dtype Silent Mutation (int→float→object) | **HIGH** | `trade_count` becomes float64 after NaN operation. `nan == 0` is False → stability engine wrong status. |
| **92** | Stability Engine NaN on Insufficient Trades | **HIGH** | `NaN * 12.0 = NaN`. Whole score NaN. Preset ranks top/bottom randomly. |
| **76** | Rolling Window NaN at DataFrame Boundaries | **HIGH** | `min_periods=1` vs default → different behavior at start vs middle. Comparisons evaluate to False for NaN. |
| **115** | Loss Streak Counter Contaminated Across Presets | **HIGH** | Preset B inherits preset A's streak. Triggering OFF threshold from prior preset's data. |
| **116** | Silent Worker Death → Counted as "0 Trades" | **HIGH** | Worker OOM-killed, parent marks combination as "0 trades" instead of "not tested". Missing results. |
| **88** | JWT Token Expiry Mid-Session Breaking Live Scanner | **HIGH** | Token expires at 14:00, all API calls fail. Scanner misses entire closing session (most volatile period). |
| **56** | API Rate Limit Circuit Breaker | **HIGH** | 4 threads hit rate limit → all retry → all hit again → exponential backoff cascade. 10x slower. |
| **67** | File Descriptor Exhaustion from CSV Operations | **HIGH** | 100+ file handles on optimization. `OSError: Too many open files` → hours of work lost. |
| **58** | Memory Budget & Data Chunking | **HIGH** | 500MB per backtest × 4 workers = 2GB+. OOM kill or swap on 8GB VPS. |
| **68** | ThreadPoolExecutor Zombie Workers on KeyboardInterrupt | **HIGH** | Ctrl+C doesn't stop workers. Zombie threads consume CPU, block process exit. |
| **79** | Logging RotatingFileHandler Multi-Process Race | **MEDIUM** | File rotation mid-optimization → PermissionError on Windows, garbled interleaved lines. |
| **97** | Preset CSV Corrupted by Concurrent Multi-Worker Appends | **HIGH** | 4 workers append to same CSV → interleaved rows, garbled data. Stability engine broken. |
| **53** | Signal Deduplication Engine | **HIGH** | Same bar fires pin bar + engulfing + crossover + pullback = 4 identical trades. 4x position size. |
| **72** | Empty Trade List Division by Zero | **MEDIUM** | Zero trades → divide by zero in win_rate, profit_factor, all metrics → NaN cascade. |
| **83** | Duplicate Trade ID Collision Across Sessions | **MEDIUM** | Sequential IDs collide when old CSV not cleared. Stability engine merges two sessions' trades. |
| **89** | Backtest Bar Iteration Index Mismatch | **MEDIUM** | `range(len(df))` with non-contiguous index → wrong bar accessed. KeyError or garbage trades. |
| **181** | Trade Opens With NaN SL/TP → Infinite Hold, No Exit | **HIGH** | SL/TP computed as NaN (zero-div or missing data). Position never closes. Runs to EOD as max loss. |
| **167** | Trade Opened With NaN SL/TP — No Exit Plan | **HIGH** | Same as #181 — position with NaN stop runs uncontrolled. |
| **63** | `np.isclose()` Default rtol=1e-5 Too Tight for Prices | **HIGH** | NIFTY at 22500 needs tolerance ~0.05 pts. 1e-5 relative = 0.225 pts absolute → still too tight. |
| **182** | EMA Initial Seed Value NaN → Slope NaN Forever | **HIGH** | EMA seeded with NaN never recovers. All slope-based signals permanently dead. |
| **199** | Overnight Position Not Re-Evaluated at Market Open | **HIGH** | If overnight held, gap > SL/TP at open → position unmanaged at open. |

---

## TIER 3: CAUSES CRASHES, DATA LOSS, OR PERFORMANCE DEGRADATION

| # | Title | Severity | Why Critical |
|---|---|---|---|
| **65** | Date Range Off-by-One in Chunked Data Fetch | **MEDIUM** | Chunk boundary off-by-one → duplicate bars or missing day. Artificial price jumps. |
| **66** | Holiday/Weekend Day Detection Failure | **MEDIUM** | API retries 6 times on holidays. 60 wasted calls, 10 min wasted per year. Misses special trading days. |
| **78** | Pickle Serialization Failure on Cached Objects | **MEDIUM** | Cache with `threading.Lock` can't pickle → worker dies. Optimization throughput silently reduced. |
| **86** | Indicator Calculation Chain Order Dependence | **MEDIUM** | New column insertion breaks all downstream indicators. Works by coincidence of column order. |
| **90** | CSV Read Contention in Multi-Worker Optimization | **MEDIUM** | Windows file locking → PermissionError on concurrent reads. Workers silently killed. |
| **93** | Parallel Chunk Fetch Out-of-Order Merge | **MEDIUM** | Chunks merged without sort → March before January → non-monotonic index → garbage indicators. |
| **94** | Volume Zero vs Missing Indistinguishable | **MEDIUM** | Zero volume treated same as NaN volume. Slippage model: `volume/avg=0` → zero slippage (wrong). |
| **98** | EOD Exit Fencepost at Bar Timestamp Boundary | **MEDIUM** | Checks `time >= 15:20` → exits at 15:20 bar open, not close. Position gets full bar range movement. |
| **99** | Bars-in-Session Inflated for Partial First/Last Days | **MEDIUM** | ATR on day 1 computed from 200 not 375 bars. Wrong ATR → wrong signals for partial first day. |
| **100** | MTF Resample Empty DF for Short Date Ranges | **MEDIUM** | 1hr range resampled to 4h = 0 bars. Optimizer marks "0 trades" → can't distinguish from bad config. |
| **74** | API Response Schema Drift on Dhan API Change | **MEDIUM** | Field renamed, type changed. `None` falls through to NaN chain (#51). Retried 6 times before giving up. |
| **75** | Quantity Lot Size Truncation for NIFTY | **MEDIUM** | `qty=13.33` lots used for paper P&L. Real order needs multiple of 50. Dhan rejects. |
| **77** | Column Name Collision Across Components | **MEDIUM** | BacktestService `signal`(bool) overwritten by Analyzer `signal`(int). Wrong values read. |
| **81** | Backtest Range Silent Truncation | **MEDIUM** | Requested Jan-Mar, API returned Jan15-Mar. Backtest silently truncated. User sees wrong date range. |
| **87** | Missing .env Keys Fall-Through to Defaults | **LOW** | `DHAN_SECURITY_ID` defaults to '13' (NIFTY). User expects BANKNIFTY but backtest on NIFTY. |
| **104** | Scanner Cache Holds Previous Session Data | **MEDIUM** | Cache key lacks date. Yesterday's 1m bars served as "current data" at 09:15. |
| **106** | Metrics Compared Across Incomparable Date Ranges | **MEDIUM** | 1h has 200 days, 1m has 100 days. 1h ranks higher falsely — more data, not better strategy. |
| **107** | Config JSON Silent Parse Failure | **LOW** | Trailing comma in JSON → `except: return {}` → empty grid → "0 combinations, check config." |
| **109** | NIFTY Constituent Change Breaks Correlations | **MEDIUM** | 2019 NIFTY ≠ 2024 NIFTY. Cross-index correlations shift. Multi-year backtest invalid. |
| **112** | Breakeven Stop Too Tight → Immediate Exit After Entry | **MEDIUM** | Buffer too narrow vs ATR. Trade exits at +breakeven right after entry. Net negative after costs. |
| **114** | EMA Slope 0 = Flat Market vs NaN — Indistinguishable | **MEDIUM** | Both suppress entries silently. User can't tell if market is dead or indicators are broken. |
| **117** | CSV Fields With Delimiter Breaking Row Parsing | **MEDIUM** | Manual `f"{a},{b}"` construction. Notes field has commas → extra columns → ParserError. |
| **118** | Float Precision Loss in Chunk State Serialization | **MEDIUM** | JSON float `22575.10` → `22575.1`. Across chunk boundaries, cumulative drift of 0.5+ points. |
| **119** | Timeframe Fallback Not Recomputing ATR Period | **MEDIUM** | Fallback from 4h to 5m. ATR(14) on 5m = 70 min instead of 56 hours. Wrong behavior. |
| **120** | Account Capital Not Updating After Daily P&L | **MEDIUM** | Next day's position sizing uses yesterday's capital. Compounding drift over multi-day. |
| **121** | Price Gap at Open Jumps Past SL/TP | **HIGH** | Gap beyond both SL/TP at open. Position remains open, unmanaged, from prior day. |
| **122** | Optimization Grid Not Validated Against Timeout | **MEDIUM** | 15000 combos × 30s each = 125 hrs. No timeout check → runs forever, silently truncated. |
| **123** | Candle Pattern Detection Requiring Future Bars | **HIGH** | Engulfing/pinbar detection uses `bar[i+1]` data before it exists. Live mode can't replicate. |
| **124** | Trade CSV Sorted by PnL Instead of Chronological | **MEDIUM** | Stability engine rolling window expects chronological order. Sorted by PnL → wrong streaks/scores. |
| **125** | Duplicate Scanner Instances Competing for Same API Key | **MEDIUM** | Two scanners share one API key. Rate limit halved. Both underperform or get banned. |
| **126** | Memory Leak from Unclosed Matplotlib Figures | **MEDIUM** | Optimization with 15K combos. Each combo creates a figure → GBs of leaked memory → OOM. |
| **127** | JSON/CSV Half-Written on Disk Full | **MEDIUM** | Disk full during write → partial file → read as valid corrupt data. No integrity check. |
| **128** | GroupBy Date Splitting Intraday at Midnight Not Session | **MEDIUM** | `groupby(df.index.date)` splits 09:15-15:29 session at midnight. VWAP/day-type wrong for overnight. |
| **129** | `pd.concat()` Axis Mismatch → Duplicate Columns | **MEDIUM** | `axis=1` instead of `axis=0` → columns doubled instead of rows appended. |
| **130** | Config Param Type Coercion from CLI Arg Loses Precision | **MEDIUM** | `--atr-sl-mult 1.5` parsed as string `"1.5"` then `float()` → ok. But `--cooldown 5` as `"5"` → compared to `int`. |
| **131** | Profit Factor Distorted by Single Outlier Trade | **MEDIUM** | One +500pt trade on 50-trade sample inflates PF to 3.0. Excluding it → PF = 1.2 (barely profitable). |
| **132** | Indicator Array Length Mismatch After Resample/Dropna | **MEDIUM** | Dropna removes rows → column lengths differ → concat crash with `ValueError: arrays must all be same length`. |
| **133** | NIFTY Index Has No Tradable Volume → Volume Filters Fail | **MEDIUM** | Index has no volume. All volume filters always pass or always fail (depending on defaults). |
| **134** | EMA Crossover Signal Fires on Bar 0 Before EMAs Valid | **MEDIUM** | Both EMAs NaN on bar 0. NaN > NaN = False. But after ffill → random values at start. |
| **135** | Slippage Asymmetric — Entry Uses Open, Exit Uses Close | **MEDIUM** | Entry slippage based on open, exit on close. Systematic bias in P&L. |
| **136** | Signal Gen Thread Blocks Scanner Polling Loop | **MEDIUM** | Signal computation takes 200ms. Scanner misses 3 polls → stale data → missed entries. |
| **137** | Dhan API Returns Stale/Cached Data | **MEDIUM** | Server-side cache returns yesterday's data. Backtest trades on old prices → wrong P&L. |
| **138** | Config Preset Name Collision → Two Merged Into One | **LOW** | Two presets named "default". Second silently overwrites first. One preset never tested. |

---

## TIER 4: RESILIENCE, EDGE CASES, TECHNICAL DEBT (51-270 remaining prioritized)

| # | Title | Severity |
|---|---|---|
| **139** | Backtest Loop Not Skipping Date-Holes → IndexError | MEDIUM |
| **140** | Performance Metrics On Full Backtest Including Warm-Up | MEDIUM |
| **141** | Trailing Stop Distance Unscaled to Timeframe | MEDIUM |
| **142** | Optimization Results Non-Reproducible — Config Hash Changes | MEDIUM |
| **143** | Pandas `.apply()` Returning Series Instead of Scalar | MEDIUM |
| **144** | Dhan API Pagination — Only First Page Returned | HIGH |
| **145** | Worker Thread Exception Traceback Lost | MEDIUM |
| **146** | Trade Count / Row Index Integer Overflow | LOW |
| **147** | Equity Curve Starting From Zero Instead of Initial Capital | MEDIUM |
| **148** | Optimization Result Queue Fills → Deadlock | MEDIUM |
| **149** | Bar Index Reset After `dropna()` Not Using `drop=True` | MEDIUM |
| **150** | NIFTY Weekly Expiry Thursday — Special Behavior Ignored | MEDIUM |
| **151** | Dhan API HTTP Connection Pool Exhaustion | MEDIUM |
| **152** | Backtest Loop Modifying DataFrame While Iterating | HIGH |
| **153** | Market Data Timestamp Truncation — Seconds Lost | MEDIUM |
| **154** | Config SL > TP → Strategy Mathematically Cannot Win | HIGH |
| **155** | Multi-Preset Comparison Averaging Unequal Sample Sizes | MEDIUM |
| **156** | Signal Extinction — All Filters Stack → 100% Signals Blocked | HIGH |
| **157** | DataFrame Boolean Mask Inversion on NaN → True (Wrong) | MEDIUM |
| **158** | Backtest Date Range Crossing Year Boundary — Ambiguous Format | LOW |
| **159** | Cross-Index Correlation Against Self — 1.0 Spurious | MEDIUM |
| **160** | Exit Order Type Mismatch — Market vs Limit Model | MEDIUM |
| **161** | `groupby()` Re-sorts Without `sort=False` | MEDIUM |
| **162** | Position Size Rounded to Zero Lots — Trade Dropped | HIGH |
| **163** | Signal Cooldown Applied Across Different Symbols | MEDIUM |
| **164** | `.ffill()`/`.bfill()` Crossing Session Boundaries | MEDIUM |
| **165** | Config Grid Range Produces Duplicate/Missing Boundary Values | MEDIUM |
| **166** | `.loc[]` vs `.iloc[]` Confusion After Reset — Wrong Row | HIGH |
| **168** | Optimization CSV Write Slower Than Backtest — I/O Bottleneck | MEDIUM |
| **169** | Bar OHLC Order Not Simulated — Intra-Bar Exit Paths Wrong | MEDIUM |
| **170** | Trade State Persisted Between Chunks Not Restored Correctly | MEDIUM |
| **171** | Rolling Window `window=1` Produces Raw Values | LOW |
| **172** | Dhan API Returns HTML Error Page (Cloudflare Block) | MEDIUM |
| **173** | Config Toggle Enables Feature Without Dependencies | MEDIUM |
| **174** | DataFrame Timestamp Not Set as Index — Duplicate Bars | MEDIUM |
| **175** | Indicator Circular Dependency — ATR Needs Close | MEDIUM |
| **176** | Chunk Boundary — Last Bar of Chunk N Processed Twice | MEDIUM |
| **177** | Preset Stability Score Corrupted by Partial Write on Restart | MEDIUM |
| **178** | Pandas `.shift()` Leaving NaN in First Row | HIGH |
| **179** | Live Scanner Order Placement When Market Closed | MEDIUM |
| **180** | Exit Slippage Missing When Both SL+TP in Same Bar | MEDIUM |
| **182** | EMA Initial Seed NaN → Slope Never Recovers | HIGH |
| **183** | Multi-Worker Shared Random Seed → Correlated Results | MEDIUM |
| **184** | Categorical Column Expanding During GroupBy/Merge | LOW |
| **185** | Trailing Target and Trailing Stop Conflict → Crossing | HIGH |
| **186** | Scanner Memory Bloat — Accumulated Days of Bars | MEDIUM |
| **187** | Output Directory Re-Used → Files from Prior Run Mixed In | MEDIUM |
| **188** | Entry Count > Signal Count — More Entries Than Signals | HIGH |
| **189** | Bar Index int32 Overflow on Large Resampled DataFrames | LOW |
| **190** | Scanner Order Modification (SL/TP Update) Race | MEDIUM |
| **191** | NIFTY Tick Size (0.05) Not Enforced — Price Drift | MEDIUM |
| **192** | Performance Analyzer Double-Counting Trades | HIGH |
| **193** | Config SL Multiplier Used as TP Multiplier (Swapped) | HIGH |
| **194** | Post-Filter Chain → Empty DataFrame Without Warning | MEDIUM |
| **195** | Signal Generation on Non-Trading Hours Data | MEDIUM |
| **196** | importlib/module Cache Contamination Between Workers | MEDIUM |
| **197** | Trade P&L Display — Points vs Rupees vs Pct Inconsistency | LOW |
| **198** | API Response Caching Collision — Same Key, Different Params | MEDIUM |
| **200** | All Components Must Survive Empty/Edge-Case Inputs | MEDIUM |
| **201** | Dhan API Latency Spike at Open — First 30 Min Timeout | HIGH |
| **202** | Pandas `.pct_change()` ÷ Zero → Inf Propagation | MEDIUM |
| **203** | Trade Exits on Wrong Date (UTC vs IST Date Boundary) | HIGH |
| **204** | Dhan API Partial Data Without Warning Mid-Session | MEDIUM |
| **205** | Multi-Symbol NIFTY+BANKNIFTY Correlation Doubling Risk | MEDIUM |
| **206** | Scanner Poll Interval Drift — Clock Skew Over Hours | MEDIUM |
| **207** | Optimization Result Duplication Across TFs | MEDIUM |
| **208** | Strategy Signal Quality Degrading Over Live Poll Cycles | MEDIUM |
| **209** | Config Defaults Differ Paper vs Live — Testing Invalid | HIGH |
| **210** | Strategy Caching Warmed-Up Data With Wrong Cache Key | MEDIUM |
| **212** | Optimization Worker Load Imbalance — Fast vs Slow | MEDIUM |
| **213** | Column Access by Position `iloc[:,3]` Instead of Name | HIGH |
| **214** | Scanner Blocks on Sync Order Placement — Misses Poll | MEDIUM |
| **215** | Config Grid Step Too Small — 80% Redundant Combos | LOW |
| **216** | EOD Exit at 15:20 Misses Last 10 Minutes | HIGH |
| **217** | Signal Gen Crashes on Single-Row DataFrame | MEDIUM |
| **218** | Trailing Stop Uses `close` Instead of `high` — 5-15 Pt Lag | HIGH |
| **219** | Overnight Funding Cost Not Deducted for Futures | MEDIUM |
| **220** | Dhan Stale Volume — Yesterday's Total for Today | MEDIUM |
| **221** | Trade Costs Missing STT, Brokerage, Exchange Fees | HIGH |
| **222** | `.drop()` Without `axis=` Drops Index Labels Not Columns | MEDIUM |
| **223** | HTF Bar Offset Wrong After Resample `label='left'` | MEDIUM |
| **224** | Scanner Mid-Day Restart — Position Reconstructed Incomplete | MEDIUM |
| **225** | Numeric Column → Object dtype After String Insertion | MEDIUM |
| **226** | Signal Gen Performance Regression From Cumulative Filters | MEDIUM |
| **227** | Dhan Intraday vs Historical Endpoint Different Schemas | MEDIUM |
| **228** | Optimization No Checkpoint — Power Loss = All Lost | HIGH |
| **229** | `df.append()` in Loop — O(n²) Memory | MEDIUM |
| **230** | NIFTY Lot Size Hardcoded 50 — Wrong Pre-2021 | MEDIUM |
| **231** | Entry Price Rounded to Tick But SL/TP Not | MEDIUM |
| **232** | Bar Index Drift After `dropna()` | MEDIUM |
| **233** | Scanner Poll Returns Duplicate Last Bar | MEDIUM |
| **234** | Config Not Validated Against Instrument | MEDIUM |
| **235** | P&L Uses Wrong Lot Multiplier After Instrument Switch | HIGH |
| **236** | Data Fetch Timeout on Weekend — 6 Retries × 60s | MEDIUM |
| **237** | Optimization Grid Contains Impossible Combos | MEDIUM |
| **238** | Scanner Memory Leak — Signal Audit Trail Forever | MEDIUM |
| **239** | Order Modification on Already-Closed Position | MEDIUM |
| **240** | `pd.merge()` Cartesian Explosion on Dup Keys | MEDIUM |
| **241** | Max Drawdown Uses Wrong Base — Equity Peak Not Entry | MEDIUM |
| **242** | Dhan `open` Field = Previous Close Instead of Bar Open | MEDIUM |
| **243** | JSON With Comments (`//`) — Silent Parse Fail | LOW |
| **244** | Parallel Workers Corrupting Shared NumPy Random State | MEDIUM |
| **245** | Heartbeat File Locked by Windows Defender | MEDIUM |
| **246** | Signal Cooldown Shared Across Strategies | MEDIUM |
| **247** | CSV `lineterminator='\n'` on Windows → `\r\n` Anyway | LOW |
| **248** | Scanner Order Queue Backlog — Orders > Execution Rate | MEDIUM |
| **249** | `pd.to_datetime()` Wrong Format on Ambiguous Dates | MEDIUM |
| **250** | Remove All Broad `except Exception:` Clauses | HIGH |
| **251** | Trade Opens With SL=Entry When ATR=0 → Immediate Exit | HIGH |
| **252** | Pandas `.loc` Boolean Chaining Without Parentheses | MEDIUM |
| **253** | Scanner Reconnection → Stale Data Window | MEDIUM |
| **254** | Signal UUID Collision After Serialization | MEDIUM |
| **255** | Multi-Preset Output Dirs Overwritten — Results Lost | MEDIUM |
| **256** | `avg_bars_held` ÷ 0 After 0 Completed Trades | MEDIUM |
| **257** | Chunk Warm-Up Recalculated With Wrong Config | MEDIUM |
| **258** | Dhan API OHLC Order Wrong (low > high) | MEDIUM |
| **259** | Scanner Executes Closed Trade's Pending Orders | MEDIUM |
| **260** | Audit: Every Function Must Return Consistent Type | MEDIUM |
| **261** | Dhan Rate Limit Headers Ignored — No Self-Throttling | MEDIUM |
| **262** | Scanner Startup With Empty History → Stability NaN | MEDIUM |
| **263** | EOD Exit Not Deducting Exit Slippage | HIGH |
| **264** | Result CSV Sorted by P&L Not Composite Score | LOW |
| **265** | `.at[]` vs `.loc[]` — 10x Slower Wrong Method | LOW |
| **266** | Boolean Column Cast to int in Arithmetic | MEDIUM |
| **267** | Order Modification Latency > Bar Duration | MEDIUM |
| **268** | Equity Curve Spike From Outlier Hides Performance | MEDIUM |
| **269** | Grid Step Float Imprecision at Boundary | LOW |
| **270** | Cross-Dependency Conflicts Audit (All 530 Items) | MEDIUM |

---

## TIER 5: TECHNICAL DEBT, EDGE CASES, CODE QUALITY (271-530)

| # | Title | Severity |
|---|---|---|
| **271** | Closed Trade CSV Not Flushed Before Read | MEDIUM |
| **272** | `atexit` Handler Skipped on `os._exit()` | MEDIUM |
| **273** | Pandas `Timedelta` Overflow on Multi-Year | LOW |
| **274** | Cooldown Counter int32 Wrapping to Negative | LOW |
| **275** | Windows Path Length > 260 Chars → FileNotFoundError | MEDIUM |
| **276** | Multi-TF Realignment Micro-Timestamp Skew | MEDIUM |
| **277** | EMAs During Data Gap → Artifact Slope Spikes | MEDIUM |
| **278** | No Scaling-Into-Position Support | LOW |
| **279** | Rolling Out-of-Bounds Window on Small DFs | MEDIUM |
| **280** | Strategy Complexity — 280+ Configs × 270 Improvements = 75,600 Interactions | MEDIUM |
| **281** | HTTP 200 With Error JSON → Treated as Success | HIGH |
| **282** | `pd.cut()` Bin Edge Precision Wrong Labels | LOW |
| **283** | Trade Object Reference Shared Loop↔Analyzer | MEDIUM |
| **284** | Recursion Limit Too Low for Indicator Dep Chains | LOW |
| **285** | `pd.merge()` Inner Join Drops Rows Missing HTF | MEDIUM |
| **287** | `trade.exit_reason` String `is` vs `==` | MEDIUM |
| **288** | Order Webhook Not Configured → Poll Misses Fills | MEDIUM |
| **289** | `enumerate()` on Filtered DF → Index Mismatch | MEDIUM |
| **290** | NSE Holiday CSV Outdated → Trades on Holiday | HIGH |
| **291** | Logging `extra` Unpicklable → Queue Breaks | MEDIUM |
| **292** | `pd.to_datetime()` Day/Month Swap Ambiguous | MEDIUM |
| **293** | Metrics Dict NaN → JSON Serialization Crash | MEDIUM |
| **294** | Trade ID Counter Reset on Restart → ID Collision | MEDIUM |
| **295** | `groupby().apply()` Wrong Shape → Row Explosion | MEDIUM |
| **296** | Scanner Clock Drift — 5+ Sec Off NSE Time | MEDIUM |
| **297** | Trade P&L as `float32` → Loses Paisa Precision | MEDIUM |
| **298** | Backtest Loop Off-by-One — Skips Last Bar | HIGH |
| **299** | Preset CSV Contains ANSI Escape Codes → Corrupt | MEDIUM |
| **300** | `.shift()` Wrong Alignment After Filter/Sort | MEDIUM |
| **301** | Rolling Window Shrinks After Each Restart | MEDIUM |
| **302** | `json.dumps()` Without `default=str` → Crash | MEDIUM |
| **303** | `.resample().agg()` Loses Columns on Dict Miss | MEDIUM |
| **304** | Calendar Day vs Trading Day in Annualized Metrics | MEDIUM |
| **305** | `select_dtypes()` Misses Some Numeric Types | MEDIUM |
| **306** | `re.sub()` Catastrophic Backtracking on Big CSV | LOW |
| **307** | Config Dump to JSON Contains Secrets in Logs | HIGH |
| **308** | Partial Fill on Entry — Backtest=Full, Live=60% | HIGH |
| **309** | `while True` No `sleep(0)` → 100% CPU Burn | MEDIUM |
| **310** | Trade CSV Concat Corrupting Header Rows | MEDIUM |
| **311** | `datetime.time` Across Midnight — Extended Hours | MEDIUM |
| **312** | `tqdm` Progress Bar Garbled on Windows CMD | LOW |
| **313** | `np.isclose()` rtol=1e-5 Too Tight for NIFTY | HIGH |
| **314** | Preset Results Dict Keyed by Name → Overwrites | MEDIUM |
| **315** | ORB Computed from Pre-Open Not Opening Bars | MEDIUM |
| **316** | Backtest Loop O(N²) from `.loc[]` Inside Loop | MEDIUM |
| **317** | Dhan `Retry-After` Header Ignored → Ban | MEDIUM |
| **318** | Simulated Fill Using `bar.mid` Not Open/Close | MEDIUM |
| **319** | Static ATR(14) Meaningless Across TF Resamples | HIGH |
| **320** | Future `start_date` → Tries to Fetch Future Data | MEDIUM |
| **322** | Thread-Safety of `pd.DataFrame` Ops Across Workers | MEDIUM |
| **323** | Signal Reversal After Entry — SL + Opposite Entry | MEDIUM |
| **324** | Backtest Crash Mid-Iteration — State Lost | MEDIUM |
| **325** | `tz_convert()` Duplicate Rows on DST Transition | MEDIUM |
| **326** | Stale Data During NSE Price Freeze Period | MEDIUM |
| **327** | Multiple Scanners Same Instrument → Cross-Fire Orders | MEDIUM |
| **328** | Metrics CSV With Wrong Locale — Decimal `,` vs `.` | LOW |
| **329** | `itertools.product()` 0 Combos on Empty List | MEDIUM |
| **330** | Futures Not Cancelled on Main Exception → Leak | MEDIUM |
| **331** | `pd.eval()` With Untrusted Input — Code Injection | HIGH |
| **332** | `.ewm(alpha=...)` vs `.ewm(span=...)` — Different EMA | HIGH |
| **333** | Position Sizing ÷ 0 When ATR = 0 | HIGH |
| **334** | `DateOffset(freq='B')` Misses Indian Holidays | MEDIUM |
| **335** | `.resample('W')` Sunday Start — NSE Uses Monday | MEDIUM |
| **336** | `np.nan` vs `None` vs `pd.NA` — Three "Missing" Types | MEDIUM |
| **337** | Analyzer Output Order Varies by Hash Seed | MEDIUM |
| **338** | Pickle Version Mismatch — 3.9→3.11 Unreadable | MEDIUM |
| **339** | `sys.path` Manipulation Shadowing Std Lib | LOW |
| **340** | Config Key Typo → New Parameter, Silently Ignored | MEDIUM |
| **341** | Trade Book Append vs Overwrite → State Lost | MEDIUM |
| **342** | Future `.result()` No Timeout → Hang Forever | MEDIUM |
| **343** | `.astype('category')` Memory Bloat High Cardinality | LOW |
| **344** | `.assign()` Overwrites Existing Column — No Warning | MEDIUM |
| **345** | `round()` Banker's Rounding vs Trade P&L | MEDIUM |
| **346** | Mutable Default Args — Shared List/Dict | MEDIUM |
| **347** | Backtest Start on Weekend → 0 Trades, No Warning | MEDIUM |
| **348** | `ExcelWriter` Mode 'a' Not Supported — Overwrite | LOW |
| **349** | `time.sleep()` Windows Granularity 15.6ms | LOW |
| **350** | Worker Logs Interleaved — Can't Trace Errors | MEDIUM |
| **351** | Recursion in JSONEncoder → Stack Overflow | MEDIUM |
| **352** | `Timestamp.now()` vs `datetime.now()` — TZ Mixing | MEDIUM |
| **353** | Webhook Server Blocks Main Thread | MEDIUM |
| **354** | OHLCV Column Renamed by API — Old Name Mismatch | MEDIUM |
| **355** | Random Seed Not Set → Workers Same "Random" Values | MEDIUM |
| **356** | `df.iloc[-1]` on Empty DF → IndexError | MEDIUM |
| **357** | API Rate Limit Per Account — Shared Across Instances | MEDIUM |
| **358** | `Index.get_loc()` Returns Slice for Non-Unique | MEDIUM |
| **359** | `np.isnan()` on Non-Numeric Column → TypeError | MEDIUM |
| **360** | ThreadLocal Not Cleaned After ThreadPool Reuse | MEDIUM |
| **361** | `.resample().agg()` Multi-Index Duplication | MEDIUM |
| **362** | Backtest `bar.close` ≠ Live Fill | HIGH |
| **363** | float→int Typecast Loses Fractional Lots | MEDIUM |
| **364** | Tick Size 0.05 Ignored — P&L in 0.01 Increments | MEDIUM |
| **365** | `copy(deep=True)` Memory Doubling in Optimization | MEDIUM |
| **366** | `pd.to_numeric(errors='coerce')` → Corrupts | MEDIUM |
| **367** | Next Bar Open — But Next Bar Never Exists at EOD | HIGH |
| **368** | `json.loads()` Without UTF-8 BOM Handling | LOW |
| **369** | `.replace(inplace=True)` Returns None → Chain Fails | MEDIUM |
| **370** | Order Modification Arrives After Fill → State Confused | MEDIUM |
| **371** | NIFTY Scanner Fails When Bank Nifty Fetch Fails | MEDIUM |
| **372** | `stop_loss` Modified After Partial Exit — Wrong Qty | HIGH |
| **373** | `np.random.seed()` Global Affects Unrelated Workers | MEDIUM |
| **374** | KeyError When Column Dropped by Optimizer | MEDIUM |
| **375** | `open()` Without Encoding → Locale Default on Win | MEDIUM |
| **376** | `.env` Parsed With Quotes Not Stripped | LOW |
| **377** | Exit at 15:29:55 — But 15:29 Bar Not Closed | HIGH |
| **378** | NumPy Slice View vs Copy → Corrupts Original | MEDIUM |
| **379** | Optimization Time Estimate From Single Run (Atypical) | LOW |
| **380** | No Model Drift Detection → Strategy Degrades Silently | MEDIUM |
| **381** | Chunked Merge Wrong Timestamp Order After Parallel | MEDIUM |
| **382** | `np.histogram` All Data in One Bin | LOW |
| **383** | `except Exception: pass` Skipping Critical Errors | HIGH |
| **384** | Scanner Cancels Orders on Shutdown — No Confirm | MEDIUM |
| **385** | `pd.eval()` Column Name With Space → SyntaxError | MEDIUM |
| **386** | DataFrame Memory Doubles During copy+drop | MEDIUM |
| **387** | `sys.exit(1)` Inside Thread — Only Kills Thread | MEDIUM |
| **388** | `Timedelta` Total Seconds Overflow | LOW |
| **389** | `pd.read_csv(dtype=spec)` Wrong dtype → Converts | MEDIUM |
| **390** | Webhook Empty POST → Order Missed | MEDIUM |
| **391** | `pd.merge()` Duplicate Keys → Cartesian Explosion | MEDIUM |
| **392** | `.diff()` Positive/Negative Zero → Wrong Sign | MEDIUM |
| **393** | Config Hot-Reload Mid-Scan → Changes Active Strategy | MEDIUM |
| **394** | Signal Dedup Priority Inversion → Weaker Overrides | MEDIUM |
| **395** | Row Count > int32 Max for Long Backtests | LOW |
| **396** | `RotatingFileHandler.doRollover()` PermissionError Win | MEDIUM |
| **397** | `ema_fast > ema_slow` Tolerance Varies Per Bar | MEDIUM |
| **398** | `pd.cut(include_lowest=True)` Edge Ambiguity | LOW |
| **399** | `df.append()` Deprecated → Empty Row | LOW |
| **400** | Historical vs Intraday API Endpoint — Wrong Called | MEDIUM |
| **401** | Stale `__pycache__` `.pyc` — Import Deleted Code | MEDIUM |
| **402** | CPU Affinity — Workers Pinned to Same Core | LOW |
| **403** | `np.dot` Dimension Mismatch → Silent Broadcast | MEDIUM |
| **404** | Config Bool From `.env` — `'false'` = True | HIGH |
| **405** | Dhan SDK Upgrade Changes Method Signature | MEDIUM |
| **406** | Scanner Polls Before Bar Close → Always Partial Bar | HIGH |
| **407** | `pd.read_csv()` Auto-Date Detection Gets IST Wrong | MEDIUM |
| **408** | `Decimal` Arithmetic Mixed Precisions → Inconsistent | MEDIUM |
| **409** | `pivot_table()` aggfunc Default `mean` → Wrong | MEDIUM |
| **410** | `np.unique()` Memory 3x Array Size on Large Data | LOW |
| **411** | `open_positions` Dict Mutated During Iteration → Error | MEDIUM |
| **412** | Socket Broken → Scanner Uses Last Known Price | MEDIUM |
| **413** | `.fillna(ffill)` Across Session Boundaries | MEDIUM |
| **414** | `drop_duplicates()` No Subset → Wrong Rows Dropped | MEDIUM |
| **415** | `if var:` on NumPy Array → Ambiguous Error | MEDIUM |
| **416** | Disk Full → CSV Append Silent Fail, Trade Lost | MEDIUM |
| **417** | `argparse store_true` With Default False → Confusion | LOW |
| **418** | `np.nanpercentile()` Interpolation Returns Non-Data Values | LOW |
| **419** | `RLock` Across `os.fork()` → Deadlock on Unix | MEDIUM |
| **420** | `scipy.stats` Returns NaN → Propagates Metrics | MEDIUM |
| **421** | `to_sql()` Without `if_exists` → Unintended on Re-run | MEDIUM |
| **422** | Date Range End Before Start → Negative Bar Count | MEDIUM |
| **423** | `np.histogram` Edges 1 More Than Bins | LOW |
| **424** | `BusinessDay` Not Configurable — Assumes US Holidays | MEDIUM |
| **425** | `describe()` Includes NaN in Summary Stats | LOW |
| **426** | `time.sleep()` Rate Limiting Inaccurate Under Load | LOW |
| **427** | `concat(ignore_index=True)` Loses Original Index | LOW |
| **428** | `Queue.put()` Blocks Forever → Workers Stall | MEDIUM |
| **429** | `pd.eval('close > open')` Without `@` → Ambiguous | MEDIUM |
| **430** | Double `KeyboardInterrupt` During `finally` → State Lost | MEDIUM |
| **431** | Memory Fragmentation From Many Small DF Allocs | MEDIUM |
| **432** | `StringDtype` Conversion Doubles Memory | LOW |
| **433** | Log Handler Accumulates GBs Unflushed Buffer | MEDIUM |
| **434** | ThreadPool GIL Contention → Pandas Serializes | MEDIUM |
| **435** | GC Not Triggered Between Optimization Runs | MEDIUM |
| **436** | SQLite WAL File Grows Unbounded | MEDIUM |
| **437** | Pickle Cache Files Never Cleaned — Disk Bloat | LOW |
| **438** | Temp Files From Atomic Write Not Cleaned on Crash | MEDIUM |
| **439** | File Handle Orphan After Crash | MEDIUM |
| **440** | Daemon Thread Killed During Write → Corrupt File | MEDIUM |
| **441** | `Condition.wait()` No Timeout → Hung Forever | MEDIUM |
| **442** | Semaphore Not Released on Exception → Resource Leak | MEDIUM |
| **443** | `Event.set()` Before `wait()` Starts → Signal Lost | MEDIUM |
| **444** | Shared Dict Modified Without Lock | MEDIUM |
| **445** | `Barrier.wait()` No Timeout → All Threads Hang | MEDIUM |
| **446** | `queue.get()` From Multiple Threads → Wrong Consumer | MEDIUM |
| **447** | Thread Priority Not Set → Low-Priority Starved | LOW |
| **448** | `pd.crosstab()` Normalizing Against Wrong Axis | MEDIUM |
| **449** | `df.explode()` on Non-List → Silent No-Op | MEDIUM |
| **450** | `pd.get_dummies()` Columns > Memory Budget | MEDIUM |
| **451** | `memory_usage(deep=True)` Not Used → Wrong Estimate | MEDIUM |
| **452** | `pd.merge(validate='one_to_one')` Raising on Expected Dups | MEDIUM |
| **453** | `df.rename()` Missing Column → Silent No-Op | MEDIUM |
| **454** | `Timestamp.floor()` vs `round()` vs `ceil()` → Wrong Align | MEDIUM |
| **455** | `date_range()` Ambiguous DST Transition | LOW |
| **456** | `pd.to_timedelta()` Unit Inference Wrong | MEDIUM |
| **457** | `Timestamp.replace()` Losing Timezone | MEDIUM |
| **458** | `timedelta.normalize()` Months→Days Overflow | LOW |
| **459** | NSE Market Timing Changed by SEBI — Hardcoded 09:15 | MEDIUM |
| **460** | Leap Second in Timestamp Arithmetic | LOW |
| **461** | Year 2038 Problem on 32-bit | LOW |
| **462** | Python 3.8 EOL — Framework Running on Unsupported | LOW |
| **463** | DNS Resolution Fails → Can't Reach Dhan API | MEDIUM |
| **464** | Signals Processed Before Position Reconciliation → Double | MEDIUM |
| **465** | `interpolate()` Linear Fills That Make No Financial Sense | MEDIUM |
| **466** | Performance Metrics on Synthetic/Interpolated Bars | MEDIUM |
| **467** | `itertuples()` Accessing Columns by Position | MEDIUM |
| **468** | `rss` vs `vms` — Wrong Memory Metric | LOW |
| **469** | `getLogger(__name__)` Returns Root When `__main__` | LOW |
| **470** | Exact Float Equality in Tests → Flaky CI | MEDIUM |
| **471** | Test Depends on File System Order → Non-Deterministic | MEDIUM |
| **472** | Test Uses Live API → Fails When Dhan Down | MEDIUM |
| **473** | Test Timeout Too Short for Large Fetch | LOW |
| **474** | Test Monkeypatch Leaks to Other Tests | LOW |
| **475** | `log(0)` or `log(negative)` in Sharpe | MEDIUM |
| **476** | `sqrt(negative)` From Variance Float Error | MEDIUM |
| **477** | Division by `std=0` in Sharpe/Sortino/Z-Score | MEDIUM |
| **478** | `np.corrcoef()` Constant Column → NaN | MEDIUM |
| **479** | Weighted Avg With Zero Total Weight → ÷0 | MEDIUM |
| **480** | `strptime()` Wrong Format → Wrong Date Parsed | MEDIUM |
| **481** | gzip Response Not Decompressed → Binary Garbage | MEDIUM |
| **482** | Session Cookie Expired → 401 Mid-Backtest | MEDIUM |
| **483** | Proxy Env Vars Not Picked Up by Requests | LOW |
| **484** | API URL Trailing Slash → Double Slash | LOW |
| **485** | Text Mode Read on Binary → UnicodeDecodeError | MEDIUM |
| **486** | `~` Home Path Not Expanded on Windows | LOW |
| **487** | File Deleted Externally → Stale Handle Error | MEDIUM |
| **488** | `sort_values()` Default `na_position='last'` | MEDIUM |
| **489** | `pd.qcut(duplicates='raise')` → Crashes on Dup Edges | MEDIUM |
| **490** | `groupby().ngroup(sort=True)` Default Sorts | LOW |
| **491** | `pd.cut(retbins=True)` Edges 1 Longer Than Labels | LOW |
| **492** | `DataFrame.align()` NaN Where Values Should Match | MEDIUM |
| **493** | `is_datetime64_any_dtype()` False for tz-aware | MEDIUM |
| **494** | ThreadPool Worker Dies Silently → Future Unresolved | MEDIUM |
| **495** | `np.quantile()` Method Changed in NumPy 1.22+ | MEDIUM |
| **496** | `psutil` Not Installed → Monitoring Silent Fail | LOW |
| **497** | `itertools.product()` Memory Explosion for Large Grids | MEDIUM |
| **498** | Module-Level `re.compile()` Thread Safety | LOW |
| **499** | `locale.setlocale()` Affects `pd.to_datetime()` | LOW |
| **500** | `json.dumps()` Without `ensure_ascii=False` | LOW |
| **501** | `lru_cache` Memory Leak on Large Args | MEDIUM |
| **502** | `deque(maxlen)` — `pop()` vs `popleft()` Confusion | LOW |
| **503** | `Path.mkdir(exist_ok=True)` Masks Permission Errors | MEDIUM |
| **504** | `os.environ` Modified at Runtime — Not Thread-Safe | MEDIUM |
| **505** | Results Non-Deterministic From `set` Iteration | HIGH |
| **506** | `np.bincount()` Negative Values → Crash | MEDIUM |
| **508** | `logging.info(f"{expensive_fn()}")` Computed Always | LOW |
| **509** | `pickle.dumps()` Large Object → Blocks Main Thread | MEDIUM |
| **510** | `.env` Value With Whitespace → Includes Spaces | LOW |
| **511** | Backtest on Partially-Filled Days → Skewed | MEDIUM |
| **512** | `where()` vs `mask()` → Inverted Condition | MEDIUM |
| **513** | `get_dummies(drop_first=True)` Breaks Inference | MEDIUM |
| **514** | `os.path.join()` Absolute 2nd Arg → 1st Ignored | MEDIUM |
| **515** | `resample(closed='left')` on 09:15 → First Bar Missing | MEDIUM |
| **516** | `isna().sum()` Without `axis` → Counts All Columns | LOW |
| **517** | `is_numeric_dtype()` True for `bool` → Unexpected | MEDIUM |
| **518** | `sys.getsizeof()` Underestimates | LOW |
| **519** | `DataFrame.pipe()` Chain Broken by Returning None | MEDIUM |
| **520** | `np.argmax()` All-Equal → Returns First (Undefined) | MEDIUM |
| **521** | `Timestamp.utcoffset()` Changes With DST | LOW |
| **522** | `datetime.now()` Without `tz=` → Naive Used as UTC | MEDIUM |
| **523** | `pd.to_datetime(unit='s')` vs `'ms'` → 1000× Off | MEDIUM |
| **524** | `dict.get(key, expensive_default)` → Always Computed | LOW |
| **525** | `try: import; except: module=None` → Silently Degraded | MEDIUM |
| **526** | No HTML Escape → XSS in Dashboard | MEDIUM |
| **527** | Random Seed Not Set at Entry → Non-Reproducible | MEDIUM |
| **528** | `.dt` Accessor on Non-Datetime → AttributeError | MEDIUM |
| **529** | `functools.partial()` Mutable Default → Shared | MEDIUM |
| **530** | `os._exit(0)` in Subprocess → Parent Unnotified, Zombie | MEDIUM |

---

## SUMMARY

**Total code fixes documented:** 480 (items #51–#530)

**By tier:**
| Tier | Range | Count | Description |
|---|---|---|---|
| 1 | CRITICAL | 6 | Fundamentally invalidates backtest results |
| 2 | HIGH-CRITICAL | ~60 | Silently produces wrong results |
| 3 | HIGH-MEDIUM | ~70 | Causes crashes, data loss, degradation |
| 4 | MEDIUM | ~140 | Resilience, edge cases, technical debt |
| 5 | MEDIUM-LOW | ~204 | Code quality, minor bugs, tech debt |

**Strategy improvements (#1–#50) are excluded** — this list only covers defensive code fixes.
