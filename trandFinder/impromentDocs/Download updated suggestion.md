# trandFinder: Signal Discovery, Candidate Arbitration and Safe Execution

**Implementation proposal | 29 December 2026**  
**Primary scenario:** At 09:42, preset 32 (Trend Ignition) is the ranked winner on 3min, but its 3min `signal=0`. Other presets detect a 1min Bullish Engulfing BUY, which the winner-only bridge ignores. Two same-direction positions are already open.  
**Evidence basis:** User-provided diagnosis and prior replay/error-log reviews. Exact source behavior, flags and numerical examples must be checked against the repository and historical OHLCV before production use.

## 1. Executive recommendation

**Do not replace the winner-only bridge with an execute-every-signal bridge.** Instead separate four independent responsibilities:

1. **Discovery:** Scan enabled presets/timeframes and record *all* candidates, including those from non-winning presets.
2. **Qualification:** Evaluate strategy/regime compatibility, data sufficiency, signal freshness, hard gates and soft confirmations.
3. **Arbitration:** Deduplicate correlated signals, choose the best eligible candidate and apply switching/hysteresis policy.
4. **Authorization:** Apply portfolio exposure, daily loss, position limits, margin, spread, order safety and broker reconciliation. Only this stage may authorize a new entry.

Preserve the ranked winner for analytics and the current bridge as a feature-flagged fallback. Position management and exits must never depend on whether new-entry authorization is enabled.

## 2. Observed behavior and required correction

| Observation | Why it matters | Required change |
|---|---|---|
| Winner 32 / best TF 3min; last signal at 09:39, 09:42 row `signal=0` | The bridge has no executable winner signal | Read candidate feeds from multiple eligible preset/TF combinations, not just the winner CSV |
| ORB high 25468.4 crossed at 09:39 | ORB ignition is a one-shot event | Keep one-shot semantics; add a *separate* continuation setup |
| VWAP 25439.6 already below price | No fresh VWAP cross | Do not turn `price > VWAP` into a repeated crossover entry |
| Fast/slow regime EMAs around 25433/25343; price 25476.2 | No pullback to EMAs | Add consolidation-break continuation as an alternative, with extension checks |
| Bullish Engulfing on 1min at 09:42, suppressed for preset 32 by `regime_scalp_only_in_range=True` | Candidate exists but strategy-regime policy vetoes it | Keep policy explicit; let *other eligible presets* contribute, or add a separately validated trend-compatible pattern profile |
| Two existing long positions | New BUY could overconcentrate risk | Portfolio-level aggregate exposure and pyramiding gates, across presets and timeframes |
| `decision_gate_v2=False` | Proposed gate is not active in this run | Implement and shadow-test gate; do not enable candidate routing before entry safety is verified |
| Zero-history ranking scores tie at 0 | Winner flips without meaningful evidence | Separate research rank from eligibility; deterministic tie handling, minimum sample, hysteresis and challenger evaluation |

**Important:** The described 09:42 engulfing is a candidate, not automatically a profitable or authorized trade. A higher entry count is not itself an improvement.

## 3. Target architecture and data flow

```text
Closed OHLCV candles (1m, 2m, 3m, 5m...) + last CLOSED HTF context
           |
           v
Data integrity / session / timestamp / warmup preflight
           |
           v
Shared indicators: EMA9, EMA15, ATR, ADX, VWAP, ORB, regime
           |
           v
+----------------------- Candidate discovery -----------------------+
| Preset 32 / 3min: ORB, VWAP cross, pullback, resumption           |
| Preset 1 / 1min: bullish engulfing                                |
| Preset 4 / 1min: bullish engulfing                                |
| Preset 8 / 1min: bullish engulfing                                |
| Trend continuation / 1m or 3m: new distinct setup                 |
+-------------------------------------------------------------------+
           |
           v
Normalize candidate -> dedupe -> hard gates -> soft score
           |
           v
Preset performance eligibility + stability state + regime compatibility
           |
           v
Arbitration: choose 0 or 1 actionable candidate per correlated move
           |
           v
Independent risk gate (portfolio, positions, kill switch, freshness)
           |
        ALLOW / WAIT / BLOCK + reason codes
           |
           v
Paper/live order adapter -> immutable event ledger -> reconciliation
           |
           v
Exit management (always active) + analytics + replay feedback
```

### Required separation of concepts

- `ranked_winner`: best research candidate, even if no current signal.
- `selected_preset`: incumbent used for monitoring/cheap sweeps.
- `candidate_preset`: origin of a newly detected signal.
- `qualified_candidate`: passes data, strategy and performance eligibility.
- `authorized_candidate`: passes all independent portfolio and order gates.
- `position_owner_preset`: immutable original preset for an open trade.

Never use a ranked winner's `best_tf` as a universal filter for other presets' candidate timeframes.

## 4. Candidate data contract

Create `trading_engine/engine/signal_candidates.py` (proposed location; adapt to repository layout).

```python
from dataclasses import dataclass, field
from typing import Literal

@dataclass(frozen=True)
class SignalCandidate:
    signal_id: str
    run_id: str
    symbol: str
    preset_id: int
    timeframe: str
    candle_close_ts: str
    side: Literal['BUY', 'SELL']
    setup_type: str            # ORB_BREAK, VWAP_CROSS, ENGULFING, TREND_CONTINUATION
    stage: Literal['DETECTED', 'SETUP', 'CONFIRMED']
    regime: str
    entry_reference: float
    stop_reference: float | None
    source_bar_id: str
    context_version: str
    hard_gate_results: dict[str, bool] = field(default_factory=dict)
    soft_score: float | None = None
```

**Signal identity:** use a stable hash of `(run_id, symbol, preset_id, timeframe, setup_type, side, source_bar_id)` for per-source idempotency. Add a separate **market-event key** for cross-preset deduplication, such as `(symbol, side, regime, move_anchor, time_bucket)`. Do not dedupe solely by price or timestamp: distinct setups can occur on the same candle.

### Source normalization

CSV signal rows should be normalized to candidates **without changing their original timestamps or meaning**. A row with `signal=0` is not a candidate. A row with `signal=1` may be historical-only, stale, duplicate, or blocked. Track those dispositions separately.

## 5. Signal state machine and bridge changes

### Stages

- `DETECTED`: crossover precursor or candle-pattern observation.
- `SETUP`: price geometry and market context plausible, awaiting confirmation.
- `CONFIRMED`: strategy-specific conditions pass on a completed candle.
- `REJECTED`: hard failure, with reason.
- `EXPIRED`: no confirmation within configured bars or the setup was invalidated.
- `PUBLISHED`: candidate emitted to arbitration, **not** an order.

### Bridge behavior

1. On each newly closed candle, collect only changed/new candidate rows from all enabled `(preset, timeframe)` feeds.
2. Use a high-water mark per feed and a persistent signal-ID set to avoid rescanning or republishing.
3. Do not require the candidate's preset to equal the ranked winner; do require explicit eligibility.
4. Ensure a 1min candidate uses the latest **closed** 3min/5min/HTF context as of its timestamp, never an unfinished higher-timeframe candle.
5. Distinguish `historical_only`, `stale_publish_window`, `candidate_rejected`, `risk_blocked`, `authorized`, `order_submitted` and `filled`.
6. Continue processing exits and existing positions even when there are no new candidates.

```python
def process_closed_bar(bar, feeds, context, policy, ledger):
    candidates = discover_new_candidates(feeds, bar.close_ts)
    qualified = []
    for candidate in candidates:
        verdict = qualify(candidate, context, policy)
        ledger.record_candidate(candidate, verdict)
        if verdict.eligible:
            qualified.append(candidate)
    for candidate in arbitrate(qualified, ledger.open_positions):
        authorization = authorize_entry(candidate, ledger, policy)
        ledger.record_authorization(candidate.signal_id, authorization)
        if authorization.allowed:
            submit_idempotent_order(candidate, authorization)
    manage_existing_positions(ledger, bar)  # never gated by entry selection
```

This is **architecture pseudocode**, not drop-in code; `discover_new_candidates`, `qualify`, `arbitrate`, `authorize_entry` and `submit_idempotent_order` require implementations and integration tests.

## 6. Preserve one-shot event semantics

**Do not modify ORB/VWAP cross definitions to re-fire on every bar above the level.** Maintain a state machine per `(symbol, session, setup_type, direction)`:

```text
NOT_TRIGGERED -> TRIGGERED -> CONSUMED
                       |         |
                       +-> INVALIDATED / EXPIRED
```

- ORB breakout: first valid close through the session ORB boundary; reset only at a new session or documented re-arm event.
- VWAP cross: previous close at/below VWAP and current close above (buy), or reverse for sell. Price remaining above is **not** another cross.
- Pullback/resumption: require an actual pullback zone touch and a subsequent resumption; do not synthesize a touch from price proximity alone.
- Cooldown is independent of one-shot consumption. `cooldown_enabled=False` does not make an already-consumed event eligible again.

**Tests:** first cross, repeated bars above level, gap, session reset, VWAP moving through price, out-of-order bar, replay restart, buy/sell symmetry.

## 7. Add a distinct Trend Continuation setup

A one-direction grind may never pull back to EMA9/15 or VWAP. Introduce `TREND_CONTINUATION`, separate from `ORB_BREAK` and `ENGULFING`.

### Proposed BUY conditions (research defaults)

1. `regime == TREND_UP` using closed HTF data.
2. `EMA9 > EMA15`; both normalized slopes positive.
3. Price above EMA9, but not excessively extended: e.g. `(close - EMA9)/ATR <= 1.0` (tune 0.5–1.5 ATR).
4. A consolidation of 2–5 completed bars, with narrow total range relative to ATR; require a **fresh** close above that consolidation high.
5. Confirmation candle closes in its upper 30–40% of range, with sufficient body and no severe upper wick.
6. Optional ADX >=20 and rising, or an alternative momentum score. Avoid making all soft confirmations mandatory.
7. Minimum stop distance and risk/reward (e.g. planned net R:R >=1.5), after spread/slippage.
8. No overlapping same-direction setup already consumed; portfolio risk gate must pass.

SELL is symmetric: `TREND_DOWN`, EMA9 below EMA15, negative slopes, close below consolidation low, not overextended below EMA9.

### Worked example (illustrative, not a historical backtest)

- Current price: 25476.2; ORB high: 25468.4; VWAP: 25439.6; fast EMA: 25433.
- Existing ORB entry was consumed at 09:39. No new ORB signal at 09:42.
- Suppose completed candles from 09:40–09:42 form a consolidation high of 25480, with ATR=35 and EMA9=25455. At 09:43 price closes at 25483, with strong candle body.
- Extension `(25483-25455)/35 = 0.80 ATR`, within the proposed 1.0 ATR cap; fresh consolidation breakout exists.
- The candidate may become `CONFIRMED`, but with **two existing longs**, the risk gate can still return `BLOCK: CORRELATED_EXPOSURE` or `MAX_POSITION_RISK`.

This is a **new setup**, not a retroactive signal for the observed 09:42 bar.

### Avoid chasing

Do not open a new continuation position if the price is too extended, if the stop is unreasonably wide, or if the same move already has excessive exposure. Log `PRICE_EXTENDED`, `NO_FRESH_BREAK`, `STOP_TOO_WIDE` or `CORRELATED_EXPOSURE` instead of silently returning zero.

## 8. Regime-compatible candle patterns

`regime_scalp_only_in_range=True` is a legitimate policy for preset 32; do not globally set it to `False` to increase signals.

**Recommended design:** explicit pattern permissions per preset and regime:

```yaml
preset_32:
  TREND_UP: [ORB_BREAK, VWAP_CROSS, PULLBACK_RESUMPTION, TREND_CONTINUATION]
  TREND_DOWN: [ORB_BREAK, VWAP_CROSS, PULLBACK_RESUMPTION, TREND_CONTINUATION]
  RANGE: []
preset_1:
  TREND_UP: [BULLISH_ENGULFING]
  TREND_DOWN: [BEARISH_ENGULFING]
  RANGE: [BULLISH_ENGULFING, BEARISH_ENGULFING]
```

The YAML is illustrative. In practice, directional patterns must also match the direction of the regime and pass the appropriate quality filters. Validate these mappings against actual preset definitions before rollout.

**Important:** A Bullish Engulfing detected by presets 1, 4, 8 and 9 at the same 09:42 bar is typically **one underlying market opportunity**, not four independent orders.

## 9. Hard gates, soft confirmations and minimum filters

### Hard gates: must all pass

- Complete, finite OHLCV; sufficient indicator warmup; no future data.
- Trading session and expiry validity.
- Signal direction consistent with allowed regime/setup policy.
- Fresh completed candle, valid signal age and unique source signal ID.
- Stop reference available and valid; spread, liquidity, lot size and margin within limits.
- No active kill switch, daily-loss breach or aggregate exposure violation.

### Soft confirmations: configurable weighted score

Example weights: EMA alignment/slope 25%, candle quality 25%, HTF alignment 20%, ADX/momentum 15%, volume 15%. Initial confirmation threshold 65/100; calibrate by out-of-sample replay.

**Minimum-filter rule:** Require hard gates plus a minimum soft score; do **not** require 5 of 5 soft filters. Log every score component and distinguish `NOT_EVALUATED` from `FAILED`.

### EMA angle caution

A visual chart angle (30°, 50°, 80°) changes with screen scaling. Use ATR-normalized EMA slope for logic and optionally display `atan(normalized_slope)` as a consistent synthetic angle. Reject zero ATR and incomplete bars. Keep configurable 75%/100% candle-body-above/below-EMA checks with exact interval intersection calculations.

## 10. Candidate arbitration and deduplication

**Goal:** Choose the best qualified market opportunity, not simply the highest-scoring preset.

1. Group candidates by `(symbol, side, overlapping time window, same price impulse)`.
2. Keep source provenance for all contributing presets and timeframes.
3. Eliminate stale, invalid, regime-incompatible and statistically ineligible candidates.
4. Rank remaining candidates using a documented composite score: setup quality, HTF alignment, expected net R, historical sample confidence and cost/slippage.
5. Apply incumbent preference only as a **tie-breaker**, not as a hard restriction on discovery.
6. Return at most one new entry for a correlated event, unless explicit pyramiding policy authorizes an add-on.

### Example arbitration

| Candidate | Source | Stage | Regime | Decision |
|---|---|---|---|---|
| ORB re-fire | 32 / 3min | Already consumed | TREND_UP | Reject: `ONE_SHOT_CONSUMED` |
| Bullish Engulfing | 1 / 1min | CONFIRMED | TREND_UP | Eligible for arbitration if preset 1 qualifies |
| Bullish Engulfing | 4 / 1min | CONFIRMED | TREND_UP | Merge with same underlying market event |
| Trend Continuation | 32 / 3min | Not triggered | TREND_UP | No candidate |
| Final BUY | Arbitrated | Qualified | TREND_UP | **WAIT/BLOCK** if 2 longs exceed exposure policy |

No order is implied by this example. Presets with insufficient history must not be called statistically qualified solely because they emitted a signal.

## 11. Performance eligibility, zero-trade ties and stability

- Maintain `best_available_preset` for research and `eligible_preset_set` for execution.
- Treat zero closed trades as **undefined evidence**, not as a neutral profitability score.
- Provisional minimum: >=20 independent closed trades in a past-only training window for performance-based promotion; use a configurable research/observe mode for smaller samples.
- `ACTIVE` stability is necessary only if your operational policy defines it as such, but never sufficient without independent performance/risk checks.
- `OBSERVE`, `WARNING`, `OFF`, `INSUFFICIENT` are non-executable for new entries until explicit policy validation.
- Preserve incumbent on equal/undefined scores; require meaningful improvement (e.g. >=10% normalized risk-adjusted score, 3 successive completed scans) before switching. A score of zero cannot use a percentage improvement formula; require absolute margin or keep incumbent.
- Evaluate 2–3 challengers periodically; full sweep on regime change, incumbent downgrade, persistent starvation or scheduled refresh.
- If no preset is eligible, return `NO_ELIGIBLE_PRESET` and WAIT. Do not force a winner into execution.

**Avoid replay leakage:** Stable state must be reconstructed only from information available at each replay timestamp, not from later historical outcomes.

## 12. Portfolio risk and same-direction pyramiding

Two open longs must be evaluated **together**, regardless of preset or timeframe.

### Proposed safeguards (paper-trading defaults; tune)

- Risk per new trade: 0.25–0.5% of allocated strategy capital.
- Daily aggregate loss cap: 1–2% including worst-case open-position risk.
- Maximum 2 correlated same-direction positions by default; additional entries require explicit pyramiding approval and total risk headroom.
- Maximum 3 consecutive losing trades before new-entry cooldown.
- Enforce stop placement, minimum reward/risk, bid/ask spread and option liquidity before quantity sizing.
- For NIFTY options, aggregate risk by underlying, direction, expiry and option Greeks when available; option premium and index price cannot be treated as interchangeable P&L units.

### Example

Account allocation ₹200,000; 0.5% risk budget = ₹1,000 per trade. Two existing positions have ₹600 and ₹500 worst-case stop risk. If portfolio cap is ₹1,500, remaining headroom is ₹400, so a proposed ₹700-risk BUY must be blocked or reduced to a valid lot size within ₹400. If no valid lot fits, return `BLOCK: RISK_BUDGET_EXCEEDED`.

**Risk sizing:** `lots = floor(available_risk / (risk_per_lot_including_costs))`. Validate lot size, margin and slippage; never create fractional option lots.

### Gate ordering

1. Emergency stop/kill switch.
2. Broker and ledger reconciliation.
3. Daily loss / maximum exposure.
4. Existing correlated positions and pyramiding policy.
5. Candidate stop, liquidity, spread, slippage and position size.
6. Order idempotency and final authorization.

Entry gates must never prevent stop-loss, exit or reconciliation processing.

## 13. Feature flags and safe rollout

```yaml
candidate_discovery_v2: true       # shadow collection only initially
candidate_arbitration_v2: false
trend_continuation_v1: false
decision_gate_v2: false             # enable only after tests and shadow parity
qualified_tf_v2: false
ledger_v2: false
```

**Rollout order:**

1. **Baseline:** Pin source/config/data and replay 09:35–09:50 plus a full day. Capture old winner, signals, orders, P&L and positions.
2. **Shadow discovery:** Collect all candidates; preserve existing winner-only execution. Verify 09:42 engulfing is captured but not ordered.
3. **Shadow qualification:** Record eligibility and reason codes; compare with old results.
4. **Arbitration:** Deduplicate multiple engulfing signals; verify at most one correlated candidate survives.
5. **Decision gate:** Enable in paper mode with position/risk checks; prove two-long exposure is handled correctly.
6. **Trend continuation:** Add behind its own flag; A/B test separately so its impact is measurable.
7. **Stability:** Enable hysteresis/challenger refresh after measuring zero-history tie behavior.
8. **Live:** Start only after full replay parity, no unexplained state mismatch/phantom close, and broker reconciliation tests.

Rollback must preserve immutable trade history and continue managing existing positions.

## 14. Observability: why a signal was not executed

For every completed candle, emit a structured decision record with:

```json
{
  "run_id": "replay_20261228_091500",
  "candle_close_ts": "2026-12-28T09:42:00+05:30",
  "ranked_winner": 32,
  "winner_tf": "3min",
  "winner_signal": 0,
  "candidate_count": 4,
  "unique_market_events": 1,
  "candidate_origins": ["1:1min", "4:1min", "8:1min", "9:1min"],
  "setup": "BULLISH_ENGULFING",
  "regime": "TREND_UP",
  "stability_eligible": null,
  "performance_eligible": null,
  "existing_correlated_longs": 2,
  "decision": "WAIT",
  "reason_codes": ["ELIGIBILITY_NOT_EVALUATED", "PORTFOLIO_RISK_NOT_EVALUATED"]
}
```

**Illustrative diagnostic record only:** Candidate counts and dispositions must be derived from actual files. Never invent a valid order or claim a blocked decision without evaluating the gates.

### Required dashboard counters

- Candidate signals by preset, timeframe, setup and regime.
- Detected → confirmed → qualified → arbitrated → authorized → filled funnel.
- Rejection reasons and time-to-confirm.
- Winner-only missed candidates.
- Zero-trade/insufficient-history ranking occurrences.
- Preset promotion frequency and cooldown outcomes.
- Existing correlated exposure and blocked pyramids.
- Stale-signal rate, phantom closes, ledger mismatches and dropped log records.
- Full versus reduced sweep p50/p95, cache hit rate and actual worker utilization.

## 15. Source modules to inspect and likely changes

| Module | Implementation work |
|---|---|
| `entry_assembler.py` | Keep one-shot ORB/VWAP; add separate continuation setup and provenance |
| `presets.py` | Explicit regime-to-setup permissions; typed configuration and overrides |
| `state_population.py` | Separate winner execution state from all-candidate discovery; avoid phantom closes |
| `trading_engine/stability/engine.py` | Eligibility, zero-history ties, hysteresis, challenger refresh |
| `trading_engine/execution/optimizer.py` | `best_available_tf` versus `qualified_tf` |
| `trading_engine/engine/preset_sweep.py` | Periodic challengers and valid partial-sweep handling |
| `trading_engine/engine/exec_ledger.py` | Immutable position ownership, idempotency and reconciliation |
| `trading_engine/engine/ledger_events.py` | Structured candidate, authorization and position events |
| `trading_engine/monitoring/logging_config.py` | Reliable audit sink, rate limiting and drop counters |
| `trading_engine/execution/optimizer_tf.py` | Warmup preflight; failed TFs not rankable |
| `trading_engine/execution/exit_trailing.py` | Numeric trailing-stop config normalization |

File paths are based on user diagnosis and prior logs; verify actual imports and call sites before editing.

## 16. Test matrix and acceptance criteria

| Test | Expected result |
|---|---|
| 09:39 ORB first crossing | Exactly one ORB candidate; correct timestamp |
| 09:42 price still above ORB | No repeated ORB candidate |
| 09:42 1min Bullish Engulfing on 4 presets | Four source candidates, one deduplicated market opportunity |
| Winner 32 / 3min signal=0 | Discovery still sees qualified non-winner candidates |
| `regime_scalp_only_in_range=True` | Preset 32 scalp pattern vetoed; other preset policies unaffected |
| Two existing same-direction longs | New BUY blocked or sized only if pyramiding risk allows |
| All ranking scores zero / no closed trades | No forced performance promotion; WAIT if none eligible |
| `decision_gate_v2=False` | Legacy behavior preserved in shadow phase; diagnostics still collected |
| Stale 1min signal arrives after window | Historical-only; never a fresh order |
| Incomplete HTF candle | Excluded from decision context |
| 17/18 bars where 30 required | `INSUFFICIENT_DATA`; no crash or zero-trade winner |
| Preset switch with open positions | Position owner, stop and P&L unchanged |
| Phantom close without published open | Quarantine; no ledger realized P&L |
| Worker pool failure | Complete serial fallback or explicit partial failure, never silent promotion |
| Replay restart | No duplicate signals/orders/fills; deterministic state |
| Full day replay | Compare net P&L, drawdown, trade count, cost, entry latency and signal starvation to baseline |

### Success metrics

- 100% of new orders have a prior `CONFIRMED` candidate and explicit `ALLOW` authorization.
- 0 orders from stale, OFF/OBSERVE/insufficient-history candidates.
- 0 duplicated orders for one correlated market event unless approved pyramiding.
- 0 unexplained phantom closes, state mismatches or orphan positions.
- 100% existing positions continue exit management when entry is blocked.
- Reduced missed *qualified* candidates without an unacceptable increase in net drawdown, slippage or false entries.
- Performance compared at identical replay inputs and equivalent preset workloads.

## 17. Developer execution checklist

- [ ] Trace bridge's winner-only CSV read and introduce a shadow all-candidate collector.
- [ ] Define immutable candidate IDs and cross-preset market-event dedupe keys.
- [ ] Add candidate stage transitions and rejection reason codes.
- [ ] Preserve ORB/VWAP one-shot semantics.
- [ ] Add trend continuation as a separate, feature-flagged setup.
- [ ] Define regime/setup permissions per preset, not a global scalp toggle.
- [ ] Implement hard gates, weighted soft confirmations and minimum evidence requirements.
- [ ] Add eligible challenger selection without treating zero-trade ties as wins.
- [ ] Add independent portfolio-level authorization and safe pyramiding.
- [ ] Keep exits independent of new-entry gate and preserve original position ownership.
- [ ] Instrument candidate-to-order funnel, stale signals, state mismatch and performance.
- [ ] Run deterministic 09:35–09:50 replay, full-day replay, shadow and paper tests.
- [ ] Enable production flags only after all safety and regression criteria pass.

## 18. Explicit non-goals

- No blanket change of `regime_scalp_only_in_range` to `False`.
- No BUY on every bar simply because price is above EMA/VWAP/ORB.
- No execution of every non-winning preset's signal.
- No promotion based on zero-trade scores or future replay outcomes.
- No assumption that more signals means higher profitability.
- No change to existing stop/exit behavior without dedicated regression tests.

**Definition of done:** The 09:42 non-winner engulfing is visible as a candidate with a traceable disposition, but it is only traded if preset eligibility, regime compatibility, freshness, deduplication and portfolio risk all pass. Trend-continuation opportunities can be discovered without corrupting one-shot ORB/VWAP semantics, and replay/live state remains consistent.

---

## 19. Should these changes apply to every preset?

**Decision: Apply the common infrastructure to all presets, but do NOT force the same entry rules or enable every preset for live execution.** This is a better design than either (a) winner-only discovery or (b) unrestricted execution of all 27+ presets.

### 19.1 Applicability matrix

| Capability | All presets? | Implementation policy |
|---|---|---|
| Candidate discovery and source provenance | **Yes, where enabled** | Collect for all configured presets in shadow mode; use efficient shared indicator computation and bounded work |
| Signal ID, freshness, replay timestamp, audit events | **Yes** | Mandatory common contract; reject malformed events |
| OHLCV validation and warmup preflight | **Yes** | Mandatory, timeframe-specific, fail closed |
| Portfolio risk, kill switch, exposure, deduplication | **Yes** | Centralized; no preset can bypass it |
| Immutable position ownership and exit management | **Yes** | Central ledger; exits continue regardless of entry eligibility |
| Stability/performance eligibility | **Yes, for execution** | Same interface, but evaluate using strategy-appropriate history and windows |
| Trend continuation | **No, opt-in** | Trend-following profiles only after out-of-sample validation |
| ORB ignition | **No, opt-in** | Only breakout/ignition presets; one-shot per session |
| VWAP cross | **No, opt-in** | Only profiles whose rules define a fresh VWAP crossing |
| Bullish/Bearish Engulfing | **No, opt-in** | Pattern-capable profiles; regime and direction must be compatible |
| Mean reversion in strong trend | **Usually no** | Restrict to approved countertrend mode with additional risk controls |
| ADX/EMA slope as hard filters | **Not universally** | Strategy-specific; use soft evidence where appropriate |
| Minimum historical sample | **Common principle, configurable** | Do not pretend all presets have identical trade frequency or holding period |
| Timeframe selection | **Per preset** | Each preset has its own allowed TFs and `qualified_tf`; never reuse winner TF globally |
| Pyramiding | **No, default off** | Explicit opt-in with portfolio-level risk headroom |

### 19.2 Recommended preset families

Use explicit **capability profiles**, not numeric ID checks scattered throughout code. The following groupings are provisional and must be checked against actual preset definitions:

| Family | Examples from logs | Appropriate setups | Avoid by default |
|---|---|---|---|
| Trend ignition / breakout | 32 Trend Ignition, 18 Breakout Hunter | ORB, fresh breakout, validated trend continuation | Repeated BUY solely because price stays above ORB |
| Trend runner / pullback | 33 Trend Runner, 34 Ride The Trend, 17 Trend Pullback | Pullback/resumption, continuation after consolidation | Unbounded chasing far from EMA |
| Balanced / hybrid | 1 Balanced, 4 Legacy RR=2, 11 Balanced Plus | Trend-aligned candle patterns, selected breakouts | All patterns in all regimes |
| Scalp / high win-rate | 3 Conservative Scalping, 7 Tight Scalp High-WR, 14 Ultra Tight Scalp | Short-lived pattern setups on supported low TFs | Slow HTF trend-only rules imposed as mandatory |
| Mean reversion | 19 Mean Reversion | Range extremes and reversion with regime confirmation | Countertrend entries in strong directional moves |
| Risk/reward variants | 9 Asymmetric R:R 1:3, 15 R:R 1:4 Runner, 20 Aggressive R:R 1:5 | Inherit their actual underlying entry strategy; alter exit/risk profile | Treat R:R label alone as a distinct signal detector |

**Important:** A preset's name does not prove its actual logic. Generate the definitive family mapping from the code/config, then review manually. Presets 10→3, 26→12, 29→11, 30→8 and 31→12 were logged as aliases in prior sweeps; alias relationships should be validated before counting independent strategies or running duplicate work.

### 19.3 Configuration-driven capability registry

```yaml
# Example only; not a replacement for the existing preset definitions.
preset_capabilities:
  '32':
    family: trend_ignition
    allowed_timeframes: [1min, 2min, 3min, 5min]
    allowed_regimes: [TREND_UP, TREND_DOWN]
    enabled_setups: [ORB_BREAK, VWAP_CROSS, PULLBACK_RESUMPTION]
    experimental_setups: [TREND_CONTINUATION]
    pattern_in_trend: false
    pyramiding_enabled: false
  '1':
    family: balanced
    allowed_timeframes: [1min, 2min, 3min, 5min]
    allowed_regimes: [TREND_UP, TREND_DOWN, RANGE]
    enabled_setups: [BULLISH_ENGULFING, BEARISH_ENGULFING]
    experimental_setups: []
    pattern_in_trend: true
    pyramiding_enabled: false
  '19':
    family: mean_reversion
    allowed_timeframes: [1min, 3min, 5min, 15min]
    allowed_regimes: [RANGE]
    enabled_setups: [RANGE_REVERSION]
    experimental_setups: []
    pattern_in_trend: false
    pyramiding_enabled: false
```

Validate that the registry matches each preset's actual entry code. The listed timeframes and setup assignments are illustrative, not verified configuration values. Unknown presets should default to **shadow-only** until reviewed, not inherit a permissive profile.

### 19.4 How to handle 27+ presets efficiently

**Discovery coverage and execution coverage are different:**

1. **Shadow discovery:** Initially collect candidates from every configured unique preset/TF combination to measure missed opportunities and filter behavior. Cache common OHLCV and indicators; deduplicate alias configurations.
2. **Eligible execution pool:** Only allow presets with validated configuration, supported market regime, sufficient past-only evidence, acceptable recent performance and safe execution status.
3. **Challenger pool:** Evaluate a small set of eligible or nearly eligible alternatives at a defined cadence; do not promote merely because the incumbent has no signal on the current candle.
4. **Portfolio arbitration:** Even if 5 presets generate BUY signals, group correlated opportunities and authorize at most one entry unless explicit pyramiding rules pass.
5. **Fallback:** If no eligible candidate exists, return `WAIT/NO_ELIGIBLE_PRESET`; never execute an unqualified preset to solve signal starvation.

Suggested shadow diagnostic metrics per preset: `detected`, `confirmed`, `eligible`, `deduplicated`, `risk_blocked`, `filled`, `net_R`, `max_drawdown`, `sample_size`, `avg_signal_latency_ms`. Track these per regime and timeframe.

### 19.5 All-preset arbitration example

At 09:42, suppose:

- Preset 32 / 3min: no fresh ORB/VWAP/pullback event.
- Presets 1, 4, 8, 9 / 1min: Bullish Engulfing candidate.
- Preset 19: range-only strategy, incompatible with `TREND_UP`.
- Two existing long positions remain open.

**Correct processing:** Collect four engulfing source candidates, validate each preset's actual capability and historical eligibility, merge candidates referring to the same market impulse, then apply portfolio exposure. The final decision may still be `BLOCK` or `WAIT`. No blanket enablement and no four simultaneous BUY orders.

### 19.6 Rollout for all presets

| Step | Scope | Success criterion |
|---|---|---|
| A | All presets, shadow only | Every enabled preset/TF candidate has traceable provenance; no live execution change |
| B | Capability registry and aliases | All presets mapped; unknowns disabled for execution; duplicate work eliminated |
| C | Hard safety gates across all | No preset bypasses stale-data, risk, dedupe or stop checks |
| D | One family at a time in paper trading | Regression and risk metrics compared with baseline for each family |
| E | Challenger arbitration | No zero-score flip-flops or duplicate correlated entries |
| F | Trend continuation opt-in | Improves net risk-adjusted performance in out-of-sample replay, not just signal count |
| G | Controlled live activation | Ledger parity, broker reconciliation, no phantom closes or unauthorized entries |

### 19.7 New acceptance tests

- A scalp preset must not inherit ORB rules unless explicitly configured.
- A trend preset must not automatically trade every Bullish Engulfing.
- Mean-reversion entries must be rejected in a trend unless a separately approved countertrend profile exists.
- Two aliases of the same strategy must not create duplicate execution candidates.
- A low-frequency strategy must not be marked profitable based on 0 trades.
- A non-winning preset's qualified signal can reach arbitration, but must not bypass the common risk gate.
- Enabling all-preset shadow discovery must not alter baseline live orders.
- Full discovery must remain bounded in CPU/RAM and must not delay position exits.

**Final architecture decision:** **Universal safety and candidate infrastructure; strategy-specific entry rules; selective, evidence-based execution.** Apply that pattern to every preset, not the exact same signal logic to every preset.

---

## 20. Ranking redesign: retain preset ranking, add signal ranking

**Decision:** Keep the existing preset stability and timeframe optimization systems. Remove only the *exclusive winner-only routing rule*. Preset rank determines historical reliability; candidate rank determines which **current, eligible** opportunity is strongest; the independent risk gate determines whether an order is allowed.

### 20.1 Three independent decisions

| Decision | Owner | Input | Output | Must not do |
|---|---|---|---|---|
| A. Which strategies are reliable? | Existing stability/preset ranking | Past-only trade history, expectancy, PF, drawdown, regime, sample size | `ranked_presets`, `eligible_presets`, `reason_codes` | Automatically authorize rank 1 |
| B. Which signal is best now? | New candidate ranking/arbitration | Current confirmed signals from eligible presets, setup quality, HTF context, costs, R:R | 0 or 1 selected candidate per correlated market event | Treat four identical engulfing signals as four trades |
| C. Is entry safe? | Central decision/risk gate | Selected candidate, existing positions, daily loss, margin, spread, stop, freshness | `ALLOW`, `WAIT`, or `BLOCK` with reasons | Override hard risk gates based on score |

### 20.2 What to preserve and what to change

**Preserve:** historical preset comparison, stability states, performance metrics, per-preset timeframe optimization, existing CSV reporting, and ranking dashboards.

**Replace:**
- `candidate.preset_id == ranked_winner_id` as a mandatory discovery/execution condition.
- `candidate.timeframe == ranked_winner.best_tf` as a global timeframe condition.
- Rank-1 automatic promotion to executable status.
- Zero-trade/zero-score tie promotion without sufficient evidence.

**Add:** a per-preset `qualified_tf`, eligibility reason codes, current-signal scoring, cross-preset deduplication, and centralized authorization. Continue allowing a `ranked_winner` for reporting even if no preset is executable.

### 20.3 Proposed scoring contract

Use a normalized, transparent score **only after hard eligibility gates pass**:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class RankingFactors:
    signal_quality: float        # 0..100
    preset_reliability: float    # 0..100, requires sufficient history
    market_alignment: float     # 0..100
    reward_risk_quality: float  # 0..100, net of expected costs


def candidate_score(f: RankingFactors) -> float:
    vals = (f.signal_quality, f.preset_reliability,
            f.market_alignment, f.reward_risk_quality)
    if any(not 0 <= x <= 100 for x in vals):
        raise ValueError('ranking factors must be within 0..100')
    return round(0.40*vals[0] + 0.25*vals[1] +
                 0.20*vals[2] + 0.15*vals[3], 2)
```

Weights (40/25/20/15) are **illustrative starting values**, not validated optimums. Calibrate with walk-forward and out-of-sample replay. If historical reliability is undefined due to insufficient samples, mark the candidate `INSUFFICIENT_HISTORY`; do not invent a neutral score of 50 or 0 and silently treat it as reliable.

### 20.4 Worked example: rank 1 has no fresh signal

**Hypothetical ranking** (not actual log results):

| Preset | Historical rank | Stability | Current signal | Signal quality | Candidate disposition |
|---|---:|---|---|---:|---|
| 32 Trend Ignition | 1 | ACTIVE | None on 3min | N/A | No candidate; retain historical rank |
| 1 Balanced | 2 | ACTIVE | 1min Bullish Engulfing | 82 | Candidate, subject to qualification |
| 4 Legacy RR=2 | 3 | ACTIVE | Same 1min Bullish Engulfing | 78 | Merge as correlated event |
| 8 Wide Stop Trend | 4 | OBSERVE | Same engulfing | 75 | Research-only, not executable |
| 19 Mean Reversion | 5 | OFF | Countertrend setup | 65 | Ineligible in TREND_UP |

The candidate from preset 1 can reach risk authorization despite preset 32 remaining historical rank 1. With two existing longs, the final result may still be `BLOCK: CORRELATED_EXPOSURE`.

### 20.5 Handling ties and insufficient history

1. Keep zero-trade performance metrics **undefined** and label `INSUFFICIENT_HISTORY`.
2. If multiple candidates have equal scores, use deterministic tie-breaks: higher evidence quality, lower estimated execution cost, stronger regime fit, then stable preset ID.
3. Retain the incumbent when research ranks tie; do not flip presets on every scan.
4. Require a minimum sample before performance-based promotion (e.g. 20 closed trades, provisional) and use a separate shadow/research pool for unproven presets.
5. Require hysteresis before changing the incumbent (e.g. meaningful absolute score margin and three completed scans); percentage improvement is undefined when baseline score is zero.
6. Recompute historical metrics using only trades closed before the replay cursor; never use future trades to qualify a candidate.

### 20.6 Integration points

- `trading_engine/stability/engine.py`: return both `ranked_presets` and `eligible_presets`, with sample sizes and reasons.
- `trading_engine/execution/optimizer.py`: expose `best_available_tf` and `qualified_tf` separately per preset.
- `trading_engine/engine/preset_sweep.py`: preserve research ranking, schedule challengers, and avoid zero-score flip-flops.
- `entry_assembler.py` / candidate collector: discover confirmed signals from all enabled eligible preset/TF feeds.
- **New proposed module** `trading_engine/engine/candidate_ranker.py`: dedupe, score and select current opportunities.
- `state_population.py` / execution bridge: accept only an explicitly authorized candidate, not a winner CSV row by itself.
- `trading_engine/engine/exec_ledger.py`: record origin preset, original timeframe, candidate score, authorization and order lifecycle.

Actual function signatures and source paths must be verified before editing.

### 20.7 Feature flags and rollout

```yaml
preset_ranking_v1: true              # preserve research ranking
candidate_discovery_v2: true         # shadow-only initially
candidate_ranking_v2: false          # compare offline first
candidate_arbitration_v2: false
decision_gate_v2: false              # paper mode after safety validation
winner_only_execution_legacy: true   # rollback during shadow phase
```

1. Run identical historical replay with the legacy winner-only bridge and shadow all-preset discovery.
2. Record which valid non-winner candidates were missed, including 09:42 Bullish Engulfing.
3. Enable candidate ranking in **shadow mode**, verify dedupe and rank explanations without changing orders.
4. Enable independent authorization in paper trading; ensure existing positions and exits remain unaffected.
5. Enable candidate arbitration and disable winner-only execution only after ledger reconciliation and regression tests pass.
6. Roll out per preset family, with immediate rollback that never deletes live position history.

### 20.8 Required acceptance tests

- Historical rank 1 with `signal=0` does not suppress eligible non-winner candidates.
- Rank 1 in `OFF`, `OBSERVE`, or insufficient-history status cannot authorize an entry.
- Multiple presets detecting the same 1min engulfing yield one market-event candidate.
- Per-preset `qualified_tf` is respected; winner `best_tf` is not imposed globally.
- Zero-trade ties do not cause repeated preset promotions.
- A high signal score cannot bypass kill switch, daily loss, max correlated exposure or stop validity.
- Candidate score and tie-breaking are deterministic across identical replays.
- Shadow mode leaves legacy order output unchanged.
- Existing positions continue exit management when candidate ranking or entry authorization fails.

**Final rule:** **Do not remove ranking. Change ranking from a winner-only signal gate into a two-level quality system: preset reliability ranking + current signal ranking, followed by independent risk authorization.**
