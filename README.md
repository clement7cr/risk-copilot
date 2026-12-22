# risk-copilot

[![CI](https://github.com/clement7cr/risk-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/clement7cr/risk-copilot/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.11%2B-blue) ![agent](https://img.shields.io/badge/agent-Claude%20%7C%20local%20LLM-8a63d2) ![MCP](https://img.shields.io/badge/MCP-server-555) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

**An AI copilot for the market-risk / PnL analyst.** It investigates PnL breaks and capital moves by calling
read-only tools on two risk engines, writes the morning risk report, and hands every conclusion to a human for
approval. Guardrails reject answers that contain invented numbers or that the tool calls do not support. The
agent is evaluated on 326 labelled cases, plus 90 hold-out cases whose incident types the reference procedure
was never written for.

Both engines work on **one book**: the trades whose PnL is explained are the trades whose FRTB-SA capital is
computed, so a booking error shows up in the PnL *and* in the capital.

**At a glance**

* **326 labelled cases.** The reference procedure finds the root cause in 100% of them, and no accepted answer
  contains a number that is absent from the tool outputs.
* **90 hold-out cases**, with incident types the procedure was never written for. It finds the faulty input in 0% of
  them and accepts 29 wrong but plausible diagnoses out of 45; the guardrails block 16. This is the gap a reasoning
  agent has to close, and the benchmark measures it on the same footing.
* **One book, two impacts.** On day 482, a trade missing from the front-office feed creates a PnL error of
  EUR 9.72m, and it understates regulatory capital by EUR 13.68m.
* **Standardised against internal model.** On 16 real-market cases, FRTB internal-model capital is 0.96 × the
  standardised capital in the median, from 0.53 to 1.78: the internal model is not automatically cheaper.

![Reference procedure on known vs hold-out incident types](docs/figures/sop_known_vs_holdout.png)

This is the third project of a series:

| Repository | What it does |
|---|---|
| [`pnl-explain-engine`](https://github.com/clement7cr/pnl-explain-engine) | Daily PnL explain by Greeks, front-office vs risk-system PnL, incident injection, anomaly detection, FRTB PLA test |
| [`frtb-sa-engine`](https://github.com/clement7cr/frtb-sa-engine) | FRTB standardised-approach capital (SBM) in JAX: AAD sensitivities, Euler allocation, integrated-gradients explain of capital changes, capital-optimal hedging |
| **`risk-copilot`** (this repo) | An agent that uses both engines as tools to do the analyst's morning routine, under guardrails, with an evaluation |

---

## The job it automates

Every morning a PnL / market-risk analyst:

1. reads the PnL of each desk and its **explain** (how much of the PnL the Greeks account for);
2. investigates the **unexplained** PnL: is it a market-data error, a booking error, yesterday's error
   reversing, or a genuine market move?
3. explains why the **regulatory capital** moved;
4. writes the **morning report**, and escalates material issues.

Steps 2 and 4 take most of the time and follow a written procedure. The copilot runs that procedure with
the bank's own controls as tools. The calculations are done by the engines, and the model only decides what to check
next and writes the result. It never sends, books or amends anything.

## What it produces

A diagnosis (`risk-copilot investigate --day 482`):

```json
{
  "desk": "EQD",
  "root_cause": "missing_trade",
  "target": "trade:EQD-022",
  "pnl_impact_eur": -9715106.0,
  "escalate": true,
  "evidence": ["c01", "c02", "c03", "c04"],
  "narrative": "EQD shows an unexplained PnL of EUR 9.69m on 2026-11-09. Root cause: EQD-022 has FO quantity 0 vs -1,387 in the risk system. Re-running the desk PnL with trade:EQD-022 corrected changes the HPL by EUR -9.72m and brings the unexplained to EUR -25k (99.7% of it explained by the fix)."
}
```

The morning report (`risk-copilot morning --day 482`; full examples in [`examples/`](examples)):

> On 2026-11-09, the official HPL totals EUR 10.76m (EQD EUR 10.75m, RATES EUR 2,593), of which EUR 9.69m is
> not explained by the risk-system Greeks. The PnL anomaly detector raised an alarm (ratio 7920.131).
> Investigation of EQD: trade missing from the FO position feed (trade:EQD-022), PnL impact EUR -9.72m;
> escalation drafted for approval. FRTB-SA capital stands at EUR 43.55m, up EUR 59k on the day (no new trades:
> market effect only). Booked as in the FO feed, the book's capital would be EUR 29.87m (EUR -13.68m): the
> position break also distorts regulatory capital.

Each report and escalation is saved as a **draft pending approval** (`risk-copilot outbox approve <id> --by <name>`).
Each run is written to a hash-chained audit log, and `risk-copilot audit-verify` detects any edit to it.

## Architecture

```mermaid
flowchart LR
    U[Analyst] -->|day to investigate / question| A[Agent loop<br/>budget: steps, tool calls]
    B[Backends<br/>Claude API, OpenAI-compatible / Ollama,<br/>deterministic SOP] --- A
    A <-->|tool calls / results| T[Read-only toolbox<br/>schema validation, injection screening,<br/>call references c01, c02 ...]
    T --> P1[pnl-explain-engine<br/>PnL, explain, controls, what-if]
    T --> P2[frtb-sa-engine<br/>capital of the same book,<br/>Euler, capital explain]
    A -->|answer| G{Guardrails<br/>numbers grounded?<br/>evidence consistent?<br/>escalation policy?}
    G -->|rejected: reasons| A
    G -->|accepted| O[Outbox<br/>draft pending human approval]
    T -.-> L[(Hash-chained audit log)]
    A -.-> L
    C[MCP clients<br/>Claude Desktop, Claude Code] -->|MCP| T
```

Design rules:

* **Calculations are done by the engines; the model decides what to check and writes the result.** Every figure comes from an engine. The model
  chooses which control to run next, tests hypotheses and writes. It has a `calculate` tool and is told never
  to do arithmetic itself.
* **Read-only by construction.** No tool can write. Sending, booking and approving happen outside the agent.
* **The model's answer is not trusted.** It is checked against the tool calls actually made (see Guardrails).
* **The agent never sees the simulation's labels.** Tools read an `AnalystView` of the engines' output; the
  ground truth (`GroundTruth`) is only given to the evaluation. A test asserts that tool outputs never contain it.
* **Model-agnostic and testable offline.** The same loop runs Claude, a local model, or the deterministic
  standard operating procedure (SOP). The SOP is the reference the language models are evaluated against.

## Tools

| Tool | The real-life control it mirrors |
|---|---|
| `get_pnl_report` | Morning PnL report: HPL, explain by Greek, unexplained (robust z-score), detector alarm |
| `list_alarms` | Alarms of the PnL anomaly detector over a window |
| `drilldown_trades` | Trades driving a desk's unexplained PnL |
| `check_market_data` | Independent price verification (IPV): FO data vs a second vendor, every spot, vol node and curve pillar, plus the "unchanged since yesterday" stale-data check |
| `reconcile_positions` | FO vs risk-system positions, trade by trade |
| `what_if_pnl` | Hypothesis test: re-run the desk PnL with one input corrected and see how much unexplained disappears; `previous_day:<field>` restates yesterday's close (reversals) |
| `get_market_moves` | Market moves with z-scores, stress-day flag |
| `get_explain_quality` | FRTB PLA test (Spearman, KS, zone) per desk |
| `get_capital`, `explain_capital_change`, `top_capital_contributors`, `get_capital_hedge_proposal` | FRTB-SA capital of the same book, its day-on-day explain (position / market / formula jump), Euler allocation, the capital impact of a FO position break, optimal hedge proposal |
| `calculate` | Safe arithmetic (parsed with `ast`): the only way the model may derive a number |
| `submit_diagnosis` | Terminal tool: structured answer (JSON schema) checked by the guardrails |

## Guardrails

| Guardrail | Check | On failure |
|---|---|---|
| Schema | tool arguments and the final diagnosis validated against JSON schemas | instructive error, the model retries |
| **No invented numbers** | every number in the text (k / m / bn, %, bp, vol pts) must match a tool output within its printed precision: "EUR -1.23m" matches 1,225,000 to 1,235,000 | answer sent back with the list of untraceable numbers (max 2 repairs), then **flagged** for review |
| **Evidence verifier** | the diagnosis must follow from the calls actually made: a market-data cause needs a check flagging that field and a what-if fixing it; "no issue" needs both controls run, no clear break left, the previous day ruled out; the stated impact must equal the what-if's | same repair loop, then flagged |
| Escalation policy | escalate only operational causes with impact above materiality | same |
| Prompt injection | instruction-like text in tool outputs is wrapped as untrusted data and raises an audit alert | read-only tools: no action can be triggered |
| Budget | max steps, max tool calls, max repairs | status `budget_exceeded` / `no_answer`, nothing is sent |
| Audit | every turn, call, result and decision, SHA-256 chained | `audit-verify` names the first tampered record |
| Human in the loop | outputs are drafts; only a human approves them | — |

The guardrails are tested with scripted "models" that misbehave on purpose: an invented number, a
persistent invented number, "no issue" without running the controls, a real break left unexplained, a model that never
concludes, an infinite tool loop, an injected instruction, a tampered audit log
([`tests/test_agent_and_guardrails.py`](tests/test_agent_and_guardrails.py)).

## Evaluation

**Cases.** For each run of the PnL engine (seeds 100 to 104, 500 business days, evaluation after the
150-day training window of the detector), the cases are:

* every incident day: 6 incident types, both material and immaterial;
* the day after each incident, when the error reverses;
* every stress day;
* every false alarm of the detector;
* 5 random quiet days, as routine reviews.

That gives 326 cases: 140 incidents (105 material), 140 reversals, 12 stress days, 9 false alarms and 25 routine days.

**Metrics.**

* root-cause accuracy, overall and by class;
* target accuracy: the exact faulty field, e.g. `vol_node:CAC:3:0.9` or `trade:EQD-022`;
* desk accuracy;
* escalation precision and recall;
* impact error, measured against the true break;
* guardrail outcomes;
* effort: tool calls, tokens, cost and latency.

**Reference: the deterministic SOP** (`risk-copilot eval --backend playbook`):

| Metric | Result |
|---|---|
| Root-cause accuracy (all / material incidents / reversals / no-issue days) | 100% / 100% / 100% / 100% |
| Target accuracy · desk accuracy | 100% · 100% |
| Escalation precision · recall | 99.0% · 98.1% (1 false, 2 missed) |
| Median impact error, material incidents | 0.4% |
| Answers accepted at first submission · with untraceable numbers | 100% · 0 |
| Material incidents alarmed by the detector, then correctly diagnosed | 91.4% (all alarmed ones are diagnosed correctly) |
| Effort | 5.6 tool calls, 6 ms per case |

The three escalation errors are honest ones. The analyst estimates the impact by repricing with the
second vendor's data, which differs slightly from the golden source. For a stale vol surface whose true
error sits near the €100k threshold, that difference flips the decision.

**Reading this result.** The SOP was written knowing the incident taxonomy, and the controls are strong. So
the benchmark is solvable, and a perfect score shows that the tools are sufficient. The benchmark does not test the SOP; it tests a
language model's **reliability**:

* does it run every control?
* does it read the outputs correctly?
* does it cite real evidence and avoid inventing numbers?
* does it reach the same conclusion without being given the decision tree in code?

A model should only replace or assist the SOP, which also covers the free-form questions the SOP cannot answer, once it
matches the SOP here.

**Hold-out incidents: where the SOP breaks.** To test generalisation, the copilot injects 3 incident types the SOP
was never written for, 3 of each per seed: a wrong dividend yield, a whole EUR curve not refreshed, a whole vol
surface shifted by a few points. The controls can see them: the market-data check compares dividend yields, the
stale check covers the curve, the surface summary shows a surface-wide break. But the SOP's decision tree
does not look for them, and the diagnosis schema only offers a generic `other_data_error` class.

| Hold-out cases (45 incidents + 45 reversals) | SOP |
|---|---|
| Faulty input found | 0% |
| Accepted with a wrong but plausible diagnosis (one curve pillar instead of the whole curve; one vol node instead of the surface) | 29 / 45 |
| Stopped by the evidence verifier (a dividend break cannot be closed as "no issue") | 16 / 45 |
| Material hold-out incidents escalated | 48.8% |

The guardrails stopped every attempt to close a visible break as "no issue", but not a plausible wrong
diagnosis. That is exactly the gap a reasoning model could close, and the benchmark measures it on the same footing.

**Evaluate a language model** on exactly the same cases, loop and guardrails:

```bash
export ANTHROPIC_API_KEY=...
risk-copilot eval --backend anthropic --model claude-sonnet-5-5 --max-cases 60   # stratified subset
risk-copilot eval --backend openai --model qwen2.5:14b --base-url http://localhost:11434/v1 --max-cases 60  # local, free
```

**Give a local model enough context.** Ollama's default window can be 4,096 tokens and it cuts longer conversations silently: the model
then loses its instructions, and the benchmark measures the truncation instead of the model. The backend stops the case with an
explicit error when it sees the prompt shrink. The fix is a larger window:

```bash
printf 'FROM qwen2.5:7b\nPARAMETER num_ctx 12288\n' > Modelfile
ollama create qwen-copilot -f Modelfile      # then: --model qwen-copilot
```

The harness reports the tokens and the cost in USD of each case. As an order of magnitude, the SOP's path through a case is about 6.6 model
turns and about 19k cumulative input tokens, most of which are the system prompt and tools, cached. With
Claude Sonnet 5.5 that is a few US cents per case. Results go to `outputs/eval_<backend>_<model>/`:
`summary.json`, per-case `cases.csv`, `confusion.csv` and the full audit log.

## FRTB capital: standardised approach against internal model

The two engines also answer the question a desk asks before applying for an internal model: **would it cost less
capital?** For 4 books × 4 real-market dates (LSEG data), [`scripts/ima_vs_sa.py`](scripts/ima_vs_sa.py) computes
the same day's capital twice:

* **SA**: sensitivities-based method (MAR21) by `frtb-sa-engine`, from bump-and-reprice sensitivities of the book;
* **IMA**: internal-model capital for modellable risk factors (MAR33) by `pnl-explain-engine`: 10-day ES at 97.5%
  by full revaluation, liquidity horizons (equity vols 20 days), stress period searched from October 2019,
  IMCC = 0.5 × unconstrained + 0.5 × sum of the risk classes, then max(yesterday, m_c × 60-day average) with
  m_c = 1.5 plus the backtesting add-on of the book's VaR backtest.

![SA vs IMA](docs/figures/ima_vs_sa.png)

| | |
|---|---|
| IMA / SA, median over the 16 cases | **0.96** (from 0.53 to 1.78) |
| Cases where the internal model is cheaper | 8 of 16 |
| Stressed ES / current ES (10 days) | 2.5 × in the median (2.2 to 9.0) |
| Stress period found | always around the Covid crash (12 months from late 2019 or early 2020) |
| Backtesting add-on | 0 in 14 cases, +0.26 in 2 (6 exceptions in 2024-2025) |

What it says: **the internal model is not automatically cheaper.** The stress calibration multiplies the current ES
by 2 to 9, and the 1.5 multiplier comes on top. Depending on the book and the date, the internal model saves up to
47% or costs up to 78% more; one of the four books (seed 103) costs more under the internal model on all four dates.

Not included on either side: default risk charge and credit spread risk (the bonds are priced off the €STR curve),
non-modellable risk factors (the index, VSTOXX and €STR quotes are assumed to pass the eligibility test) and the PLA
amber surcharge. The stress search starts in October 2019, when the LSEG €STR history starts, instead of 2007 as
the rule requires: a history including 2008 could pick a harsher stress period.

## Quickstart

```bash
# the three repositories side by side
git clone https://github.com/clement7cr/pnl-explain-engine
git clone https://github.com/clement7cr/frtb-sa-engine
git clone https://github.com/clement7cr/risk-copilot
pip install -e pnl-explain-engine -e frtb-sa-engine -e "risk-copilot[dev]"
cd risk-copilot

risk-copilot build-world                      # runs both engines once (about 1.5 min), then cached
risk-copilot investigate --day 482 --show-truth
risk-copilot morning --day 482                # report draft + outbox
risk-copilot outbox list
risk-copilot eval --backend playbook          # 326 + 90 hold-out cases, seconds once the worlds are cached

# with a language model
risk-copilot investigate --day 482 --backend anthropic --model claude-sonnet-5-5
risk-copilot ask "Which trades consume the most capital on day 482, and what does the FO position break change?" --backend anthropic
risk-copilot morning --day 482 --backend anthropic --llm-summary
```

**Use it from Claude Desktop (MCP).** `risk-copilot mcp` serves the read-only tools over MCP, plus
`verify_numbers`, which applies the number guardrail to a draft written by the client's model. Run
`build-world` first, then add this to `claude_desktop_config.json` (see
[`examples/claude_desktop_config.json`](examples/claude_desktop_config.json)):

```json
{"mcpServers": {"risk-copilot": {"command": "risk-copilot",
  "args": ["mcp", "--seed", "100", "--cache-dir", "/ABSOLUTE/PATH/risk-copilot/.cache/risk-copilot",
           "--out", "/ABSOLUTE/PATH/risk-copilot/outputs"]}}}
```

**Real market data.** `--market-data data/raw/refinitiv_compact.csv --start 2020-01-02` runs the PnL engine on
the LSEG export of `pnl-explain-engine` (licensed data, never committed).

## Repository layout

```
src/risk_copilot/
  world/        engines' runs -> AnalystView (tools) / GroundTruth (evaluation only); shared-book capital;
                hold-out incidents; caching
  tools/        read-only tools, registry (validation, screening, call refs), safe calculator
  agent/        loop, backends (Claude, OpenAI-compatible, scripted), deterministic SOP, prompts, diagnosis schema
  guardrails/   number grounding, evidence verifier, injection screening, hash-chained audit log
  evaluation/   labelled cases, scoring, harness
  report/       morning report, human-approval outbox
  mcp_server.py MCP server (Claude Desktop / Claude Code)
  cli.py
tests/          27 tests, offline (SDKs exercised with a mocked HTTP layer)
scripts/        README figure
docs/METHODOLOGY_FR.md   detailed methodology (French)
examples/       morning reports, a diagnosis, Claude Desktop config
```

## Limitations

* **Synthetic incidents.** The 6 incident types are injected by the PnL engine. Real breaks are messier:
  several causes at once, late bookings, corporate actions, model changes.
* **Grounding is not correctness.** The number check guarantees that each figure exists in a tool output,
  not that it is used in the right place. The evidence verifier covers the key figures of a diagnosis
  (cause, target, impact), but not every sentence of a free-form answer.
* **Injection screening is a heuristic.** The real protection is structural: the tools are read-only and the
  answers are verified.
* **A static book.** The shared book has no new trades, so every capital move is a market effect. The FRTB-SA
  engine's own demo book, with daily trade flow and a large client trade, is still available
  (`CopilotConfig(capital_source="frtb_demo")`).
* **Sensitivities by bump-and-reprice** for the shared book. The PnL engine's 7y pillar is split onto the
  MAR21 5y and 10y vertices, and the vega of each expiry row is mapped onto the MAR21 option maturities.
* **No LLM results in this README yet.** Running an LLM needs an API key or a local model. The harness is ready, and
  results will be added as they are produced.

## Roadmap

* LLM results (Claude Sonnet / Haiku, a local model) on known and hold-out incidents, and the failure modes they reveal.
* Trade lifecycle in the shared book (new trades, expiries), so that capital moves have a position effect.
* Ticketing and e-mail connectors behind the approval step.

## Licence

MIT. Market data from LSEG is licensed and is not part of this repository.
