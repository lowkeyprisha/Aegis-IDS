# Aegis-IDS

Agentic AI for adaptive intrusion detection and response. A Layer-1 machine-learning
classifier labels each network flow; four agents then reason about what it could not
classify, respond to confirmed attacks, report in plain language, and retrain the
classifier on what was learned.

It implements the proposal in *Agentic AI for Adaptive Intrusion Detection* on top of
two base papers:

- **Paper 1** - Kasongo (2023): XGBoost feature selection feeding an RNN/LSTM/GRU classifier.
- **Paper 2** - Soltani et al. (2021): open-set recognition (DOC++), clustering, expert
  labelling and model updates with no downtime.

```
Raw flows -> Triage Agent -> NORMAL (high confidence) ------------------> log & stop
                 |  \
                 |   KNOWN ATTACK (high confidence) -------------------> Responder Agent
                 v                                                          |  threat intel
        UNKNOWN / low confidence / suspicious burst                         |  severity
                 v                                                          |  firewall rule
          Investigator Agent                                                v
          summary -> RAG -> reasoning                              auto-block (low risk)
            |            \                                         or human approval
       auto_label   queue_for_human_review
            |
            +--> malicious -> Responder        Reporter Agent (scheduled):
            +--> retrain buffer  <-----------  audit log -> incident report -> retrain decision
                                                              -> clone, retrain, validate, hot-swap
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # optional: add an LLM API key

python -m pytest -q                 # run the tests
python -m scripts.demo              # whole closed loop in a throwaway workspace

python -m scripts.train             # train and activate the Layer-1 model
python -m scripts.run_pipeline --n 1600
python -m scripts.review list       # pending approvals and human reviews
python -m scripts.run_reporter      # incident report + retraining decision
streamlit run ui/app.py             # dashboard at http://localhost:8501
python -m evaluation.evaluate       # metrics + the five result graphs
```

Everything runs offline with no API key: the Investigator then uses the offline
reasoner and the knowledge base uses a hashing embedder. See "Optional components".

## How each part works

| Part | File | What it does |
|---|---|---|
| Layer-1 classifier | `ml/classifier.py` | signed-log + Min-Max scaling, XGBoost feature selection, GRU or XGBoost backbone, open-set rejection |
| Triage Agent | `agents/triage.py` | runs the classifier, routes the flow, escalates suspicious bursts |
| Investigator Agent | `agents/investigator.py` | plain-language summary, RAG over attack-family profiles, reasoning, `auto_label` / `queue_for_human_review` |
| Responder Agent | `agents/responder.py` | threat intel, severity, validated firewall rule, auto-block or human approval |
| Reporter Agent | `agents/reporter.py` | scheduled log review, incident report, retraining decision and trigger |
| Orchestration | `agents/graph.py` | LangGraph `StateGraph` (plain state machine as fallback) |
| Human in the loop | `agents/operations.py` | approve/reject actions, label queued flows |
| Model registry | `ml/registry.py` | versioned models, atomic active pointer, hot swap |
| Storage | `storage/` | SQLite: audit log, review queue, retrain buffer, actions, reports |
| Dashboard | `ui/app.py` | Streamlit: run traffic, review, approve, audit trail, reports, models |

### Layer 1 and open-set rejection

The classifier returns a known class with a confidence, or `UNKNOWN`. A flow is rejected
as unknown if it fails either test:

1. **Score threshold (DOC-style):** each class has its own threshold fitted from its
   training scores, `t = max(0.5, 1 - 3 * std)`.
2. **Novelty:** mean distance to the 5 nearest training points of the predicted class,
   against the 99th percentile of that class's own distances.

### Investigator

1. `get_flow_features` turns raw metrics into observation tags and a sentence
   ("very long-lived connection; data trickled slowly; ...").
2. The summary is embedded and the closest attack-family profiles are retrieved from
   ChromaDB (`agents/tools/rag_store.py`).
3. The reasoner decides and must call exactly one tool.
4. Guardrails in code can downgrade an auto-label to human review: the label must exist
   in the knowledge base, be among the retrieved profiles, have confidence of at least
   `AUTO_LABEL_MIN_CONFIDENCE` (0.75) and retrieval similarity of at least `RAG_MIN_SIMILARITY`.

Auto-labelled flows with confidence of at least `RETRAIN_MIN_CONFIDENCE` (0.90), and
every human-labelled flow, go to the retrain buffer.

### Responder safety

- Rules are built as argv lists and never as shell strings.
- Private, loopback, link-local, multicast and reserved addresses, allowlisted ranges,
  IPv6 and CIDRs broader than `/24` are refused.
- `High` and `Critical` severities, and anything below `AUTO_ACTION_MIN_CONFIDENCE`,
  wait for human approval. Host isolation is never automatic.
- `FIREWALL_DRY_RUN=true` by default: rules are recorded, `iptables` is not invoked.
  Setting it to `false` makes approved and auto-blocked rules run `iptables` on the
  host, which needs root. Do that only on a machine you intend to protect.

### Reporter and retraining

The Reporter triggers retraining when at least `RETRAIN_MIN_SAMPLES` confident samples
are buffered and a new class has `RETRAIN_MIN_PER_CLASS` of them. The new model is
trained beside the old one and only replaces it if macro-F1 on the old model's held-out
known classes drops by at most `RETRAIN_MAX_F1_DROP`. Activation is one atomic file
rename; running pipelines pick up the new version on the next flow.

## Design decisions that differ from the report

| Report | Implementation | Why |
|---|---|---|
| Auto-label at about 75% *similarity* | 75% gate on the reasoner's *confidence*, plus a retrieval-similarity floor | raw cosine similarity is not calibrated; graph 2 sweeps the gate |
| DOC++ | DOC-style per-class thresholds plus a nearest-neighbour novelty test | same family of method, not a line-by-line DOC++ reimplementation |
| Triage routes on the classifier only | Triage also escalates benign-looking flows from a source showing burst behaviour | a single FTP login looks benign; fifty in a minute do not |
| Known attack arrows into the Investigator (diagram) | high-confidence known attacks go straight to the Responder (report text) | the diagram and the text disagreed; the text is followed |

## Data

- **Bundled synthetic generator** (`ml/data.py`): CIC-IDS2017-style flows from parametric
  profiles, with four attack types held out as zero-days. It exists so the system runs
  anywhere. It is not a benchmark.
- **CIC-IDS2017 / CSE-CIC-IDS2018**: download the "MachineLearningCSV" files from the
  Canadian Institute for Cybersecurity and run

  ```bash
  python -m scripts.train --cic data/cic/*.csv --holdout DOS_SLOWHTTPTEST FTP_PATATOR DOS_GOLDENEYE WEB_BRUTEFORCE
  python -m evaluation.evaluate --cic data/cic/*.csv
  ```

  Those CSVs contain no IP addresses, so blocking cannot be exercised on them.

## Results on the synthetic data

Measured by `python -m evaluation.evaluate` (4,000-flow stream with zero-day attacks,
XGBoost backend, offline reasoner, hashing embedder). These show how the system behaves
on data whose attack profiles were written for this project; they are not benchmark
results and must not be reported as accuracy on real traffic.

| Metric | Closed-set Layer 1 only | Aegis-IDS |
|---|---|---|
| Attack detection recall | 0.589 | 0.927 |
| Attack detection precision | 0.975 | 0.991 |
| False-positive rate | 0.015 | 0.009 |
| Macro-F1 across attack families | 0.715 | 0.818 |

- Flows needing a human: 285, against 896 if every unknown flow went to an expert (68% fewer).
- At the 0.75 gate the Investigator auto-labels 68% of investigated flows at 96% precision.
- Zero-day flows flagged: SlowHTTPTest 98%, FTP-Patator 86%, web brute force 85%, GoldenEye 74%.
- Web brute force is never auto-labelled with the correct family; it is escalated to a
  human instead. Paper 2 reports the same weakness for web attacks.
- Latency per flow: triage 2.6 ms, investigator 4.9 ms (no LLM call), responder 0.9 ms.

Graphs are in `evaluation/results/`: F1 by family, threshold sweep, human-review
workload, zero-day detection, latency.

## Optional components

| Component | Enable with | Default without it |
|---|---|---|
| Claude, GPT or Gemini reasoning | `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GEMINI_API_KEY` (free tier) in `.env` | offline indicator-matching reasoner |
| MiniLM embeddings | `pip install sentence-transformers` | hashing embedder |
| GRU backbone | `pip install torch`, `L1_BACKEND=gru` | XGBoost backbone |
| Real IP reputation | `ABUSEIPDB_API_KEY` | simulated reputation |

If an LLM call fails, that flow is decided by the offline reasoner and the audit log
says so. Set `ANTHROPIC_MODEL` / `OPENAI_MODEL` to a model your account can use.

## What has and has not been run

Run and passing in the development sandbox: the test suite, the CLI workflow, the
Reporter's retrain and hot swap, the dashboard (rendered and exercised through
Streamlit's test harness), the evaluation, and (with PyTorch installed) the GRU
backbone, including its own demo run and evaluation pass.

Not run there, because the dependencies or credentials were unavailable:

- MiniLM embeddings (the model could not be downloaded)
- real Anthropic / OpenAI calls (the request and response handling is tested against stand-in clients only)
- AbuseIPDB lookups, real `iptables` execution, the Docker image, and loading the real
  CIC-IDS2017 / 2018 files (the loader is tested on files written in their format)

### GRU vs XGBoost

Both backbones were trained and evaluated head-to-head on the same synthetic stream
(20,000 flows). XGBoost is the default:

| Backbone | Train time | Macro-F1 (held-out known classes) | Notes |
|---|---|---|---|
| XGBoost (`L1_BACKEND=xgb`, default) | ~2 s | 0.995 | no extra dependency |
| GRU (`L1_BACKEND=gru`) | ~15 s | 0.978 | needs `pip install torch`; 2-layer GRU + MLP head, OneCycleLR |

GRU is a legitimate alternative, not a placeholder, but on this data it is both slower
to train and slightly less accurate, so there's no reason to switch unless you want to
show the RNN backbone from Paper 1 specifically.

## Deployment

**Docker**

```bash
cp .env.example .env
docker compose up --build        # dashboard on :8501 plus a Reporter running every 5 minutes
```

**Streamlit Community Cloud**: push the repository to GitHub, create an app with
`ui/app.py` as the main file, and add your `.env` values under *Secrets*. Storage there
is ephemeral, so the model and database reset when the app restarts.

**Render / Railway / Fly**: deploy the `Dockerfile` as a web service and attach a
persistent disk at `/app/data` and `/app/models`.

Keep `FIREWALL_DRY_RUN=true` on any hosted deployment.

## GitHub

```bash
git init && git add . && git commit -m "Aegis-IDS: agentic intrusion detection and response"
git branch -M main
git remote add origin https://github.com/lowkeyprisha/aegis-ids.git
git push -u origin main
```

`.env`, `data/` and `models/` are git-ignored. CI (`.github/workflows/ci.yml`) runs the tests on every push.

## Configuration

All settings are environment variables (see `.env.example` and `config/settings.py`).

| Variable | Default | Meaning |
|---|---|---|
| `L1_CONFIDENCE_THRESHOLD` | 0.85 | below this, Triage sends the flow to the Investigator |
| `AUTO_LABEL_MIN_CONFIDENCE` | 0.75 | Investigator's auto-label gate |
| `RAG_MIN_SIMILARITY` | 0.15 | retrieval floor for auto-labelling |
| `AUTO_ACTION_MIN_CONFIDENCE` | 0.80 | below this, a block needs approval |
| `HUMAN_APPROVAL_SEVERITIES` | `["High","Critical"]` | severities that always need approval |
| `RETRAIN_MIN_CONFIDENCE` | 0.90 | bar for entering the retrain buffer |
| `RETRAIN_MIN_SAMPLES` / `RETRAIN_MIN_PER_CLASS` | 150 / 30 | Reporter's retraining trigger |
| `RETRAIN_MAX_F1_DROP` | 0.03 | largest tolerated loss on known classes |
| `ESCALATE_ON_CONTEXT` | true | behavioural escalation in Triage |
| `FIREWALL_DRY_RUN` | true | record rules without running `iptables` |
| `FIREWALL_ALLOW_TEST_NETS` | false | treat RFC 5737 demo addresses as blockable |
| `FIREWALL_ALLOWLIST` | `[]` | addresses that must never be blocked |
