# Cipla Strategy Copilot

An AI decision-intelligence platform for prioritizing Cardiac-market
opportunity spaces, built for the **Ascend Season 4 / Cipla case study**.
Combines the internal Cardiac MAT dataset with an extensible external
knowledge base (RAG) and an 11-agent LangGraph workflow.

## Quick start

```bash
cd cipla_copilot
python -m venv venv && source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
streamlit run app.py
```

The Cardiac dataset (`data/cardiac_dataset.xlsx`) is already bundled and
loads automatically. Everything works **without** a Gemini API key — the
scoring engine is fully rule-based/deterministic, and every LLM-dependent
agent gracefully falls back to a rule-based structured summary. Add a key
in **Strategy Configuration** to unlock AI-generated narrative synthesis
and semantic (embedding-based) search.

## Architecture

**Layer 1 — Knowledge Intelligence** (`Resource Manager`, `knowledge/`,
`vector_db/`): upload/link resources, auto-categorized into 9 intelligence
categories, versioned (never overwritten), chunked + embedded into
ChromaDB (falls back to TF-IDF search if `chromadb` or a Gemini key isn't
available, so search never breaks).

**Layer 2 — Decision Intelligence** (`agents/`, `agents/pipeline.py`): a
LangGraph `StateGraph` chaining Planner → Market → Competition → Disease →
Innovation → Pricing → Policy → Macro → Right-to-Win → Opportunity Scoring
→ Gemini Strategy. Falls back to plain sequential execution of the same
node functions if `langgraph` isn't installed — identical output either
way.

**Scoring model** (`utils/scoring_engine.py`): opportunity spaces =
`CARDIAC SUB SEGMENTS`. Five metrics, each normalized 0–100 so higher is
always better for Cipla:
- **Market Attractiveness** — MAT FEB'26 size (min-max normalized)
- **Growth Potential** — 2-year MAT CAGR (FEB'24 → FEB'26)
- **Competition** — `100 - normalized HHI` (fragmented = higher score)
- **Risk** — `100 - normalized volatility` of last 3 months' sales
- **Right to Win** — 70% Cipla's current value share in the sub-segment + 30% whether Cipla already competes in the parent Cardiac segment

Strategy weights (all sum to 100):

| Strategy Mode | Growth | Right to Win | Market | Competition | Risk |
|---|---|---|---|---|---|
| Growth Mode | 40 | 25 | 15 | 10 | 10 |
| Balanced (Cipla Default) | 30 | 30 | 20 | 10 | 10 |
| Defensive Mode | 20 | 35 | 15 | 10 | 20 |
| Custom Strategy | user-defined sliders, must sum to 100 |

## Pages

1. **Dashboard** — status cards, top opportunities, opportunity-score bar chart, market-share pie, radar profile of top 5, competition-vs-growth scatter.
2. **Resource Manager** — add/upload resources, auto-categorization, versioning, refresh, search, enable/disable per resource, export/import config.
3. **Dataset Manager** — summary stats, missing values, column types, replace/merge/append, preview.
4. **Strategy Configuration** — presets + custom sliders, Gemini API key entry & live validation (never hardcoded — read from env var or local gitignored secrets file).
5. **AI Analysis** — runs the full 11-agent pipeline, shows executive summary + full ranked table + per-agent structured JSON trail (source traceability).
6. **Scenario Simulator** — 7 assumption sliders recompute Opportunity Scores live; shows rank changes and an explanation.
7. **Report Generator** — exports Word / PowerPoint / PDF.
8. **Settings** — app config, connection status, full activity log.

## What's real vs. what's a deliberate simplification

This is a genuinely working app, not a mockup — but it's honest about scope:

- **Website "Refresh"** currently bumps the version number and timestamp as a placeholder; it does not run a live scraper. Wiring a real fetcher (e.g. `web_fetch`-style logic per source) is a natural next increment and the versioning/metadata plumbing underneath is already built to support it.
- **Disease / Innovation / Policy / Macro agents** rely entirely on whatever you upload to the Knowledge Base (there's no such data in the internal dataset) — upload a WHO report, a CDSCO filing, an NPPA circular, etc., and they'll ground on it immediately.
- **ChromaDB + Gemini embeddings** are used when available; both fall back automatically (TF-IDF search, rule-based narrative) so the platform is fully usable offline/without an API key.

## Deploy to Streamlit Community Cloud

1. **Push to GitHub.** Unzip this project, `git init`, commit everything, and push to a new GitHub repo. `.gitignore` already excludes secrets and generated files — `.streamlit/config.toml` (theme) is committed, `.streamlit/secrets.toml` is not.
2. **Create the app.** Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → pick your repo/branch → set **Main file path** to `app.py` → Deploy.
3. **Add your Gemini key.** In the app's **Settings → Secrets** (in the Streamlit Cloud dashboard, not the in-app Settings page), paste:
   ```toml
   GEMINI_API_KEY = "your-real-key-here"
   ```
   The app checks `st.secrets` first (see `utils/config_manager.py`), so this is picked up automatically — no code change needed, and the in-app key-entry field on Strategy Configuration will show "Connected" and become read-only once this is set.
4. **Dependencies.** `requirements.txt` is intentionally slim (no `chromadb`) so the first cloud build succeeds reliably — `chromadb` pulls in `onnxruntime`/`hnswlib`, which sometimes fail to build on Cloud's default image. The app auto-falls-back to a TF-IDF search index with zero code changes if `chromadb` isn't installed. If you want real ChromaDB + Gemini-embedding search on Cloud, add `requirements-optional.txt`'s line into `requirements.txt` and redeploy; if the build fails, remove it again — you lose nothing since the fallback is fully functional.

### Cloud limitations to know about

Streamlit Community Cloud's filesystem is **ephemeral** — it resets on every redeploy, dependency change, or periodic reboot after inactivity. This affects:
- **Uploaded resources** (`knowledge/`, `config/resources.json`) — persist during the app's uptime, but are wiped on redeploy. For a case-competition demo this is fine (re-upload takes seconds); for a real production deployment, swap `utils/file_utils.py` and `utils/config_manager.py` to write to an external store (S3, a database, or Google Drive) instead of local disk.
- **The vector index** (`vector_db/chroma_store/` or the TF-IDF fallback) — same story; rebuilt automatically the next time you add/re-add resources.
- **The Cardiac dataset** (`data/cardiac_dataset.xlsx`) is committed to the repo, so it always reloads correctly regardless of reboots.
- **Local secrets file** (`config/secrets.local.json`) — don't rely on this on Cloud; use the Secrets manager (step 3 above) instead, which is exactly what it's for.

## Extending it

- New agent: add `agents/<name>_agent.py` with a `run(state)` function, then add one line to `_NODE_ORDER` in `agents/pipeline.py`.
- New resource category: add a rule to `utils/category_classifier.py` and a folder under `knowledge/`.
- New report section: edit `utils/report_builder.py`.
