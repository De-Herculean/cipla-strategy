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

- **Website "Refresh"** now does a real live HTTP fetch (see below) — this was previously a placeholder that just bumped a version number; it isn't anymore.
- **Disease / Innovation / Policy / Macro / Competition / Market agents** now ship with a pre-loaded Starter Resource Pack (see below) so they're never running on zero evidence — but it's still a starting point, not a substitute for licensed WHO/IQVIA/NPPA feeds for a real production deployment.
- **ChromaDB + Gemini embeddings** are used when available; both fall back automatically (TF-IDF search, rule-based narrative) so the platform is fully usable offline/without an API key.

## What's new: deeper AI Analysis, trend-driven scenarios, and rate-limit relief

**AI Analysis page now shows:**
- Raw **Market Size, 2yr CAGR, Cipla Value Share** alongside the normalized 0-100 scores (not just the abstracted score).
- **Cipla Company Growth** — Cipla's own 2yr CAGR *within* each space, distinct from the market's overall growth, plus the **gap** between them (is Cipla gaining or losing relative share?). Shown as a diagnostic, deliberately **not** folded into the weighted score — see the in-page explanation for why (short version: it would double-count with Right-to-Win, which already reflects current share level).
- **"Why These Opportunities" rationale** — a rule-based (no LLM required) plain-language paragraph per top-ranked space, citing the actual numbers (market size, growth vs. IPM benchmark, Cipla's share and momentum, HHI/leading competitor, risk) and naming the specific trade-off(s) at play.
- **Competitor Breakdown** — per opportunity space, a Market Share / Company Growth / Brand Strength / Competitor Threat table across the top competing companies (Brand Strength blends brand-portfolio breadth with share; Competitor Threat blends share (60%) with growth momentum (40%)).

**Scenario Simulator now includes an AI-Suggested Scenario:**
Instead of only manual sliders, click **"Generate AI-Suggested Scenario from Recent Trends"** — this looks at real signals already in your dataset (year-over-year MAT growth acceleration/deceleration, recent price-to-retailer movement) and proposes a starting scenario with the reasoning shown for every value. It's honest about its limits: three of the seven assumptions (Patent Expiry, Government Incentives, Doctor Adoption) have no internal data proxy at all, and it says so explicitly rather than inventing a confident-looking number. You can then compare **Baseline vs. Your Custom Scenario vs. AI-Suggested Scenario** side by side, including a table of where your manual judgment and the data-driven suggestion actually disagree.

## AI Provider & rate-limit management

Two independent controls, both in **Strategy Configuration**, address the free-tier rate-limit problem directly:

1. **AI Agent Mode** — the pipeline can fire up to 9 LLM calls per run (one per specialist agent, plus final synthesis). Default is now **"Final Synthesis Only"**: specialist agents (Market, Competition, Disease, etc.) run on rule-based summaries grounded in real dataset stats + retrieved Knowledge Base context, and only the final executive narrative spends an LLM call. This alone cuts API usage by ~90%.
2. **AI Provider** — choose between:
   - **Google Gemini** (2.5 Flash) — free tier is roughly 10-15 requests/minute as of mid-2026 (Google has reduced free-tier limits a few times over the past year; check [ai.google.dev](https://ai.google.dev) for current numbers).
   - **Groq** (Llama 3.1 8B Instant) — genuinely free, no credit card, no billing ever, with a free tier around 30 requests/minute (roughly 2-3x Gemini's) and 14,400 requests/day, though a tighter per-minute token budget. Get a key at [console.groq.com/keys](https://console.groq.com/keys). This is the better fit if you're hitting Gemini rate limits and don't want to add billing anywhere.
   - **None** — fully rule-based, zero API calls, works with no key at all.

Both `utils/gemini_client.py` and `utils/groq_client.py` retry with exponential backoff (1s/2s/4s) specifically on 429/rate-limit errors before falling back to the rule-based summary, so a transient rate-limit hit doesn't silently produce a worse answer than necessary.

## Starter Resource Pack (pre-fetched external intelligence)

The app ships with **7 pre-researched, properly-sourced Markdown briefs**
covering exactly the external-intelligence categories the case brief calls
out — so Disease/Innovation/Pricing/Policy/Macro/Competition/Market agents
aren't running on zero evidence the moment you open the app:

| Brief | Category | Covers |
|---|---|---|
| CVD Burden in India | Disease Intelligence | Hypertension/IHD/dyslipidemia prevalence trends, urban vs rural gaps |
| NPPA/DPCO Pricing Environment | Pricing Intelligence | Ceiling-price mechanics, historical cardiac/anti-diabetic price actions |
| Ayushman Bharat & PLI Schemes | Policy Intelligence | PM-JAY national rollout, pharma PLI/Bulk Drug Park progress |
| Macro Demand Drivers | Macro Intelligence | Ageing, urbanisation, PM2.5 pollution, GDP growth |
| CDSCO / FDC Regulatory Pipeline | Innovation Intelligence | Fixed-dose-combination approval landscape |
| Cipla Competitive Position FY26 | Competition Intelligence | Cipla FY26 results, Dytor cardiac brand, manufacturing standing |
| IPM Growth Context | Market Intelligence | Benchmark growth rate to judge opportunity-space CAGR against |

**This loads automatically the first time the app runs** (tracked via
`app_settings["starter_pack_loaded"]`) — no clicks needed. You can also
reload/re-check it manually anytime from the **Resource Manager** page (it's
idempotent — re-running skips anything already registered by name). Every
brief ends with a "Sources" section naming the original publisher, and an
explicit note that it's a *starter* resource meant to be supplemented or
replaced with live/licensed feeds for production use — these are honest
research summaries, not a substitute for WHO/IQVIA/NPPA direct data feeds.

## Real live resource fetching

The **Refresh** button (per-resource or "Refresh All Resources") now does a
genuine HTTP fetch — not a placeholder version bump. For `Website`,
`Government Website`, `News Feed`, and `API` type resources with a URL:
- `utils/web_fetcher.py` does a real `requests.get`, strips
  script/style/nav noise with BeautifulSoup, and returns clean text (or
  extracts text directly if the URL serves a PDF).
- The result is stored as a new version (old versions are kept, never
  overwritten), rechunked, and re-embedded into the vector store.
- Fetch failures (bad URL, timeout, JS-rendered page with no static text)
  are caught and shown clearly rather than silently failing.

This also runs at add-time: adding a Website/Government Website/News
Feed/API resource with a URL (and no file upload) fetches it immediately by
default — uncheck "Fetch URL content now" to just register the URL as a
reference without fetching yet.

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
