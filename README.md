# Autonomous Hiring Agent

A fully autonomous hiring system built in Python. Six connected components that run 24/7 without human intervention.
Recently refactored to support a multi-agent orchestration architecture using **LangGraph** and exposed as an **MCP Server**.

---

## Quick Start

```bash
# 1. Clone and install
git clone <repo>
cd hiring_agent
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env with your credentials (see below)

# 3. Run the demo (no credentials needed)
python main.py demo

# 4. Score candidates from a CSV (no Internshala access needed)
python main.py score candidates.csv

# 5. Full run (requires all credentials)
python main.py run

# 6. Run MCP Server (integration with AI assistants)
fastmcp run src/agents/mcp_server.py
# Or use stdio: python -m src.agents.mcp_server
```

---

## .env Configuration

```env
# Internshala
INTERNSHALA_EMAIL=your@email.com
INTERNSHALA_PASSWORD=yourpassword
INTERNSHALA_JOB_ID=1234567          # from the URL: /employer/applications/1234567

# LLM (for contextual email responses and analysis)
OPENAI_API_KEY=sk-...               # or use ANTHROPIC_API_KEY
LLM_MODEL=gpt-4o-mini               # cheap + fast

# GitHub (for profile quality checks — optional but recommended)
GITHUB_TOKEN=ghp_...                # increases API rate limit from 60 to 5000 req/hr

# Gmail (for email outreach — requires OAuth setup)
GMAIL_CREDENTIALS_JSON=credentials.json
GMAIL_SENDER_ADDRESS=hiring@yourcompany.com

# Company info
COMPANY_NAME=AcmeCorp
ROLE_NAME=Software Engineer Intern
```

---

## Multi-Agent Architecture (LangGraph)

The system is now powered by **LangGraph** which maps the entire workflow as a state machine. It splits the workflow into clear states and nodes:

```
┌─────────────────────────────────────────────────────────────────┐
│                    LANGGRAPH INGESTION PHASE                    │
│                                                                 │
│  [Ingest Node]     [Score Node]         [Outreach Node]         │
│  Internshala  ───► Score & Rank    ───► Send Round 1 emails     │
│  extraction        (0-100 score)        to Fast-Track +         │
│  1140 applicants   tier labels          Standard tiers          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 2 (24/7 loop)                          │
│                                                                 │
│  Every 3 min: Poll Gmail for new replies                        │
│       ↓                                                         │
│  [ANTICHEAT] check timing + AI similarity + phrase match        │
│       ↓ (if 3 strikes → eliminate, no response)                 │
│  [ENGAGEMENT] LLM generates contextual reply → send             │
│       ↓                                                         │
│  Every 10 new candidates:                                       │
│  [LEARNING] analyze patterns → update AI phrase list            │
│             → calibrate score weights → update KB               │
│       ↓                                                         │
│  Every 50 new candidates:                                       │
│  [ANTICHEAT] cross-candidate plagiarism check (O(n²))           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

The system also implements an **Model Context Protocol (MCP)** server, making it possible to call scoring, ingestion, or data-retrieval capabilities via AI Assistant clients (like Claude).

---

## CLI Commands

| Command | Description |
|---|---|
| `python main.py demo` | Full pipeline demo with synthetic data (no credentials) |
| `python main.py ingest` | Extract from Internshala + score + send Round 1 emails |
| `python main.py loop` | Start the continuous 24/7 inbox polling loop |
| `python main.py run` | Ingest + loop (full pipeline) |
| `python main.py score candidates.csv` | Score from a local CSV file |
| `python main.py stats` | Dashboard: tier counts, cheat stats, top 5 |
| `python main.py profile <id>` | Full candidate profile + history |
| `python main.py query "which candidates show original thinking?"` | Query KB |
| `python main.py anticheat` | Run cross-candidate plagiarism check now |

---

## Internshala Access — What Works and What Doesn't

| Approach | Result |
|---|---|
| Vanilla Playwright headless | ❌ reCAPTCHA Enterprise blocks it. 403 after POST. |
| Selenium + headless Chrome | ❌ Same — headless fingerprint detected. |
| undetected-chromedriver (headful) | ✅ Works ~70% of the time. reCAPTCHA scores it ~0.7. |
| Reuse Chrome profile dir | ✅ Best approach — inherits existing session, skips login entirely. |
| Copy cookies from browser | ⚠️ Works on same IP only. Internshala binds session to IP. |
| Browser extension cookie dump | ⚠️ httpOnly cookies blocked by extension sandbox. |

**Recommended**: Run `python -c "from src.components.access import dump_cookies; dump_cookies()"` once on your machine to do a manual login and save cookies. The agent reuses these.

---

## Scoring Algorithm

| Component | Weight | What it measures |
|---|---|---|
| Technical Skills | 30% | Skills matched from text (Python, Docker, etc.) |
| Answer Quality | 25% | Ownership language, specificity, AI phrase count |
| GitHub Quality | 15% | Account age, non-empty repos, recent commits, stars |
| Experience | 10% | Internships, projects, open source, hackathons |
| Hunger Signals | 10% | Self-taught evidence, failure narrative, company research |
| Communication | 10% | Structure, mixed language (authentic), sentence clarity |

**Penalties**: Empty GitHub (-5), Brand-new GitHub (-8), 3+ AI phrases (-6+)

**Tiers**: Fast-Track (75+), Standard (55+), Review (35+), Reject (<35)

---

## Anti-Cheat System

1. **AI Similarity** — Embeds candidate answer + fresh LLM answer → cosine similarity. Threshold: 80%.
2. **Cross-candidate** — Pairwise cosine similarity across all answers. Flags copy rings (3+ members).
3. **Timing** — Under 2 minutes for 100+ word polished answer → suspicious.
4. **Phrase fingerprinting** — 20+ known ChatGPT/Claude tell-tale phrases.
5. **Strike system** — 3 strikes = auto-eliminated, no further contact.

---

## 24/7 Deployment

```bash
# On your Ubuntu server:
sudo cp hiring_agent.service /etc/systemd/system/
sudo systemctl enable --now hiring_agent
sudo journalctl -u hiring_agent -f
```

The service runs the new MCP Server. On start, it can expose the core ingestion and polling functions over Standard I/O to be supervised by an agentic orchestration system or operate continuously like a daemon. All state persists in SQLite.
