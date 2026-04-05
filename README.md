# Autonomous Hiring Agent

A fully autonomous hiring system built in Python. Six connected components that run 24/7 without human intervention.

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

## Gmail OAuth Setup

1. Go to [Google Cloud Console](https://console.cloud.google.com)
2. Create a project → Enable Gmail API
3. Create OAuth 2.0 credentials → Desktop app → Download as `credentials.json`
4. Run `python main.py loop` — it will open a browser for one-time authorization
5. After auth, `token.json` is saved — no more browser pop-ups

---

## Component Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 1 (run once)                           │
│                                                                 │
│  [ACCESS]          [INTELLIGENCE]       [ENGAGEMENT]            │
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

**Recommended**: Run `python -c "from components.access import dump_cookies; dump_cookies()"` once on your machine to do a manual login and save cookies. The agent reuses these.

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

The service runs `ingest` on start, then `loop` forever. On restart, it reads all state from SQLite and resumes. No candidate falls through the cracks because:
- All emails are logged before sending
- All replies are logged before responding  
- The inbox poll always starts from "unread" — missed polls catch up automatically
- `upsert_candidate` is idempotent — re-runs don't create duplicates
