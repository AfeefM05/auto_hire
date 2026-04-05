"""
config.py — Central configuration for the Autonomous Hiring Agent.
Copy this file's variables into a .env file, never commit secrets to git.
"""

import os
from dotenv import load_dotenv
from dataclasses import dataclass, field
from typing import Optional

load_dotenv()

# ── Internshala credentials ────────────────────────────────────────────────────
INTERNSHALA_EMAIL    = os.getenv("INTERNSHALA_EMAIL", "your@email.com")
INTERNSHALA_PASSWORD = os.getenv("INTERNSHALA_PASSWORD", "yourpassword")
INTERNSHALA_JOB_ID   = os.getenv("INTERNSHALA_JOB_ID", "1234567")   # job/internship ID from URL

# ── LLM ───────────────────────────────────────────────────────────────────────
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL        = os.getenv("LLM_MODEL", "gpt-4o-mini")          # cheap + fast for prototyping

# ── GitHub (for profile quality checks) ───────────────────────────────────────
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

# ── Gmail OAuth ───────────────────────────────────────────────────────────────
GMAIL_CREDENTIALS_JSON = os.getenv("GMAIL_CREDENTIALS_JSON", "credentials.json")
GMAIL_TOKEN_JSON       = os.getenv("GMAIL_TOKEN_JSON", "token.json")
GMAIL_SENDER_ADDRESS   = os.getenv("GMAIL_SENDER_ADDRESS", "recruiter@yourcompany.com")
GMAIL_POLL_INTERVAL_S  = int(os.getenv("GMAIL_POLL_INTERVAL_S", "180"))   # 3 min

# ── Database ──────────────────────────────────────────────────────────────────
DB_PATH = os.getenv("DB_PATH", "hiring_agent.db")

# ── Scoring weights (must sum to 1.0) ─────────────────────────────────────────
@dataclass
class ScoringWeights:
    technical_skills:  float = 0.30
    answer_quality:    float = 0.25
    github_quality:    float = 0.15
    experience:        float = 0.10
    hunger_signals:    float = 0.10
    communication:     float = 0.10

WEIGHTS = ScoringWeights()

# ── Tier thresholds (0-100) ────────────────────────────────────────────────────
TIER_FAST_TRACK = 75
TIER_STANDARD   = 55
TIER_REVIEW     = 35
# Below 35 → Reject

# ── Anti-cheat thresholds ─────────────────────────────────────────────────────
AI_SIMILARITY_THRESHOLD        = 0.80   # cosine similarity vs fresh LLM output
CROSS_CANDIDATE_THRESHOLD      = 0.60   # similarity between two candidates
SUSPICIOUS_RESPONSE_TIME_SECS  = 120    # < 2 min for a 3-para answer is a red flag
STRIKES_TO_ELIMINATE           = 3

# ── Self-learning ─────────────────────────────────────────────────────────────
LEARNING_TRIGGER_EVERY_N       = 10    # analyse patterns every N new candidates
KNOWLEDGE_BASE_PATH            = "knowledge_base.json"

# ── Engagement email templates ─────────────────────────────────────────────────
COMPANY_NAME      = os.getenv("COMPANY_NAME", "AcmeCorp")
ROLE_NAME         = os.getenv("ROLE_NAME", "Software Engineer Intern")
ROUND1_QUESTION   = """
We're building a hiring agent that can autonomously find, evaluate, and engage
with candidates on platforms like Internshala — which have no public API.

In 300–500 words, describe your approach to the hardest technical problem you
have personally solved. Don't give me a success story — tell me about something
that broke, what you tried, and what you finally did.
"""
