"""
components/integration.py — Component 6: The Orchestrator

This is the brain that connects all 5 components into one continuous loop.

Data flow:
  [ACCESS] → raw applicant dicts
      ↓
  [DB] upsert_candidate
      ↓
  [INTELLIGENCE] score_all_candidates
      ↓
  [ENGAGEMENT] send_initial_outreach (Fast-Track + Standard tiers)
      ↓  (every 3 minutes, forever)
  [ENGAGEMENT] poll inbox → receive replies
      ↓
  [ANTICHEAT] check_response (per reply)
      ↓
  [ENGAGEMENT] generate + send contextual follow-up
      ↓  (every 10 candidates)
  [LEARNING] run_analysis → update KB + recalibrate
      ↓
  [ANTICHEAT] run_cross_candidate_check (every 50 candidates)
      ↓
  (loop continues 24/7)

Error handling philosophy:
  - Every component is wrapped in try/except — one broken component can't crash the loop
  - Failed emails are retried 3 times with exponential backoff
  - DB is WAL mode — survives hard reboots without corruption
  - State is entirely in SQLite + JSON files — no in-memory state that's lost on restart
  - Idempotent upserts — re-running extraction doesn't create duplicates
"""

import time
import json
import signal
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import traceback

# ── Logging setup (rich formatting + file rotation) ───────────────────────────
try:
    from loguru import logger
    logger.add(
        "logs/hiring_agent_{time}.log",
        rotation="50 MB",
        retention="30 days",
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )
except ImportError:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("hiring_agent.log"),
        ]
    )
    logger = logging.getLogger(__name__)

Path("logs").mkdir(exist_ok=True)

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ═══════════════════════════════════════════════════════════════════════════════
#  Retry decorator
# ═══════════════════════════════════════════════════════════════════════════════

def with_retry(fn, retries: int = 3, delay: float = 5.0, label: str = ""):
    """Call fn() with exponential backoff. Returns result or None on all failures."""
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            wait = delay * (2 ** (attempt - 1))
            logger.warning(f"[{label}] Attempt {attempt}/{retries} failed: {e}. Retrying in {wait:.0f}s…")
            if attempt < retries:
                time.sleep(wait)
    logger.error(f"[{label}] All {retries} attempts failed.")
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 1: Initial Ingestion (run once per job post)
# ═══════════════════════════════════════════════════════════════════════════════

def phase1_ingest():
    """
    ACCESS → DB → INTELLIGENCE → ENGAGEMENT (initial outreach)
    Run this once when a new batch of applications arrives.
    Safe to re-run — upsert_candidate handles duplicates.
    """
    from src.database.db import upsert_candidate, init_db
    from src.components.access import run_extraction
    from src.components.intelligence import score_all_candidates, export_ranked_csv
    from src.components.engagement import send_initial_outreach

    logger.info("═══ PHASE 1: INGESTION ═══")

    # ── 1. Init database ───────────────────────────────────────────────────────
    init_db()

    # ── 2. Extract applicants ──────────────────────────────────────────────────
    logger.info("[PHASE1] Extracting applicants from Internshala…")
    applicants = with_retry(
        lambda: run_extraction(config.INTERNSHALA_EMAIL, config.INTERNSHALA_PASSWORD, config.INTERNSHALA_JOB_ID),
        retries=3, delay=10, label="ACCESS"
    )

    if not applicants:
        logger.error("[PHASE1] No applicants extracted — aborting phase 1.")
        return

    logger.info(f"[PHASE1] Extracted {len(applicants)} applicants.")

    # ── 3. Upsert into DB ──────────────────────────────────────────────────────
    for a in applicants:
        try:
            upsert_candidate(a)
        except Exception as e:
            logger.error(f"[PHASE1] DB upsert failed for {a.get('id')}: {e}")

    # ── 4. Score all candidates ────────────────────────────────────────────────
    logger.info("[PHASE1] Scoring all candidates…")
    scored = with_retry(
        lambda: score_all_candidates(applicants),
        retries=2, delay=5, label="INTELLIGENCE"
    )

    if scored:
        export_ranked_csv(scored)
        tiers = {}
        for c in scored:
            tiers[c.get("tier", "?")] = tiers.get(c.get("tier", "?"), 0) + 1
        logger.info(f"[PHASE1] Scoring complete. Tiers: {tiers}")

    # ── 5. Send Round 1 emails to Fast-Track + Standard ───────────────────────
    logger.info("[PHASE1] Sending Round 1 outreach…")
    with_retry(
        lambda: send_initial_outreach(scored or applicants, tiers=["Fast-Track", "Standard"]),
        retries=2, delay=10, label="ENGAGEMENT"
    )

    logger.info("═══ PHASE 1 COMPLETE ═══")


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 2: The Continuous Loop (runs 24/7)
# ═══════════════════════════════════════════════════════════════════════════════

def phase2_loop():
    """
    The continuous event loop. Runs until SIGTERM/SIGINT.
    - Every 3 min: poll inbox and respond to candidate replies
    - Every 50 new candidates: run cross-candidate plagiarism check
    - Every N new candidates (default 10): run learning analysis
    - Every 6 hours: re-score any candidates with updated GitHub activity
    """
    from src.components.engagement import InboxPoller
    from src.components.anticheat import AntiCheatEngine
    from src.components.learning import run_if_needed

    logger.info("═══ PHASE 2: CONTINUOUS LOOP STARTED ═══")

    poller     = InboxPoller()
    anticheat  = AntiCheatEngine()
    last_cross_check_n  = 0
    last_rescore_time   = time.time()
    RESCORE_INTERVAL    = 6 * 3600   # 6 hours

    while True:
        loop_start = time.time()

        # ── Inbox poll ─────────────────────────────────────────────────────────
        try:
            poller.poll_and_respond()
        except Exception as e:
            logger.error(f"[LOOP] Inbox poll error: {e}\n{traceback.format_exc()}")

        # ── Learning trigger ───────────────────────────────────────────────────
        try:
            report = run_if_needed()
            if report:
                logger.info(f"[LOOP] Learning completed: {report.get('narrative', '')[:120]}")
        except Exception as e:
            logger.error(f"[LOOP] Learning error: {e}")

        # ── Cross-candidate check (every 50 new candidates) ────────────────────
        try:
            from src.database.db import count_candidates
            n = count_candidates()
            if n - last_cross_check_n >= 50:
                rings_found = anticheat.run_cross_candidate_check()
                last_cross_check_n = n
                logger.info(f"[LOOP] Cross-candidate check: {rings_found} copy rings.")
        except Exception as e:
            logger.error(f"[LOOP] Cross-check error: {e}")

        # ── Re-score every 6 hours (GitHub stats may have changed) ────────────
        if time.time() - last_rescore_time > RESCORE_INTERVAL:
            try:
                _rescore_fast_track()
                last_rescore_time = time.time()
            except Exception as e:
                logger.error(f"[LOOP] Re-score error: {e}")

        # ── Sleep until next poll interval ─────────────────────────────────────
        elapsed = time.time() - loop_start
        sleep_s = max(0, config.GMAIL_POLL_INTERVAL_S - elapsed)
        logger.debug(f"[LOOP] Cycle done in {elapsed:.1f}s. Sleeping {sleep_s:.0f}s…")
        time.sleep(sleep_s)


def _rescore_fast_track():
    """Re-score Fast-Track candidates (GitHub may have more commits since initial score)."""
    from src.database.db import get_candidates_by_tier
    from src.components.intelligence import CandidateScorer, update_candidate_score

    scorer = CandidateScorer()
    ft = get_candidates_by_tier("Fast-Track")
    logger.info(f"[LOOP] Re-scoring {len(ft)} Fast-Track candidates…")
    for c in ft:
        try:
            total, tier, breakdown = scorer.score(c)
            from src.database.db import update_candidate_score
            update_candidate_score(c["id"], total, tier, breakdown)
        except Exception as e:
            logger.debug(f"[LOOP] Re-score skip {c['id']}: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Error recovery — what happens when things go wrong
# ═══════════════════════════════════════════════════════════════════════════════

class ErrorRecovery:
    """Handles failure scenarios gracefully."""

    @staticmethod
    def handle_gmail_outage():
        """Gmail unavailable — queue emails in DB for retry."""
        logger.warning("[RECOVERY] Gmail appears down. Emails will be queued and retried.")
        # The InboxPoller will raise on next poll — the loop catches it and continues.
        # When Gmail comes back up, the next successful poll handles the queue.

    @staticmethod
    def handle_email_bounce(candidate_id: str, email: str):
        """Mark candidate as unreachable."""
        from src.database.db import get_conn
        with get_conn() as conn:
            conn.execute(
                "UPDATE candidates SET conversation_status='closed', notes=? WHERE id=?",
                (f"Email bounced: {email}", candidate_id)
            )
        logger.warning(f"[RECOVERY] Candidate {candidate_id} — email bounced ({email}). Marked closed.")

    @staticmethod
    def handle_unknown_data_format(raw: dict):
        """Scoring algorithm encounters unrecognized field format."""
        logger.warning(f"[RECOVERY] Unknown data format: {list(raw.keys())}. Storing raw, skipping score.")
        # We still upsert the candidate with score=0 so they're not lost.
        # Manual review label is added.
        from src.database.db import upsert_candidate
        raw["tier"]  = "Review"
        raw["notes"] = "Unknown data format — needs manual review"
        upsert_candidate(raw)


# ═══════════════════════════════════════════════════════════════════════════════
#  Unified Candidate Profile (cross-channel view)
# ═══════════════════════════════════════════════════════════════════════════════

def get_candidate_profile(candidate_id: str) -> dict:
    """
    Returns a complete view of a candidate across all touchpoints.
    Includes: scores, conversation history, cheat flags, learning insights.
    """
    from src.database.db import get_candidate, get_conversation, get_conn
    import json

    candidate = get_candidate(candidate_id)
    if not candidate:
        return {"error": "not_found"}

    emails = get_conversation(candidate_id)

    with get_conn() as conn:
        cheat_events = conn.execute(
            "SELECT * FROM cheat_events WHERE candidate_id=? ORDER BY created_at",
            (candidate_id,)
        ).fetchall()

    return {
        "candidate":       candidate,
        "email_history":   emails,
        "cheat_events":    [dict(e) for e in cheat_events],
        "score_breakdown": json.loads(candidate.get("score_breakdown") or "{}"),
        "summary": (
            f"{candidate.get('name')} | Score: {candidate.get('total_score', 0):.1f} | "
            f"Tier: {candidate.get('tier')} | Round: {candidate.get('current_round', 0)} | "
            f"Strikes: {candidate.get('strikes', 0)} | "
            f"Status: {candidate.get('conversation_status', 'new')}"
        )
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Dashboard stats (for a simple monitoring endpoint)
# ═══════════════════════════════════════════════════════════════════════════════

def get_dashboard_stats() -> dict:
    from src.database.db import get_all_candidates, get_conn
    candidates = get_all_candidates()

    tiers = {}
    statuses = {}
    for c in candidates:
        tiers[c.get("tier", "?")] = tiers.get(c.get("tier", "?"), 0) + 1
        statuses[c.get("conversation_status", "?")] = statuses.get(c.get("conversation_status", "?"), 0) + 1

    with get_conn() as conn:
        cheat_count = conn.execute("SELECT COUNT(DISTINCT candidate_id) FROM cheat_events").fetchone()[0]
        eliminated  = conn.execute("SELECT COUNT(*) FROM candidates WHERE eliminated=1").fetchone()[0]

    return {
        "total_candidates":      len(candidates),
        "tier_distribution":     tiers,
        "status_distribution":   statuses,
        "candidates_with_cheats": cheat_count,
        "eliminated":            eliminated,
        "top_5":                 [
            {"name": c["name"], "score": c["total_score"], "tier": c["tier"]}
            for c in candidates[:5]
        ],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
