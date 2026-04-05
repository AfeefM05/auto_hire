"""
main.py — Entry point for the Autonomous Hiring Agent

Usage:
    python main.py ingest          # Run Phase 1: extract, score, send Round 1 emails
    python main.py loop            # Run Phase 2: continuous 24/7 inbox polling loop
    python main.py run             # Run both phases sequentially (ingest then loop)
    python main.py demo            # Offline demo with synthetic data (no credentials needed)
    python main.py stats           # Print dashboard stats
    python main.py profile <id>    # Show full candidate profile
    python main.py query "<q>"     # Query the knowledge base
    python main.py anticheat       # Run cross-candidate plagiarism check
    python main.py score <csv>     # Score candidates from a local CSV file
"""

import sys
import json
import signal
import argparse
from pathlib import Path

# ── Graceful shutdown ──────────────────────────────────────────────────────────
_shutdown = False

def _signal_handler(sig, frame):
    global _shutdown
    print("\n[MAIN] Shutdown signal received. Finishing current task…")
    _shutdown = True

signal.signal(signal.SIGINT,  _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ═══════════════════════════════════════════════════════════════════════════════
#  Demo mode — works without any credentials
# ═══════════════════════════════════════════════════════════════════════════════

DEMO_CANDIDATES = [
    {
        "id": "demo_001",
        "name": "Priya Sharma",
        "email": "priya@example.com",
        "github_url": "https://github.com/priyasharma-dev",
        "raw_answers": json.dumps({
            "Describe a hard technical problem you solved":
            "I built a rate limiter for our college project API using Redis sorted sets. "
            "It kept breaking under concurrent load because we didn't account for race conditions "
            "in the token bucket reset. I spent three days debugging — first tried a Lua script "
            "for atomicity, then switched to Redis transactions (MULTI/EXEC), which finally worked. "
            "The key lesson: distributed systems always have edge cases you don't see in local testing."
        }),
        "applied_at": "2025-04-01",
        "platform": "demo",
    },
    {
        "id": "demo_002",
        "name": "Rahul Singh",
        "email": "rahul@example.com",
        "github_url": "",
        "raw_answers": json.dumps({
            "Describe a hard technical problem you solved":
            "Certainly! In today's rapidly evolving landscape of software development, "
            "I have had the opportunity to leverage cutting-edge technologies to build "
            "robust solutions. I would be happy to share a comprehensive overview of my "
            "experience with machine learning and AI. There are several key aspects to consider "
            "when designing scalable systems, and it is important to note that best practices "
            "require careful consideration of all factors."
        }),
        "applied_at": "2025-04-01",
        "platform": "demo",
    },
    {
        "id": "demo_003",
        "name": "Ananya Krishnan",
        "email": "ananya@example.com",
        "github_url": "https://github.com/ananya-k",
        "raw_answers": json.dumps({
            "Describe a hard technical problem you solved":
            "I wrote a browser extension that auto-fills job applications. Simple idea but "
            "the hard part was dealing with dynamically loaded forms — React SPAs that render "
            "fields after a setTimeout. I tried MutationObserver first (worked 80% of the time) "
            "then added a polling fallback for sites that broke mutations. Still not perfect — "
            "Internshala's reCAPTCHA blocks my extension on the login page. Mera next step hai "
            "ki undetected-chromedriver try karun lekin headless mode pe CAPTCHA zyada strict hai."
        }),
        "applied_at": "2025-04-01",
        "platform": "demo",
    },
    {
        "id": "demo_004",
        "name": "Karan Mehta",
        "email": "karan@example.com",
        "github_url": "https://github.com/karan-codes",
        "raw_answers": json.dumps({
            "Describe a hard technical problem you solved":
            "I am very interested in this opportunity. I am a quick learner and team player. "
            "I am passionate about technology and eager to contribute to your organization. "
            "Please find my resume attached. I look forward to hearing from you."
        }),
        "applied_at": "2025-04-01",
        "platform": "demo",
    },
    {
        "id": "demo_005",
        "name": "Divya Nair",
        "email": "divya@example.com",
        "github_url": "https://github.com/divya-builds",
        "raw_answers": json.dumps({
            "Describe a hard technical problem you solved":
            "Deployed a FastAPI service on GCP Cloud Run that kept timing out under load. "
            "Problem: each request was making a synchronous call to a Postgres DB with no "
            "connection pooling — 100 concurrent users meant 100 open connections, which "
            "exceeded Cloud SQL's default limit. I fixed it by adding asyncpg + SQLAlchemy "
            "async engine with pool_size=10. Went from 40% error rate to 0.2%. "
            "Also wrote a load test with Locust to verify — lesson learned: always test with "
            "realistic concurrency before calling something 'production ready'."
        }),
        "applied_at": "2025-04-01",
        "platform": "demo",
    },
]


def run_demo():
    """Full pipeline demo using synthetic candidates. No API keys needed for scoring."""
    print("\n" + "="*60)
    print("  AUTONOMOUS HIRING AGENT — DEMO MODE")
    print("="*60)

    from src.database.db import init_db, upsert_candidate
    from src.components.intelligence import score_all_candidates, export_ranked_csv
    from src.components.anticheat import compare_texts, check_ai_phrases, check_timing

    # Init DB
    init_db()

    # Upsert demo candidates
    for c in DEMO_CANDIDATES:
        upsert_candidate(c)
    print(f"\n✓ Inserted {len(DEMO_CANDIDATES)} demo candidates into DB\n")

    # Score
    print("── SCORING ──────────────────────────────────────────────")
    scored = score_all_candidates(DEMO_CANDIDATES)
    for i, c in enumerate(scored, 1):
        eliminated_marker = " [ELIMINATED]" if c.get("eliminated") else ""
        print(f"  #{i:2d}  {c['name']:<20} Score: {c['total_score']:5.1f}  Tier: {c['tier']}{eliminated_marker}")

    # Export
    csv_path = export_ranked_csv(scored, "demo_ranked.csv")
    print(f"\n✓ Ranked CSV exported → {csv_path}")

    # Anti-cheat demo
    print("\n── ANTI-CHEAT DEMO ──────────────────────────────────────")
    ai_candidate = DEMO_CANDIDATES[1]  # Rahul — obvious AI text
    answers = json.loads(ai_candidate["raw_answers"])
    text = list(answers.values())[0]

    hit_count, matched = check_ai_phrases(text)
    print(f"\nCandidate: {ai_candidate['name']}")
    print(f"  AI phrase hits: {hit_count} → {matched[:5]}")

    is_suspicious, timing_detail = check_timing(45, text)
    print(f"  Timing check (45s response): suspicious={is_suspicious}")

    # Compare two candidates' answers
    text_a = list(json.loads(DEMO_CANDIDATES[0]["raw_answers"]).values())[0]
    text_b = list(json.loads(DEMO_CANDIDATES[1]["raw_answers"]).values())[0]
    print(f"\n── SIMILARITY: {DEMO_CANDIDATES[0]['name']} vs {DEMO_CANDIDATES[1]['name']} ──")
    try:
        result = compare_texts(text_a, text_b)
        print(f"  Verdict: {result['verdict']}")
    except Exception as e:
        print(f"  (Similarity check requires sentence-transformers or OpenAI key: {e})")

    # Knowledge base query demo
    print("\n── KNOWLEDGE BASE ───────────────────────────────────────")
    from src.components.learning import run_if_needed
    # Manually trigger learning
    from src.components.learning import LearningEngine
    engine = LearningEngine()
    report = engine.run_analysis()
    print(f"  Narrative: {report.get('narrative', 'N/A')}")
    print(f"  Approach frequency: {report.get('approach_frequency', {}).get('percentages', {})}")

    # Dashboard
    print("\n── DASHBOARD ─────────────────────────────────────────────")
    from src.components.integration import get_dashboard_stats
    stats = get_dashboard_stats()
    print(json.dumps(stats, indent=2))

    print("\n" + "="*60)
    print("  Demo complete! See demo_ranked.csv for full output.")
    print("  Next: add your .env credentials and run: python main.py run")
    print("="*60 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  Score from CSV (no Internshala access needed)
# ═══════════════════════════════════════════════════════════════════════════════

def score_from_csv(csv_path: str):
    """
    Score candidates from a local CSV or Excel file.
    Expected columns: id, name, email, github_url, answer_1, answer_2, ...
    """
    import pandas as pd
    from src.database.db import init_db, upsert_candidate
    from src.components.intelligence import score_all_candidates, export_ranked_csv

    init_db()

    path = Path(csv_path)
    if path.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    print(f"[SCORE] Loaded {len(df)} rows from {csv_path}")
    print(f"[SCORE] Columns: {list(df.columns)}")

    # Auto-detect answer columns
    answer_cols = [c for c in df.columns if "answer" in c.lower() or "question" in c.lower() or "why" in c.lower()]

    candidates = []
    for _, row in df.iterrows():
        answers = {col: str(row.get(col, "")) for col in answer_cols if str(row.get(col, "")).strip()}
        c = {
            "id":         str(row.get("id", row.get("ID", f"row_{_}"))),
            "name":       str(row.get("name", row.get("Name", "Unknown"))),
            "email":      str(row.get("email", row.get("Email", ""))),
            "github_url": str(row.get("github_url", row.get("GitHub", ""))),
            "raw_answers": json.dumps(answers),
            "platform":   "csv_import",
        }
        upsert_candidate(c)
        candidates.append(c)

    scored = score_all_candidates(candidates)
    out = export_ranked_csv(scored, f"ranked_{path.stem}.csv")
    print(f"[SCORE] Done! Output → {out}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Autonomous Hiring Agent")
    parser.add_argument("command", choices=[
        "ingest", "loop", "run", "demo", "stats", "profile", "query", "anticheat", "score"
    ])
    parser.add_argument("arg", nargs="?", help="candidate ID, query string, or CSV path")
    args = parser.parse_args()

    if args.command == "demo":
        run_demo()

    elif args.command == "ingest":
        from src.components.integration import phase1_ingest
        phase1_ingest()

    elif args.command == "loop":
        from src.components.integration import phase2_loop
        phase2_loop()

    elif args.command == "run":
        from src.components.integration import phase1_ingest, phase2_loop
        phase1_ingest()
        if not _shutdown:
            phase2_loop()

    elif args.command == "stats":
        from src.components.integration import get_dashboard_stats
        from src.database.db import init_db
        init_db()
        stats = get_dashboard_stats()
        print(json.dumps(stats, indent=2))

    elif args.command == "profile":
        if not args.arg:
            print("Usage: python main.py profile <candidate_id>")
            sys.exit(1)
        from src.components.integration import get_candidate_profile
        from src.database.db import init_db
        init_db()
        profile = get_candidate_profile(args.arg)
        print(json.dumps(profile, indent=2, default=str))

    elif args.command == "query":
        if not args.arg:
            print("Usage: python main.py query \"<natural language question>\"")
            sys.exit(1)
        from src.components.learning import query_knowledge_base
        answer = query_knowledge_base(args.arg)
        print(f"\nAnswer: {answer}\n")

    elif args.command == "anticheat":
        from src.database.db import init_db
        from src.components.anticheat import AntiCheatEngine
        init_db()
        engine = AntiCheatEngine()
        rings = engine.run_cross_candidate_check()
        print(f"Cross-candidate check complete. {rings} copy rings found.")

    elif args.command == "score":
        if not args.arg:
            print("Usage: python main.py score <path/to/candidates.csv>")
            sys.exit(1)
        score_from_csv(args.arg)


if __name__ == "__main__":
    main()
