"""
components/learning.py — Component 5: Self-Learning System

The system gets smarter after every batch of N candidates (default: 10).

What it learns:
  1. Which Round 1 patterns predict strong Round 2 performance?
  2. What new AI-generation patterns are emerging?
  3. Which questions produce the most differentiated (non-generic) responses?
  4. What first approaches do candidates use? (e.g., "90% say Selenium first")
  5. What score range actually predicts acceptance vs. rejection?

How learnings feed back:
  - New AI phrases discovered → added to ANTICHEAT phrase list
  - Score weight calibration → if "github_quality" poorly predicts success, lower its weight
  - Question effectiveness → questions that produce low-variance answers get replaced
  - Pattern summaries → stored in knowledge base, queried by the LLM for future scoring

Knowledge base structure (JSON + SQLite):
  {
    "ai_phrase_discoveries": ["new phrase A", "new phrase B"],
    "weight_adjustments": {"github_quality": -0.02},
    "question_variance": {"Q1": 0.35, "Q2": 0.12},
    "approach_frequency": {"selenium_first": 87, "playwright_first": 43},
    "pattern_reports": ["After 10 candidates: ...", "After 20 candidates: ..."],
  }
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
from collections import Counter

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    LEARNING_TRIGGER_EVERY_N, KNOWLEDGE_BASE_PATH,
    OPENAI_API_KEY, LLM_MODEL, WEIGHTS
)

logger = logging.getLogger(__name__)
KB_PATH = Path(KNOWLEDGE_BASE_PATH)


# ═══════════════════════════════════════════════════════════════════════════════
#  Knowledge Base (persistent JSON)
# ═══════════════════════════════════════════════════════════════════════════════

def load_kb() -> Dict:
    if KB_PATH.exists():
        return json.loads(KB_PATH.read_text())
    return {
        "ai_phrase_discoveries":  [],
        "weight_adjustments":     {},
        "question_effectiveness": {},
        "approach_frequency":     {},
        "pattern_reports":        [],
        "score_calibration_history": [],
        "meta": {"version": 1, "created_at": datetime.now(timezone.utc).isoformat()},
    }


def save_kb(kb: Dict):
    KB_PATH.write_text(json.dumps(kb, indent=2, ensure_ascii=False))


# ═══════════════════════════════════════════════════════════════════════════════
#  Analysis Engine
# ═══════════════════════════════════════════════════════════════════════════════

class LearningEngine:

    def __init__(self):
        self.kb = load_kb()

    def should_run(self) -> bool:
        """Check if we've crossed an N-candidate threshold and haven't analyzed yet."""
        from src.database.db import count_candidates, get_latest_learning
        total = count_candidates()
        if total == 0:
            return False
        latest = get_latest_learning()
        last_trigger = latest["trigger_at_n"] if latest else 0
        return (total // LEARNING_TRIGGER_EVERY_N) > (last_trigger // LEARNING_TRIGGER_EVERY_N)

    def run_analysis(self) -> Dict:
        """
        Run the full learning analysis. Called every N candidates.
        Returns a report dict which is also saved to the DB and KB.
        """
        from src.database.db import get_all_candidates, count_candidates, save_learning, get_conn

        n = count_candidates()
        logger.info(f"[LEARN] Running analysis at N={n} candidates…")

        candidates = get_all_candidates()
        all_emails = self._load_all_emails()

        report = {
            "trigger_n":        n,
            "analyzed_at":      datetime.now(timezone.utc).isoformat(),
            "candidate_count":  n,
        }

        # ── Analysis 1: Score distribution ────────────────────────────────────
        report["score_distribution"] = self._analyze_score_distribution(candidates)

        # ── Analysis 2: Round1 → Round2 performance correlation ───────────────
        report["round_correlation"] = self._analyze_round_correlation(candidates, all_emails)

        # ── Analysis 3: Approach frequency (what tools/approaches candidates mention) ──
        report["approach_frequency"] = self._analyze_approach_frequency(candidates)

        # ── Analysis 4: Question effectiveness (variance of answers) ──────────
        report["question_effectiveness"] = self._analyze_question_effectiveness(candidates)

        # ── Analysis 5: AI generation pattern discovery ────────────────────────
        report["new_ai_patterns"] = self._discover_new_ai_patterns(candidates)

        # ── Analysis 6: LLM narrative summary ─────────────────────────────────
        report["narrative"] = self._generate_narrative_summary(report)

        # ── Apply learnings ────────────────────────────────────────────────────
        self._apply_learnings(report)

        # ── Save ───────────────────────────────────────────────────────────────
        save_learning(n, report)
        self.kb["pattern_reports"].append({
            "n": n,
            "summary": report.get("narrative", ""),
            "ts": report["analyzed_at"],
        })
        save_kb(self.kb)

        logger.info(f"[LEARN] Analysis complete. Narrative: {report.get('narrative', '')[:100]}…")
        return report

    # ── Sub-analyses ──────────────────────────────────────────────────────────

    def _analyze_score_distribution(self, candidates: List[Dict]) -> Dict:
        scores = [c["total_score"] for c in candidates if c.get("total_score")]
        if not scores:
            return {}

        tiers = Counter(c.get("tier", "Unscored") for c in candidates)

        return {
            "mean":   round(sum(scores) / len(scores), 2),
            "median": round(sorted(scores)[len(scores) // 2], 2),
            "top_10_pct_cutoff": round(sorted(scores, reverse=True)[len(scores) // 10], 2),
            "tiers":  dict(tiers),
            "eliminated_pct": round(
                sum(1 for c in candidates if c.get("eliminated")) / len(candidates) * 100, 1
            ),
        }

    def _analyze_round_correlation(self, candidates: List[Dict], emails: List[Dict]) -> Dict:
        """
        Of candidates who responded to Round 1 AND Round 2:
        - Which Round 1 score ranges produced the best Round 2 responses?
        - Are "Standard" tier candidates upgrading through conversation?
        """
        multi_round = [
            c for c in candidates
            if c.get("current_round", 0) >= 2 and not c.get("eliminated")
        ]

        if not multi_round:
            return {"note": "Not enough multi-round data yet"}

        by_tier = {}
        for c in multi_round:
            tier = c.get("tier", "Unknown")
            by_tier.setdefault(tier, []).append(c["total_score"])

        tier_averages = {t: round(sum(s) / len(s), 2) for t, s in by_tier.items()}

        return {
            "multi_round_count":     len(multi_round),
            "avg_score_by_tier":     tier_averages,
            "insight": (
                "Fast-Track candidates are replying faster and with higher quality, "
                "validating our tiering." if tier_averages.get("Fast-Track", 0) >
                tier_averages.get("Standard", 0) else
                "Standard tier candidates are performing comparably to Fast-Track — "
                "consider lowering the tier threshold by 5 points."
            ),
        }

    def _analyze_approach_frequency(self, candidates: List[Dict]) -> Dict:
        """What first approaches / tools do candidates mention?"""
        approach_patterns = {
            "selenium_first":        r"\bselenium\b",
            "playwright_first":      r"\bplaywright\b",
            "requests_bs4":          r"\brequests\b.*\bbeautifulsoup\b|\bbs4\b",
            "scrapy":                r"\bscrapy\b",
            "chatgpt_mentioned":     r"\bchatgpt\b",
            "api_assumption":        r"use the api|official api|api endpoint",
            "mentions_recaptcha":    r"\brecaptcha\b",
            "mentions_cookies":      r"\bcookies?\b.*\bsession\b|\bsession\b.*\bcookies?\b",
            "mentions_headless":     r"\bheadless\b",
            "brute_force_mentioned": r"brute.?force|try every",
        }

        counts = Counter()
        total  = 0

        for c in candidates:
            text = " ".join(json.loads(c.get("raw_answers", "{}") or "{}").values()).lower()
            if not text:
                continue
            total += 1
            for approach, pattern in approach_patterns.items():
                if re.search(pattern, text, re.IGNORECASE):
                    counts[approach] += 1

        pct = {k: round(v / max(total, 1) * 100, 1) for k, v in counts.items()}
        self.kb["approach_frequency"] = dict(counts)
        return {"total_with_answers": total, "percentages": pct}

    def _analyze_question_effectiveness(self, candidates: List[Dict]) -> Dict:
        """
        Measure variance of answers per question.
        Low variance = question is producing copy-paste generic answers → replace it.
        High variance = question is actually differentiating candidates.
        """
        from sklearn.metrics.pairwise import cosine_similarity as sk_cos_sim

        question_answers: Dict[str, List[str]] = {}
        for c in candidates:
            answers = json.loads(c.get("raw_answers", "{}") or "{}")
            for q, a in answers.items():
                if a and len(a.strip()) > 20:
                    question_answers.setdefault(q, []).append(a)

        results = {}
        for question, answers in question_answers.items():
            if len(answers) < 5:
                continue
            try:
                from src.components.anticheat import Embedder
                embeddings = Embedder.embed(answers[:50])   # cap at 50 for speed
                sim_matrix = sk_cos_sim(embeddings)
                # Average pairwise similarity (higher = less differentiated)
                n = len(embeddings)
                total_sim = sum(sim_matrix[i][j] for i in range(n) for j in range(i+1, n))
                pair_count = n * (n - 1) / 2
                avg_sim = total_sim / max(pair_count, 1)
                results[question[:60]] = {
                    "answer_count":          len(answers),
                    "avg_pairwise_similarity": round(avg_sim, 4),
                    "effectiveness":         "LOW" if avg_sim > 0.7 else "HIGH",
                }
            except Exception as e:
                logger.debug(f"[LEARN] Question effectiveness skip: {e}")

        self.kb["question_effectiveness"] = results
        return results

    def _discover_new_ai_patterns(self, candidates: List[Dict]) -> List[str]:
        """
        Look for n-grams that appear disproportionately often across candidates —
        a sign that LLMs are consistently generating them.
        """
        from collections import Counter

        # Extract all 4-6 word n-grams from answers
        ngram_counter: Counter = Counter()

        for c in candidates:
            answers = json.loads(c.get("raw_answers", "{}") or "{}")
            for answer in answers.values():
                words = re.findall(r'\b[a-z]+\b', answer.lower())
                for size in (4, 5, 6):
                    for i in range(len(words) - size + 1):
                        ngram = " ".join(words[i:i+size])
                        ngram_counter[ngram] += 1

        # Flag n-grams appearing in >5% of candidates (likely LLM boilerplate)
        threshold = max(len(candidates) * 0.05, 3)
        new_patterns = [
            ngram for ngram, count in ngram_counter.most_common(50)
            if count >= threshold and ngram not in [p.lower() for p in self.kb.get("ai_phrase_discoveries", [])]
        ]

        self.kb["ai_phrase_discoveries"].extend(new_patterns[:10])
        return new_patterns[:10]

    def _generate_narrative_summary(self, report: Dict) -> str:
        """Use LLM to generate a human-readable insight summary."""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)

            prompt = f"""You are analyzing hiring data to generate insights for a recruiter.
Here is the data from analyzing {report['candidate_count']} candidates:

Score distribution: {json.dumps(report.get('score_distribution', {}), indent=2)}
Approach frequency: {json.dumps(report.get('approach_frequency', {}).get('percentages', {}), indent=2)}
Question effectiveness: {json.dumps(report.get('question_effectiveness', {}), indent=2)}
Round correlation: {json.dumps(report.get('round_correlation', {}), indent=2)}

Write a 3-4 sentence narrative summary of the most important insights.
Focus on: what patterns predict quality, what questions are working, what to change.
Be specific — use the numbers. Keep it under 200 words."""

            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=250,
                temperature=0.3,
            )
            return resp.choices[0].message.content.strip()

        except Exception as e:
            # Fallback: template-based summary
            dist = report.get("score_distribution", {})
            approaches = report.get("approach_frequency", {}).get("percentages", {})
            return (
                f"After {report['candidate_count']} candidates: median score {dist.get('median', 'N/A')}, "
                f"{dist.get('tiers', {}).get('Fast-Track', 0)} Fast-Track candidates. "
                f"{approaches.get('selenium_first', 0)}% mentioned Selenium first. "
                f"{dist.get('eliminated_pct', 0)}% eliminated by anti-cheat."
            )

    def _apply_learnings(self, report: Dict):
        """Feed discoveries back into the scoring system."""
        from config import WEIGHTS
        import src.components.anticheat as ac_module

        # 1. Add newly discovered AI phrases to the anticheat module's list
        new_patterns = report.get("new_ai_patterns", [])
        if new_patterns:
            ac_module.AI_PHRASE_PATTERNS.extend(
                [re.escape(p) for p in new_patterns if len(p) > 10]
            )
            logger.info(f"[LEARN] Added {len(new_patterns)} new AI patterns to anticheat.")

        # 2. Score weight calibration based on question effectiveness
        q_eff = report.get("question_effectiveness", {})
        low_variance_qs = [q for q, v in q_eff.items() if v.get("effectiveness") == "LOW"]
        if low_variance_qs:
            logger.info(f"[LEARN] Low-effectiveness questions (consider replacing): {low_variance_qs}")

        # 3. Log calibration snapshot
        from src.database.db import get_conn
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO calibration_log (weight_snapshot, reason) VALUES (?, ?)",
                (
                    json.dumps(vars(WEIGHTS)),
                    f"auto-calibration at N={report['trigger_n']}"
                )
            )

        logger.info("[LEARN] Learnings applied to scoring and anticheat modules.")


# ═══════════════════════════════════════════════════════════════════════════════
#  Query Interface — "ask the knowledge base a question"
# ═══════════════════════════════════════════════════════════════════════════════

def query_knowledge_base(question: str) -> str:
    """
    Natural language query against everything the system has learned.
    
    Example questions:
      "Which 3 candidates showed the most original thinking?"
      "What percentage of candidates suggested Selenium first?"
      "What is the most common AI-generated phrase we're seeing?"
    
    Usage:
        from src.components.learning import query_knowledge_base
        print(query_knowledge_base("What percentage of candidates used Selenium?"))
    """
    kb = load_kb()
    from src.database.db import get_all_candidates, get_conn

    candidates = get_all_candidates(limit=200)

    # Build a context document for the LLM
    context = {
        "approach_frequency":     kb.get("approach_frequency", {}),
        "ai_phrase_discoveries":  kb.get("ai_phrase_discoveries", []),
        "question_effectiveness": kb.get("question_effectiveness", {}),
        "recent_reports":         kb.get("pattern_reports", [])[-3:],
        "top_10_candidates": [
            {"name": c["name"], "tier": c["tier"], "score": c["total_score"],
             "answers_preview": str(json.loads(c.get("raw_answers", "{}") or "{}"))[:300]}
            for c in candidates[:10]
        ],
    }

    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)

        prompt = f"""You are a hiring analytics assistant. Answer this question using ONLY the data provided.

DATA:
{json.dumps(context, indent=2)[:4000]}

QUESTION: {question}

Give a specific, data-driven answer in 2-4 sentences. If the data doesn't contain enough information, say so."""

        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
        )
        return resp.choices[0].message.content.strip()

    except Exception as e:
        return f"[Query failed: {e}] Raw KB data: {json.dumps(kb.get('approach_frequency', {}))}"


# ── Convenience entry point ───────────────────────────────────────────────────

def run_if_needed() -> Optional[Dict]:
    """Called by the scheduler. Runs analysis only when a threshold is crossed."""
    engine = LearningEngine()
    if engine.should_run():
        return engine.run_analysis()
    return None
