"""
components/intelligence.py — Component 2: Scoring & Ranking

Philosophy:
  We are not looking for the most credentialed candidate.
  We are looking for the 2 people who will still be here in 5 years.

  Signals that actually predict long-term retention + quality (from hiring research):
    • Problem-solving under ambiguity (best proxy: how they describe failures)
    • Genuine curiosity (do they ask questions, cite sources, follow rabbit-holes)
    • Ownership mentality (do they say "we fixed it" or "I noticed X and did Y")
    • GitHub as a living document (regular commits, not a one-day showcase)
    • Specificity of language (vague = generalist copy-paster, specific = builder)
    • Speed of learning signals (self-taught skills, side projects beyond coursework)

  We weight against:
    • AI-generated polish (high vocabulary, zero substance)
    • Resume-driven mass-applicants (answers that could apply to ANY company)
    • Empty credential padding (CGPA mention without a single project)
"""

import json
import re
import math
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import requests
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import WEIGHTS, TIER_FAST_TRACK, TIER_STANDARD, TIER_REVIEW, GITHUB_TOKEN

logger = logging.getLogger(__name__)

# ── AI-generation fingerprints (phrases ChatGPT / Claude love) ───────────────
AI_PHRASES = [
    "i'd be happy to",
    "here's a comprehensive",
    "in today's rapidly evolving",
    "as an ai language model",
    "i hope this helps",
    "great question",
    "certainly!",
    "absolutely!",
    "it's worth noting that",
    "in conclusion,",
    "to summarize,",
    "let me break this down",
    "there are several key",
    "it is important to note",
    "leverage",
    "synergy",
    "paradigm shift",
    "delve into",
    "dive deep into",
    "at the end of the day",
    "in today's competitive landscape",
    "robust solution",
    "seamlessly integrate",
    "best practices",
    "it goes without saying",
]

# Skills we care about for a tech internship (adjust per role)
VALUED_SKILLS = {
    "python":       3,
    "javascript":   2,
    "typescript":   2,
    "react":        2,
    "node":         2,
    "django":       2,
    "fastapi":      2,
    "flask":        1,
    "sql":          2,
    "postgresql":   2,
    "mongodb":      1,
    "docker":       2,
    "kubernetes":   3,
    "aws":          2,
    "gcp":          2,
    "git":          1,
    "linux":        1,
    "selenium":     1,
    "playwright":   1,
    "machine learning": 2,
    "deep learning": 2,
    "llm":          3,
    "openai":       2,
    "langchain":    2,
    "api":          1,
    "rest":         1,
    "graphql":      2,
    "rust":         3,
    "go":           2,
    "golang":       2,
    "c++":          2,
}

# Mass-applicant signals (phrases in cover letters that indicate copy-paste)
MASS_APPLY_PHRASES = [
    "i am very interested in this opportunity",
    "i believe i am a strong candidate",
    "i am a quick learner",
    "i am a team player",
    "i am eager to contribute",
    "attached is my resume",
    "please find my resume attached",
    "i look forward to hearing from you",
    "i am passionate about",   # overused alone; okay if followed by specific detail
]

# Ownership language — first-person specific action verbs
OWNERSHIP_VERBS = [
    r"\bi built\b", r"\bi wrote\b", r"\bi designed\b", r"\bi deployed\b",
    r"\bi debugged\b", r"\bi fixed\b", r"\bi refactored\b", r"\bi optimized\b",
    r"\bi created\b", r"\bi implemented\b", r"\bi discovered\b", r"\bi noticed\b",
    r"\bi shipped\b", r"\bi launched\b", r"\bi led\b", r"\bi architected\b",
]


# ═══════════════════════════════════════════════════════════════════════════════
#  GitHub profile quality checker
# ═══════════════════════════════════════════════════════════════════════════════

class GitHubChecker:

    def __init__(self):
        self.headers = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
        self._cache: Dict[str, Dict] = {}

    def score_profile(self, github_url: str) -> Tuple[float, Dict]:
        """
        Returns (score_0_to_1, detail_dict).
        Score 0.0 = empty/fake profile. Score 1.0 = very active, quality repos.
        """
        if not github_url:
            return 0.0, {"reason": "no_github_url"}

        username = self._extract_username(github_url)
        if not username:
            return 0.0, {"reason": "invalid_github_url", "url": github_url}

        if username in self._cache:
            data = self._cache[username]
        else:
            data = self._fetch_github_data(username)
            self._cache[username] = data

        if data.get("error"):
            return 0.0, data

        return self._compute_github_score(data)

    def _extract_username(self, url: str) -> Optional[str]:
        m = re.search(r"github\.com/([a-zA-Z0-9\-]+)", url)
        return m.group(1) if m else None

    def _fetch_github_data(self, username: str) -> Dict:
        try:
            base = "https://api.github.com"

            user_r = requests.get(f"{base}/users/{username}", headers=self.headers, timeout=10)
            if user_r.status_code == 404:
                return {"error": "profile_not_found", "username": username}
            if user_r.status_code != 200:
                return {"error": f"api_error_{user_r.status_code}"}

            user = user_r.json()

            # Repos (up to 30 — sorted by last pushed)
            repos_r = requests.get(
                f"{base}/users/{username}/repos?sort=pushed&per_page=30",
                headers=self.headers, timeout=10
            )
            repos = repos_r.json() if repos_r.status_code == 200 else []

            # Contribution events (last 30 days indicator)
            events_r = requests.get(
                f"{base}/users/{username}/events/public?per_page=100",
                headers=self.headers, timeout=10
            )
            events = events_r.json() if events_r.status_code == 200 else []

            return {
                "username":      username,
                "public_repos":  user.get("public_repos", 0),
                "followers":     user.get("followers", 0),
                "created_at":    user.get("created_at", ""),
                "bio":           user.get("bio") or "",
                "repos":         [
                    {
                        "name":        r.get("name"),
                        "description": r.get("description") or "",
                        "stars":       r.get("stargazers_count", 0),
                        "forks":       r.get("forks_count", 0),
                        "size":        r.get("size", 0),          # KB
                        "language":    r.get("language"),
                        "updated_at":  r.get("updated_at", ""),
                        "is_fork":     r.get("fork", False),
                        "has_readme":  r.get("size", 0) > 0,      # rough proxy
                    }
                    for r in repos if isinstance(r, dict)
                ],
                "recent_push_events": sum(
                    1 for e in events if isinstance(e, dict) and e.get("type") == "PushEvent"
                ),
            }

        except Exception as e:
            return {"error": str(e)}

    def _compute_github_score(self, data: Dict) -> Tuple[float, Dict]:
        score = 0.0
        detail = {}

        repos = [r for r in data.get("repos", []) if not r["is_fork"]]
        detail["total_original_repos"] = len(repos)

        # ── 1. Profile exists and is not brand new (created today to apply) ──
        created = data.get("created_at", "")
        if created:
            age_days = (datetime.utcnow() - datetime.strptime(created, "%Y-%m-%dT%H:%M:%SZ")).days
            detail["account_age_days"] = age_days
            if age_days < 7:
                detail["flag"] = "created_this_week"
                return 0.05, detail    # near-zero — created just for the application
            score += min(age_days / 730, 0.15)   # up to 0.15 for 2+ year old account

        # ── 2. Has real repos with code ────────────────────────────────────────
        non_empty = [r for r in repos if r["size"] > 10]  # >10 KB = has actual files
        detail["non_empty_repos"] = len(non_empty)
        score += min(len(non_empty) * 0.04, 0.20)

        # ── 3. Quality signals ─────────────────────────────────────────────────
        starred = sum(r["stars"] for r in repos)
        detail["total_stars"] = starred
        score += min(starred * 0.01, 0.15)    # capped — don't over-weight viral projects

        described = sum(1 for r in repos if len(r["description"]) > 20)
        detail["repos_with_description"] = described
        score += min(described * 0.02, 0.10)  # README/description discipline

        # ── 4. Recency — are they actively coding? ────────────────────────────
        recent_pushes = data.get("recent_push_events", 0)
        detail["recent_push_events"] = recent_pushes
        score += min(recent_pushes * 0.02, 0.20)

        # ── 5. Language diversity ─────────────────────────────────────────────
        languages = {r["language"] for r in repos if r["language"]}
        detail["languages_used"] = list(languages)
        score += min(len(languages) * 0.03, 0.10)

        # ── 6. Community signals ──────────────────────────────────────────────
        followers = data.get("followers", 0)
        detail["followers"] = followers
        score += min(followers * 0.005, 0.10)

        detail["final_score"] = round(min(score, 1.0), 3)
        return min(score, 1.0), detail


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Scorer
# ═══════════════════════════════════════════════════════════════════════════════

class CandidateScorer:

    def __init__(self):
        self.github = GitHubChecker()

    def score(self, candidate: Dict) -> Tuple[float, str, Dict]:
        """
        Returns (total_score_0_100, tier_label, breakdown_dict).
        """
        breakdown = {}
        answers   = json.loads(candidate.get("raw_answers", "{}") or "{}")
        full_text = " ".join(str(v) for v in answers.values())

        # ── 1. Technical skills ───────────────────────────────────────────────
        tech_score, tech_detail = self._score_technical(full_text, candidate)
        breakdown["technical_skills"] = {"score": tech_score, **tech_detail}

        # ── 2. Answer quality ─────────────────────────────────────────────────
        ans_score, ans_detail = self._score_answer_quality(answers)
        breakdown["answer_quality"] = {"score": ans_score, **ans_detail}

        # ── 3. GitHub quality ─────────────────────────────────────────────────
        gh_score, gh_detail = self.github.score_profile(candidate.get("github_url", ""))
        breakdown["github_quality"] = {"score": gh_score, **gh_detail}

        # ── 4. Experience signals ─────────────────────────────────────────────
        exp_score, exp_detail = self._score_experience(candidate, full_text)
        breakdown["experience"] = {"score": exp_score, **exp_detail}

        # ── 5. Hunger / ambition signals ─────────────────────────────────────
        hunger_score, hunger_detail = self._score_hunger(full_text)
        breakdown["hunger_signals"] = {"score": hunger_score, **hunger_detail}

        # ── 6. Communication quality ──────────────────────────────────────────
        comm_score, comm_detail = self._score_communication(full_text)
        breakdown["communication"] = {"score": comm_score, **comm_detail}

        # ── Weighted total ─────────────────────────────────────────────────────
        total = (
            tech_score   * WEIGHTS.technical_skills +
            ans_score    * WEIGHTS.answer_quality   +
            gh_score     * WEIGHTS.github_quality   +
            exp_score    * WEIGHTS.experience        +
            hunger_score * WEIGHTS.hunger_signals   +
            comm_score   * WEIGHTS.communication
        ) * 100

        # ── Penalties ─────────────────────────────────────────────────────────
        total, penalties = self._apply_penalties(total, full_text, breakdown)
        breakdown["penalties"] = penalties

        total = round(max(0.0, min(100.0, total)), 2)
        tier  = self._assign_tier(total)

        return total, tier, breakdown

    # ── Sub-scorers ───────────────────────────────────────────────────────────

    def _score_technical(self, text: str, candidate: Dict) -> Tuple[float, Dict]:
        text_lower = text.lower()
        found_skills = {}
        for skill, weight in VALUED_SKILLS.items():
            if skill.lower() in text_lower:
                found_skills[skill] = weight

        raw_score = sum(found_skills.values())
        # sigmoid-ish normalisation so 10+ skills → ~0.9, not capped at exactly 1.0
        score = 1 - math.exp(-raw_score / 12)
        return round(score, 3), {"found_skills": found_skills, "raw_points": raw_score}

    def _score_answer_quality(self, answers: Dict) -> Tuple[float, Dict]:
        if not answers:
            return 0.0, {"reason": "no_answers"}

        scores = []
        detail = {}
        for question, answer in answers.items():
            q_score, q_detail = self._evaluate_single_answer(question, answer)
            scores.append(q_score)
            detail[question[:60]] = q_detail

        return round(sum(scores) / len(scores), 3), detail

    def _evaluate_single_answer(self, question: str, answer: str) -> Tuple[float, Dict]:
        if not answer or len(answer.strip()) < 20:
            return 0.05, {"reason": "too_short_or_empty"}

        score = 0.5   # baseline for any real answer
        detail = {}

        # Length (sweet spot: 100–500 words)
        words = len(answer.split())
        detail["word_count"] = words
        if words < 30:
            score -= 0.2
        elif 100 <= words <= 500:
            score += 0.1
        elif words > 800:
            score -= 0.05   # slight penalty for rambling

        # Specificity — numbers, names, tools mentioned
        specifics = re.findall(r'\b\d+\b|[A-Z][a-zA-Z]+\.[a-zA-Z]+|https?://\S+', answer)
        detail["specificity_signals"] = len(specifics)
        score += min(len(specifics) * 0.02, 0.15)

        # Ownership verbs
        ownership = sum(1 for p in OWNERSHIP_VERBS if re.search(p, answer.lower()))
        detail["ownership_verb_count"] = ownership
        score += min(ownership * 0.05, 0.20)

        # AI phrase penalty
        ai_hits = [p for p in AI_PHRASES if p in answer.lower()]
        detail["ai_phrases_found"] = ai_hits
        score -= len(ai_hits) * 0.07

        # Mass-apply penalty
        mass_hits = [p for p in MASS_APPLY_PHRASES if p in answer.lower()]
        detail["mass_apply_phrases"] = mass_hits
        score -= len(mass_hits) * 0.05

        return round(max(0.0, min(1.0, score)), 3), detail

    def _score_experience(self, candidate: Dict, full_text: str) -> Tuple[float, Dict]:
        score = 0.3   # fresh grads start at 0.3 (not zero — we expect juniors)
        detail = {}

        text_lower = full_text.lower()

        # Prior internships / jobs
        if re.search(r"intern(ship)?|worked at|employed|job", text_lower):
            score += 0.2
            detail["has_work_experience"] = True

        # Side projects / personal projects
        project_count = len(re.findall(r"project|built|created|developed", text_lower))
        detail["project_mentions"] = project_count
        score += min(project_count * 0.05, 0.25)

        # Open source contributions
        if re.search(r"open.?source|pull request|PR|contributed to|forked", text_lower):
            score += 0.15
            detail["open_source"] = True

        # Competition / hackathon
        if re.search(r"hackathon|competition|olympiad|kaggle|leetcode", text_lower):
            score += 0.1
            detail["competitions"] = True

        return round(min(score, 1.0), 3), detail

    def _score_hunger(self, full_text: str) -> Tuple[float, Dict]:
        text_lower = full_text.lower()
        score = 0.3
        detail = {}

        # Self-taught signals
        if re.search(r"self.?taught|taught myself|learned on my own|youtube|udemy|coursera|documentation", text_lower):
            score += 0.2
            detail["self_taught_evidence"] = True

        # Curiosity — references to reading, research, experiments
        if re.search(r"read|research|experiment|tried|tested|wondered|curious", text_lower):
            score += 0.15
            detail["curiosity_signals"] = True

        # Failure narration (big positive signal — means they're honest + self-aware)
        if re.search(r"failed|broke|didn.t work|mistake|wrong|rewrite|started over", text_lower):
            score += 0.2
            detail["failure_narrative"] = True

        # Long-term thinking
        if re.search(r"5 year|career|long.?term|grow|mentor|lead", text_lower):
            score += 0.1
            detail["long_term_thinking"] = True

        # Company-specific knowledge (did they research us?)
        if re.search(r"internshala|your (product|platform|team|company)", text_lower):
            score += 0.15
            detail["company_research"] = True

        return round(min(score, 1.0), 3), detail

    def _score_communication(self, text: str) -> Tuple[float, Dict]:
        if not text:
            return 0.0, {}

        score = 0.4
        detail = {}

        # Paragraph structure (uses newlines / spacing)
        paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 20]
        detail["paragraph_count"] = len(paragraphs)
        if len(paragraphs) >= 2:
            score += 0.1

        # Mixed languages (Hindi + English = authentic, not AI)
        hindi_pattern = re.compile(r"[\u0900-\u097F]")  # Devanagari unicode block
        if hindi_pattern.search(text):
            detail["mixed_language"] = True
            score += 0.1   # authentic signal — AI doesn't mix Hindi

        # Readability heuristic — avg sentence length
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
        if sentences:
            avg_len = sum(len(s.split()) for s in sentences) / len(sentences)
            detail["avg_sentence_words"] = round(avg_len, 1)
            if 10 <= avg_len <= 25:   # not too choppy, not too run-on
                score += 0.15

        # Typos / informal style (slight positive — shows authenticity)
        informal = re.findall(r"\b(gonna|wanna|kinda|sorta|tbh|imo|lol|btw)\b", text.lower())
        if informal:
            detail["informal_markers"] = len(informal)
            score += 0.05   # human-written signal

        return round(min(score, 1.0), 3), detail

    def _apply_penalties(self, score: float, text: str, breakdown: Dict) -> Tuple[float, List]:
        penalties = []

        # Empty GitHub
        gh = breakdown.get("github_quality", {})
        if gh.get("reason") in ("no_github_url", "profile_not_found"):
            score -= 5
            penalties.append({"type": "no_github", "penalty": -5})

        if gh.get("flag") == "created_this_week":
            score -= 8
            penalties.append({"type": "fake_github", "penalty": -8})

        # No answers at all
        if not json.loads('{}') and not text:
            score -= 15
            penalties.append({"type": "no_answers", "penalty": -15})

        # High AI phrase density
        ai_hits = sum(
            len(v.get("ai_phrases_found", []))
            for v in breakdown.get("answer_quality", {}).values()
            if isinstance(v, dict)
        )
        if ai_hits >= 3:
            score -= ai_hits * 2
            penalties.append({"type": "ai_phrases", "count": ai_hits, "penalty": -(ai_hits * 2)})

        return score, penalties

    def _assign_tier(self, score: float) -> str:
        if score >= TIER_FAST_TRACK:
            return "Fast-Track"
        elif score >= TIER_STANDARD:
            return "Standard"
        elif score >= TIER_REVIEW:
            return "Review"
        else:
            return "Reject"


# ═══════════════════════════════════════════════════════════════════════════════
#  Batch scoring — used by the orchestrator
# ═══════════════════════════════════════════════════════════════════════════════

def score_all_candidates(candidates: List[Dict]) -> List[Dict]:
    """
    Scores every candidate and returns them sorted by total_score desc.
    Also updates the database.
    """
    from src.database.db import update_candidate_score

    scorer  = CandidateScorer()
    results = []

    for i, c in enumerate(candidates):
        try:
            total, tier, breakdown = scorer.score(c)
            update_candidate_score(c["id"], total, tier, breakdown)
            results.append({**c, "total_score": total, "tier": tier, "breakdown": breakdown})
            if (i + 1) % 50 == 0:
                logger.info(f"[INTEL] Scored {i+1}/{len(candidates)} candidates…")
        except Exception as e:
            logger.error(f"[INTEL] Error scoring {c.get('id')}: {e}")

    results.sort(key=lambda x: x["total_score"], reverse=True)
    logger.info(f"[INTEL] Scoring complete. Top score: {results[0]['total_score'] if results else 'N/A'}")
    return results


def export_ranked_csv(scored: List[Dict], path: str = "ranked_candidates.csv"):
    """Export to CSV with tier labels for human review."""
    import csv
    fieldnames = ["rank", "name", "email", "tier", "total_score",
                  "github_url", "strikes", "eliminated"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for rank, c in enumerate(scored, 1):
            w.writerow({"rank": rank, **c})
    logger.info(f"[INTEL] Exported ranked CSV → {path}")
    return path
