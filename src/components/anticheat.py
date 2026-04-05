"""
components/anticheat.py — Component 4: Detecting AI-Generated & Copied Responses

Three detection mechanisms:
  1. AI Similarity   — compare candidate's text vs fresh LLM output for same prompt
  2. Cross-Candidate — pairwise cosine similarity to find answer-sharing rings
  3. Timing Analysis — sub-2-minute polished responses are suspicious
  4. Phrase Match    — known AI fingerprints (ChatGPT tell-tale phrases)

Strike system: 3 strikes = auto-eliminated. Each mechanism can issue at most 1 strike.

Similarity algorithm:
  We use sentence-transformers ('all-MiniLM-L6-v2') to generate embeddings,
  then compute cosine similarity. This is more robust than Levenshtein distance
  because it catches paraphrased AI output (candidates often say "rephrase this").
  We also run a structural diff to check if paragraph count and sentence pattern match.
"""

import json
import re
import time
import logging
import hashlib
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    AI_SIMILARITY_THRESHOLD, CROSS_CANDIDATE_THRESHOLD,
    SUSPICIOUS_RESPONSE_TIME_SECS, OPENAI_API_KEY, LLM_MODEL
)

logger = logging.getLogger(__name__)

# AI phrases — same list as intelligence.py but extended
AI_PHRASE_PATTERNS = [
    r"i'?d be happy to",
    r"here'?s a comprehensive",
    r"in today'?s rapidly evolving",
    r"it'?s worth noting",
    r"it is important to note",
    r"there are (several|many|a few) key",
    r"in conclusion,?",
    r"to summarize,?",
    r"let me (break|walk you)",
    r"i hope (this|that) helps",
    r"great question",
    r"certainly[!,]",
    r"absolutely[!,]",
    r"at the end of the day",
    r"delve into",
    r"dive deep into",
    r"leverage[sd]? (the|our|their|its|a)",
    r"robust solution",
    r"seamlessly integrate",
    r"in today'?s (fast-paced|competitive|digital)",
]


# ═══════════════════════════════════════════════════════════════════════════════
#  Embedding helper
# ═══════════════════════════════════════════════════════════════════════════════

class Embedder:
    """Lazy-loads sentence-transformers model."""

    _model = None

    @classmethod
    def get_model(cls):
        if cls._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                cls._model = SentenceTransformer("all-MiniLM-L6-v2")
                logger.info("[ANTICHEAT] Loaded sentence-transformer model.")
            except ImportError:
                logger.warning("[ANTICHEAT] sentence-transformers not installed — using OpenAI embeddings.")
                cls._model = "openai"
        return cls._model

    @classmethod
    def embed(cls, texts: List[str]) -> np.ndarray:
        model = cls.get_model()
        if model == "openai":
            return cls._embed_openai(texts)
        return model.encode(texts, convert_to_numpy=True)

    @classmethod
    def _embed_openai(cls, texts: List[str]) -> np.ndarray:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        embeddings = []
        for text in texts:
            resp = client.embeddings.create(model="text-embedding-3-small", input=text[:8000])
            embeddings.append(resp.data[0].embedding)
        return np.array(embeddings)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(1, -1)
    b = b.reshape(1, -1)
    return float(cosine_similarity(a, b)[0][0])


# ═══════════════════════════════════════════════════════════════════════════════
#  Detection 1: AI Similarity
# ═══════════════════════════════════════════════════════════════════════════════

class AISimilarityChecker:
    """
    Generate a fresh LLM answer to the same question and compare with cosine similarity.
    If similarity > 0.80 → likely AI-generated.

    Rationale: Even if a candidate rephrases the output, the semantic content will
    be nearly identical because LLMs converge on similar explanations.
    We use a low temperature (0.3) to get the "default" LLM answer.
    """

    def __init__(self):
        self._llm_answer_cache: Dict[str, str] = {}

    def check(self, question: str, candidate_answer: str) -> Tuple[float, Dict]:
        """
        Returns (similarity_score_0_to_1, evidence_dict).
        """
        if not candidate_answer or len(candidate_answer.strip()) < 50:
            return 0.0, {"reason": "answer_too_short_to_check"}

        # Get or generate the "default LLM answer"
        cache_key = hashlib.md5(question.encode()).hexdigest()
        if cache_key not in self._llm_answer_cache:
            self._llm_answer_cache[cache_key] = self._generate_llm_answer(question)

        llm_answer = self._llm_answer_cache[cache_key]
        if not llm_answer:
            return 0.0, {"reason": "llm_generation_failed"}

        try:
            embeddings = Embedder.embed([candidate_answer, llm_answer])
            similarity = cosine_sim(embeddings[0], embeddings[1])
        except Exception as e:
            logger.error(f"[ANTICHEAT] Embedding failed: {e}")
            # Fallback to simple token overlap
            similarity = self._token_overlap(candidate_answer, llm_answer)

        # Structural comparison
        struct_sim = self._structural_similarity(candidate_answer, llm_answer)

        # Phrase overlap
        candidate_phrases = set(re.findall(r'\b\w{4,}\b', candidate_answer.lower()))
        llm_phrases       = set(re.findall(r'\b\w{4,}\b', llm_answer.lower()))
        overlap_ratio = len(candidate_phrases & llm_phrases) / max(len(llm_phrases), 1)

        # Weighted combination
        combined = (similarity * 0.6) + (struct_sim * 0.2) + (overlap_ratio * 0.2)

        evidence = {
            "embedding_similarity":   round(similarity, 4),
            "structural_similarity":  round(struct_sim, 4),
            "phrase_overlap":         round(overlap_ratio, 4),
            "combined_score":         round(combined, 4),
            "threshold":              AI_SIMILARITY_THRESHOLD,
            "flagged":                combined >= AI_SIMILARITY_THRESHOLD,
            "shared_key_phrases":     list(
                candidate_phrases & llm_phrases
            )[:10],
        }

        return combined, evidence

    def _generate_llm_answer(self, question: str) -> Optional[str]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": question}],
                max_tokens=500,
                temperature=0.3,  # low temp → "default" answer
            )
            return resp.choices[0].message.content
        except Exception as e:
            logger.error(f"[ANTICHEAT] LLM generation failed: {e}")
            return None

    def _structural_similarity(self, a: str, b: str) -> float:
        """Compare paragraph count, sentence count, and average sentence length."""
        def stats(text):
            paras = [p for p in text.split("\n") if len(p.strip()) > 20]
            sents = re.split(r'[.!?]+', text)
            sents = [s for s in sents if len(s.strip()) > 5]
            avg_sent = sum(len(s.split()) for s in sents) / max(len(sents), 1)
            return len(paras), len(sents), avg_sent

        p1, s1, l1 = stats(a)
        p2, s2, l2 = stats(b)

        para_sim = 1 - min(abs(p1 - p2) / max(max(p1, p2), 1), 1)
        sent_sim = 1 - min(abs(s1 - s2) / max(max(s1, s2), 1), 1)
        len_sim  = 1 - min(abs(l1 - l2) / max(max(l1, l2), 1), 1)

        return (para_sim + sent_sim + len_sim) / 3

    def _token_overlap(self, a: str, b: str) -> float:
        tokens_a = set(a.lower().split())
        tokens_b = set(b.lower().split())
        return len(tokens_a & tokens_b) / max(len(tokens_b), 1)


# ═══════════════════════════════════════════════════════════════════════════════
#  Detection 2: Cross-Candidate Plagiarism
# ═══════════════════════════════════════════════════════════════════════════════

class CrossCandidateChecker:
    """
    Compare every candidate's answer against every other candidate's answer.
    O(n²) — for 1140 candidates with embeddings, this is ~1140² / 2 = ~650k comparisons.
    We batch-embed first (fast), then vectorise the similarity matrix (numpy, fast).
    Full run: ~5 minutes on CPU.

    Finds "copy rings" — groups of 3+ candidates with similar answers.
    """

    def check_all(self, candidates_with_answers: List[Dict]) -> List[Dict]:
        """
        Returns list of flagged groups:
        [{"question": str, "ring": [candidate_ids], "similarity": float}]
        """
        if len(candidates_with_answers) < 2:
            return []

        results = []
        # Group by question
        questions = set()
        for c in candidates_with_answers:
            answers = json.loads(c.get("raw_answers", "{}") or "{}")
            questions.update(answers.keys())

        for question in questions:
            flags = self._check_one_question(question, candidates_with_answers)
            results.extend(flags)

        return results

    def _check_one_question(self, question: str, candidates: List[Dict]) -> List[Dict]:
        # Build answer list for this question
        pairs = []
        for c in candidates:
            answers = json.loads(c.get("raw_answers", "{}") or "{}")
            answer = answers.get(question, "")
            if answer and len(answer.strip()) > 30:
                pairs.append((c["id"], answer))

        if len(pairs) < 2:
            return []

        ids, texts = zip(*pairs)

        # Batch embed
        try:
            embeddings = Embedder.embed(list(texts))   # shape: (n, dim)
        except Exception as e:
            logger.error(f"[ANTICHEAT] Cross-check embedding failed: {e}")
            return []

        # Vectorised pairwise similarity matrix
        sim_matrix = cosine_similarity(embeddings)   # (n, n)

        # Find pairs above threshold
        flagged_ids: Dict[str, set] = {}   # id → set of similar ids

        n = len(ids)
        for i in range(n):
            for j in range(i + 1, n):
                sim = sim_matrix[i][j]
                if sim >= CROSS_CANDIDATE_THRESHOLD:
                    flagged_ids.setdefault(ids[i], set()).add(ids[j])
                    flagged_ids.setdefault(ids[j], set()).add(ids[i])

        # Find rings (connected components with ≥3 members)
        rings = []
        visited = set()
        for seed_id, neighbors in flagged_ids.items():
            if seed_id in visited:
                continue
            ring = {seed_id} | neighbors
            if len(ring) >= 2:   # flag pairs AND rings
                rings.append({
                    "question":      question[:80],
                    "ring":          list(ring),
                    "ring_size":     len(ring),
                    "min_similarity": round(CROSS_CANDIDATE_THRESHOLD, 2),
                    "is_ring":       len(ring) >= 3,
                })
                visited.update(ring)

        return rings


# ═══════════════════════════════════════════════════════════════════════════════
#  Detection 3: Phrase fingerprinting
# ═══════════════════════════════════════════════════════════════════════════════

def check_ai_phrases(text: str) -> Tuple[int, List[str]]:
    """Returns (hit_count, matched_phrases)."""
    hits = []
    for pattern in AI_PHRASE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            hits.append(pattern)
    return len(hits), hits


# ═══════════════════════════════════════════════════════════════════════════════
#  Detection 4: Timing Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def check_timing(response_time_s: Optional[int], answer: str) -> Tuple[bool, Dict]:
    """
    Returns (is_suspicious, detail).
    Logic:
    - Under 2 min AND answer > 100 words → very suspicious
    - Under 30 seconds → almost certainly copy-paste from somewhere
    - 15 min to 4 hours → normal range for thoughtful response
    """
    if response_time_s is None:
        return False, {"reason": "no_timing_data"}

    word_count = len(answer.split())
    detail = {
        "response_time_s": response_time_s,
        "response_time_min": round(response_time_s / 60, 1),
        "word_count": word_count,
    }

    if response_time_s < 30 and word_count > 50:
        detail["verdict"] = "sub_30s_with_50_words"
        return True, detail

    if response_time_s < SUSPICIOUS_RESPONSE_TIME_SECS and word_count > 100:
        detail["verdict"] = f"under_{SUSPICIOUS_RESPONSE_TIME_SECS}s_with_{word_count}_words"
        return True, detail

    if response_time_s > 86400 * 3:  # 3 days — may have moved on
        detail["verdict"] = "very_slow_response"

    return False, detail


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Anti-Cheat Engine (called per-reply from engagement.py)
# ═══════════════════════════════════════════════════════════════════════════════

class AntiCheatEngine:

    def __init__(self):
        self.ai_checker = AISimilarityChecker()

    def check_response(
        self,
        candidate: Dict,
        answer_text: str,
        response_time_s: Optional[int] = None
    ) -> List[str]:
        """
        Run all checks on a single candidate's answer.
        Returns list of strike reasons (empty = clean).
        Updates DB with cheat events and strikes.
        """
        from src.database.db import log_cheat_event, add_strike

        strikes_issued = []
        answers = json.loads(candidate.get("raw_answers", "{}") or "{}")
        question = list(answers.keys())[0] if answers else "Application Question"

        # ── Check 1: AI phrase fingerprint ────────────────────────────────────
        hit_count, matched = check_ai_phrases(answer_text)
        if hit_count >= 3:
            evidence = {"hit_count": hit_count, "matched": matched, "threshold": 3}
            log_cheat_event(candidate["id"], "phrase_match", evidence, float(hit_count) / 10)
            strikes = add_strike(candidate["id"], "phrase_match")
            strikes_issued.append(f"ai_phrases ({hit_count} hits)")
            logger.warning(f"[ANTICHEAT] {candidate['id']} — STRIKE (phrase_match): {matched[:3]}")

        # ── Check 2: AI similarity (semantic) ─────────────────────────────────
        try:
            sim_score, sim_evidence = self.ai_checker.check(question, answer_text)
            if sim_score >= AI_SIMILARITY_THRESHOLD:
                log_cheat_event(candidate["id"], "ai_similarity", sim_evidence, sim_score)
                strikes = add_strike(candidate["id"], "ai_similarity")
                strikes_issued.append(f"ai_similarity ({sim_score:.0%})")
                logger.warning(f"[ANTICHEAT] {candidate['id']} — STRIKE (ai_sim={sim_score:.3f})")
        except Exception as e:
            logger.error(f"[ANTICHEAT] AI similarity check failed: {e}")

        # ── Check 3: Timing ────────────────────────────────────────────────────
        is_suspicious, timing_detail = check_timing(response_time_s, answer_text)
        if is_suspicious:
            log_cheat_event(candidate["id"], "timing", timing_detail, 0.9)
            strikes = add_strike(candidate["id"], "timing")
            strikes_issued.append(f"timing ({timing_detail.get('response_time_s')}s)")
            logger.warning(f"[ANTICHEAT] {candidate['id']} — STRIKE (timing): {timing_detail}")

        return strikes_issued

    def run_cross_candidate_check(self) -> int:
        """
        Run the expensive O(n²) cross-candidate check.
        Should be run periodically (e.g., after every 50 new candidates), not per-reply.
        Returns number of new copy rings detected.
        """
        from src.database.db import get_all_candidates, log_cheat_event, add_strike

        checker    = CrossCandidateChecker()
        candidates = get_all_candidates()
        rings      = checker.check_all(candidates)

        new_rings = 0
        for ring_info in rings:
            new_rings += 1
            for cid in ring_info["ring"]:
                evidence = {
                    "ring_members":  ring_info["ring"],
                    "ring_size":     ring_info["ring_size"],
                    "question":      ring_info["question"],
                    "similarity":    ring_info["min_similarity"],
                }
                log_cheat_event(cid, "cross_copy", evidence, ring_info["min_similarity"])
                if ring_info["is_ring"]:   # 3+ members = definite copying ring
                    add_strike(cid, "cross_copy")
                    logger.warning(f"[ANTICHEAT] {cid} — STRIKE (cross_copy ring of {ring_info['ring_size']})")

        logger.info(f"[ANTICHEAT] Cross-candidate check: {new_rings} copy rings found.")
        return new_rings


# ═══════════════════════════════════════════════════════════════════════════════
#  Standalone demo — test two texts against each other
# ═══════════════════════════════════════════════════════════════════════════════

def compare_texts(text_a: str, text_b: str) -> Dict:
    """
    Compare two texts and return a similarity report.
    Useful for ad-hoc testing.

    Usage:
        from src.components.anticheat import compare_texts
        result = compare_texts(candidate_answer, ai_generated_answer)
        print(result)
    """
    try:
        embeddings = Embedder.embed([text_a, text_b])
        semantic_sim = cosine_sim(embeddings[0], embeddings[1])
    except Exception:
        tokens_a = set(text_a.lower().split())
        tokens_b = set(text_b.lower().split())
        semantic_sim = len(tokens_a & tokens_b) / max(len(tokens_b), 1)

    phrase_hits_a, phrases_a = check_ai_phrases(text_a)
    phrase_hits_b, phrases_b = check_ai_phrases(text_b)

    return {
        "semantic_similarity":  round(semantic_sim, 4),
        "likely_ai":            semantic_sim >= AI_SIMILARITY_THRESHOLD,
        "ai_phrase_hits_a":     phrase_hits_a,
        "ai_phrase_hits_b":     phrase_hits_b,
        "matched_patterns_a":   phrases_a,
        "verdict": (
            f"{semantic_sim:.0%} similar — {'likely AI-generated' if semantic_sim >= AI_SIMILARITY_THRESHOLD else 'appears human-written'}. "
            f"{'Both texts share ' + str(phrase_hits_a) + ' AI-typical phrases.' if phrase_hits_a else ''}"
        )
    }
