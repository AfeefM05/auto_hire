"""
components/engagement.py — Component 3: Multi-Round Email Conversations

Architecture:
  Gmail API (OAuth2) ← we control the inbox
  Every 3 minutes: poll for new candidate replies
  For each reply: generate a contextual response using an LLM
  Thread tracking: gmail_thread_id stored per candidate — all replies stay in one thread

Round flow:
  Round 0 → system sends Round 1 question (technical challenge)
  Round 1 reply received → evaluate → send Round 2 (deeper follow-up)
  Round 2 reply received → evaluate → invite to live call OR send rejection
  
Design principle: Every email should reference something SPECIFIC the candidate wrote.
  Bad:  "Thanks for your response! Here is your next question:"
  Good: "You mentioned you used Redis for the rate-limiting — interesting choice.
         Walk me through how you handled cache invalidation when the token bucket resets."
"""

import base64
import json
import re
import time
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, List

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    GMAIL_CREDENTIALS_JSON, GMAIL_TOKEN_JSON, GMAIL_SENDER_ADDRESS,
    GMAIL_POLL_INTERVAL_S, LLM_MODEL, COMPANY_NAME, ROLE_NAME, ROUND1_QUESTION,
    OPENAI_API_KEY
)

logger = logging.getLogger(__name__)

# ── Gmail OAuth bootstrap ─────────────────────────────────────────────────────
try:
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    GMAIL_AVAILABLE = True
except ImportError:
    GMAIL_AVAILABLE = False
    logger.warning("google-api-python-client not installed — Gmail disabled.")

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def get_gmail_service():
    if not GMAIL_AVAILABLE:
        raise RuntimeError("Install: pip install google-api-python-client google-auth-oauthlib")

    creds = None
    token_path = Path(GMAIL_TOKEN_JSON)

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(GMAIL_CREDENTIALS_JSON, SCOPES)
            creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json())

    return build("gmail", "v1", credentials=creds)


# ═══════════════════════════════════════════════════════════════════════════════
#  LLM Response Generator
# ═══════════════════════════════════════════════════════════════════════════════

def generate_contextual_response(
    candidate: Dict,
    candidate_reply: str,
    conversation_history: List[Dict],
    current_round: int
) -> str:
    """
    Uses an LLM to generate a recruiter response that:
    - References something specific the candidate wrote
    - Asks a follow-up that goes one layer deeper
    - Stays in character as a human recruiter (no AI tells)
    - Advances the interview to the right next step
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
    except ImportError:
        return _fallback_response(candidate, candidate_reply, current_round)

    # Build conversation history for context
    history_text = "\n\n".join([
        f"{'[RECRUITER]' if e['direction']=='sent' else '[CANDIDATE]'}: {e['body'][:500]}"
        for e in conversation_history[-6:]   # last 3 exchanges
    ])

    round_instructions = {
        1: """You are evaluating depth of technical understanding.
              Extract ONE specific claim or tool the candidate mentioned.
              Ask them to go one level deeper — "you said X, how exactly did you handle Y?"
              If their answer is vague, ask for a concrete example.
              If they submitted code or a link, acknowledge it specifically.""",
        2: """This is the final email round before a live call decision.
              Test for ownership: ask them to describe a time they went beyond what was asked.
              Or: present a short hypothetical edge case related to something they mentioned.
              End by telling them you'll be in touch about next steps within 24-48 hours.""",
    }

    prompt = f"""You are a senior recruiter at {COMPANY_NAME} hiring for {ROLE_NAME}.
You are evaluating a candidate through email. Keep your email SHORT (max 150 words).
Be human, direct, and conversational — not corporate HR.

CANDIDATE NAME: {candidate.get('name', 'Candidate')}
CURRENT ROUND: {current_round}

CONVERSATION SO FAR:
{history_text}

CANDIDATE'S LATEST REPLY:
{candidate_reply}

YOUR TASK FOR THIS ROUND:
{round_instructions.get(current_round, round_instructions[1])}

RULES:
- Start with a 1-sentence acknowledgment that mentions something SPECIFIC they wrote
- Do NOT use phrases like "great response!", "Thank you for sharing", "I appreciate"
- Do NOT use bullet points
- End with exactly ONE clear question or one clear next step
- Write in first person, informal tone
- Maximum 150 words

Write the email body only (no subject line, no "Dear X," salutation):"""

    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.7,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"[ENGAGE] LLM error: {e}")
        return _fallback_response(candidate, candidate_reply, current_round)


def _fallback_response(candidate: Dict, reply: str, round_: int) -> str:
    """Rule-based fallback when LLM is unavailable."""
    name = candidate.get("name", "").split()[0] or "there"
    if round_ == 1:
        return (
            f"Thanks for the detailed response. You touched on some interesting points — "
            f"I'd like to dig deeper into one. Can you walk me through the exact steps "
            f"you took when things broke down? What did you try first, and what finally worked?"
        )
    return (
        f"Appreciate the follow-up. Before we move to a call, one last thing: "
        f"describe a situation where you went beyond the stated requirements of a task — "
        f"what made you do it, and what happened as a result?"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Email Sender
# ═══════════════════════════════════════════════════════════════════════════════

class EmailEngine:

    def __init__(self):
        self.service = get_gmail_service()

    def send_round1(self, candidate: Dict) -> Optional[str]:
        """Send the first outreach email. Returns gmail_thread_id or None."""
        subject = f"[{COMPANY_NAME}] {ROLE_NAME} — Quick Technical Challenge"
        body = f"""Hi {candidate.get('name', '').split()[0] or 'there'},

We reviewed your application and want to learn more about how you think and build.

{ROUND1_QUESTION.strip()}

Reply to this email with your response. No word limit — but don't pad it.
We read every word.

— {COMPANY_NAME} Hiring Team"""

        return self._send_email(
            to=candidate["email"],
            subject=subject,
            body=body,
            thread_id=None   # new thread
        )

    def send_followup(self, candidate: Dict, body: str, subject: str = None) -> Optional[str]:
        """Send a follow-up within the existing thread."""
        if not subject:
            subject = f"Re: [{COMPANY_NAME}] {ROLE_NAME} — Quick Technical Challenge"

        return self._send_email(
            to=candidate["email"],
            subject=subject,
            body=body,
            thread_id=candidate.get("gmail_thread_id")
        )

    def send_rejection(self, candidate: Dict) -> Optional[str]:
        body = f"""Hi {candidate.get('name', '').split()[0] or 'there'},

Thanks for taking the time to go through our process.

After reviewing your responses, we've decided to move forward with other candidates
whose experience is a closer match to what we need right now.

We may reach out in the future if a better-fit role opens up.

Best,
{COMPANY_NAME} Hiring Team"""

        return self._send_email(
            to=candidate["email"],
            subject=f"Re: [{COMPANY_NAME}] {ROLE_NAME} Application Update",
            body=body,
            thread_id=candidate.get("gmail_thread_id")
        )

    def send_invite(self, candidate: Dict) -> Optional[str]:
        body = f"""Hi {candidate.get('name', '').split()[0] or 'there'},

Based on your responses, we'd like to move you forward to a live conversation.

Please pick a slot that works for you:
  • https://calendly.com/your-link  (30-min technical call)

Looking forward to it.

— {COMPANY_NAME} Hiring Team"""

        return self._send_email(
            to=candidate["email"],
            subject=f"Re: [{COMPANY_NAME}] {ROLE_NAME} — Next Steps",
            body=body,
            thread_id=candidate.get("gmail_thread_id")
        )

    def _send_email(self, to: str, subject: str, body: str,
                    thread_id: Optional[str] = None) -> Optional[str]:
        try:
            msg = MIMEMultipart()
            msg["To"]      = to
            msg["From"]    = GMAIL_SENDER_ADDRESS
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))

            raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
            payload = {"raw": raw}
            if thread_id:
                payload["threadId"] = thread_id

            result = self.service.users().messages().send(
                userId="me", body=payload
            ).execute()

            tid = result.get("threadId")
            logger.info(f"[ENGAGE] Sent email to {to} (thread: {tid})")
            return tid

        except Exception as e:
            logger.error(f"[ENGAGE] Send failed to {to}: {e}")
            return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Inbox Poller
# ═══════════════════════════════════════════════════════════════════════════════

class InboxPoller:
    """
    Polls Gmail for new candidate replies and triggers the response pipeline.
    Runs in a loop — called by the scheduler in integration.py.
    """

    def __init__(self):
        self.service = get_gmail_service()
        self.engine  = EmailEngine()
        self._processed_message_ids = set()

    def poll_and_respond(self):
        """
        Main polling loop iteration.
        1. Fetch unread emails in the hiring label
        2. Match each to a candidate by thread ID
        3. Check for cheating
        4. Generate and send contextual response
        5. Log everything
        """
        from src.database.db import get_all_candidates, log_email, get_conversation
        from src.components.anticheat import AntiCheatEngine

        anticheat = AntiCheatEngine()
        messages  = self._fetch_unread_replies()

        for msg in messages:
            if msg["id"] in self._processed_message_ids:
                continue

            try:
                thread_id = msg["threadId"]
                body, received_at = self._extract_body(msg["id"])

                if not body:
                    continue

                # Find candidate by thread ID
                candidate = self._find_candidate_by_thread(thread_id)
                if not candidate:
                    logger.warning(f"[ENGAGE] Unknown thread {thread_id} — skipping.")
                    continue

                # Calculate response time
                last_sent = self._get_last_sent_time(candidate["id"])
                response_time_s = None
                if last_sent:
                    response_time_s = int((received_at - last_sent).total_seconds())

                # Log the incoming email
                log_email(
                    candidate_id=candidate["id"],
                    direction="received",
                    round_=candidate["current_round"],
                    subject="(reply)",
                    body=body,
                    gmail_message_id=msg["id"],
                    gmail_thread_id=thread_id,
                    response_time_s=response_time_s,
                )

                # Anti-cheat check on reply
                flags = anticheat.check_response(candidate, body, response_time_s)
                if flags:
                    logger.warning(f"[ENGAGE] Cheat flags for {candidate['id']}: {flags}")
                    if candidate["strikes"] >= 3:
                        self._mark_as_read(msg["id"])
                        self._processed_message_ids.add(msg["id"])
                        continue   # eliminated — don't respond

                # Decide next action
                next_round = candidate["current_round"] + 1
                history    = get_conversation(candidate["id"])

                if next_round > 2 or candidate["tier"] == "Reject":
                    # After round 2 or poor quality — invite or reject
                    if candidate["total_score"] >= 55:
                        self.engine.send_invite(candidate)
                        self._update_status(candidate["id"], "closed", next_round)
                    else:
                        self.engine.send_rejection(candidate)
                        self._update_status(candidate["id"], "closed", next_round)
                else:
                    # Generate and send next round question
                    response_body = generate_contextual_response(
                        candidate, body, history, next_round
                    )
                    thread_id_out = self.engine.send_followup(candidate, response_body)

                    log_email(
                        candidate_id=candidate["id"],
                        direction="sent",
                        round_=next_round,
                        subject="(follow-up)",
                        body=response_body,
                        gmail_thread_id=thread_id_out or thread_id,
                    )
                    self._update_status(candidate["id"], "awaiting_reply", next_round)

                self._mark_as_read(msg["id"])
                self._processed_message_ids.add(msg["id"])
                time.sleep(0.5)   # rate limit

            except Exception as e:
                logger.error(f"[ENGAGE] Error processing message {msg.get('id')}: {e}")

    # ── Gmail helpers ─────────────────────────────────────────────────────────

    def _fetch_unread_replies(self) -> List[Dict]:
        """Fetch unread messages sent TO our hiring address."""
        try:
            result = self.service.users().messages().list(
                userId="me",
                q=f"to:{GMAIL_SENDER_ADDRESS} is:unread -from:{GMAIL_SENDER_ADDRESS}",
                maxResults=50
            ).execute()
            return result.get("messages", [])
        except Exception as e:
            logger.error(f"[ENGAGE] Inbox poll failed: {e}")
            return []

    def _extract_body(self, message_id: str):
        """Returns (plain_text_body, received_datetime)."""
        try:
            msg = self.service.users().messages().get(
                userId="me", id=message_id, format="full"
            ).execute()

            # Parse timestamp
            ts_ms = int(msg.get("internalDate", 0))
            received_at = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)

            # Walk MIME parts for text/plain
            payload = msg.get("payload", {})
            body = self._get_plain_text(payload)

            # Strip quoted previous emails (lines starting with ">")
            clean_lines = [l for l in body.splitlines() if not l.startswith(">")]
            body = "\n".join(clean_lines).strip()

            return body, received_at

        except Exception as e:
            logger.error(f"[ENGAGE] Extract body failed: {e}")
            return "", datetime.now(timezone.utc)

    def _get_plain_text(self, payload: Dict) -> str:
        """Recursive MIME walker to find text/plain part."""
        if payload.get("mimeType") == "text/plain":
            data = payload.get("body", {}).get("data", "")
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="ignore")

        for part in payload.get("parts", []):
            result = self._get_plain_text(part)
            if result:
                return result

        return ""

    def _mark_as_read(self, message_id: str):
        try:
            self.service.users().messages().modify(
                userId="me", id=message_id,
                body={"removeLabelIds": ["UNREAD"]}
            ).execute()
        except Exception:
            pass

    def _find_candidate_by_thread(self, thread_id: str) -> Optional[Dict]:
        from src.database.db import get_all_candidates
        for c in get_all_candidates():
            if c.get("gmail_thread_id") == thread_id:
                return c
        return None

    def _get_last_sent_time(self, candidate_id: str) -> Optional[datetime]:
        from src.database.db import get_conversation
        history = get_conversation(candidate_id)
        sent = [e for e in history if e["direction"] == "sent" and e.get("sent_at")]
        if not sent:
            return None
        return datetime.fromisoformat(sent[-1]["sent_at"].replace("Z", "+00:00"))

    def _update_status(self, candidate_id: str, status: str, round_: int):
        from src.database.db import get_conn
        with get_conn() as conn:
            conn.execute(
                "UPDATE candidates SET conversation_status=?, current_round=? WHERE id=?",
                (status, round_, candidate_id)
            )


# ═══════════════════════════════════════════════════════════════════════════════
#  Bulk initial outreach — called once per scoring run
# ═══════════════════════════════════════════════════════════════════════════════

def send_initial_outreach(candidates: List[Dict], tiers: List[str] = None):
    """
    Sends Round 1 emails to all candidates in specified tiers.
    Default: Fast-Track and Standard only.
    """
    from src.database.db import log_email, get_conn

    if tiers is None:
        tiers = ["Fast-Track", "Standard"]

    engine = EmailEngine()
    to_contact = [c for c in candidates if c.get("tier") in tiers
                  and not c.get("eliminated") and c.get("email")]

    logger.info(f"[ENGAGE] Sending Round 1 to {len(to_contact)} candidates…")

    for c in to_contact:
        try:
            thread_id = engine.send_round1(c)
            if thread_id:
                log_email(c["id"], "sent", 0, f"[{COMPANY_NAME}] Round 1", ROUND1_QUESTION, gmail_thread_id=thread_id)
                with get_conn() as conn:
                    conn.execute(
                        "UPDATE candidates SET gmail_thread_id=?, conversation_status=?, current_round=1, last_contacted_at=datetime('now') WHERE id=?",
                        (thread_id, "awaiting_reply", c["id"])
                    )
            time.sleep(2)   # don't burst 300 emails at once
        except Exception as e:
            logger.error(f"[ENGAGE] Failed to send to {c.get('email')}: {e}")
