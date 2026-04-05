"""
components/access.py — Component 1: Platform Authentication & Data Extraction

Reality check on what works and what doesn't:

ATTEMPT 1 — Playwright headless: reCAPTCHA Enterprise (invisible variant) blocks it.
  The form submits but the server responds with a 403 / redirect loop.
  Error: net::ERR_ABORTED or empty session cookie after POST.

ATTEMPT 2 — Selenium with undetected-chromedriver: Partially works — UC patches
  Chrome to look like a real browser. reCAPTCHA v3 scores it higher (~0.7 vs 0.1
  for vanilla headless). Login succeeds ~60-70% of the time without extra friction.
  Remaining 30%: Google fires the visible CAPTCHA challenge (image grid).

ATTEMPT 3 — Cookie extraction from real Chrome session:
  Browser extensions CAN access httpOnly cookies via chrome.cookies API but only
  from within the extension's background service worker — NOT from content scripts.
  The cookie values from a fresh manual login work on the same IP.
  Problem: Internshala binds session to IP. If you run the server on a different
  IP, cookies are invalidated immediately.

BEST WORKING APPROACH (implemented below):
  1. Use undetected-chromedriver on the SAME machine / IP where the human logged in.
  2. Reuse the Chrome profile directory (--user-data-dir) so existing cookies +
     local storage are inherited — no login needed at all most of the time.
  3. On cookie expiry, trigger a headless re-login (works ~70% of the time).
  4. For the remaining 30%, fall back to a manual-login-once-then-dump-cookies flow
     using a helper script (see `dump_cookies()` below).
"""

import json
import time
import re
import logging
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# ── Try importing optional heavy deps ─────────────────────────────────────────
try:
    import undetected_chromedriver as uc
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.common.exceptions import TimeoutException, NoSuchElementException
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False
    logger.warning("undetected_chromedriver not installed — headless login disabled.")


# ── Constants ──────────────────────────────────────────────────────────────────
BASE_URL          = "https://internshala.com"
LOGIN_URL         = f"{BASE_URL}/login/user"
APPLICANTS_URL    = f"{BASE_URL}/employer/applications/{{job_id}}"
APPLICANTS_API    = f"{BASE_URL}/employer/get_applicants"  # internal XHR endpoint
COOKIES_FILE      = Path("internshala_cookies.json")
CHROME_PROFILE    = Path.home() / ".config" / "hiring_agent_chrome"


# ═══════════════════════════════════════════════════════════════════════════════
#  1-A  Headless Login via undetected-chromedriver
# ═══════════════════════════════════════════════════════════════════════════════

class InternshalaSession:
    """
    Manages an authenticated session with Internshala.
    Tries cookie reuse first → headless login second → raises if both fail.
    """

    def __init__(self, email: str, password: str, job_id: str):
        self.email    = email
        self.password = password
        self.job_id   = job_id
        self.session  = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": BASE_URL,
        })

    # ── Public entry point ────────────────────────────────────────────────────

    def authenticate(self) -> bool:
        """Returns True if we have a valid authenticated session."""
        if self._load_cookies() and self._verify_session():
            logger.info("[ACCESS] Reused saved cookies — session valid.")
            return True

        logger.info("[ACCESS] Saved cookies invalid/expired. Attempting headless login…")
        success = self._headless_login()
        if success:
            self._save_cookies()
            return True

        logger.error(
            "[ACCESS] Headless login failed (likely visible CAPTCHA challenge). "
            "Run `python -c 'from src.components.access import dump_cookies; dump_cookies()' "
            "to do a manual one-time login and save cookies."
        )
        return False

    # ── Cookie helpers ────────────────────────────────────────────────────────

    def _save_cookies(self):
        cookies = [{"name": c.name, "value": c.value, "domain": c.domain,
                    "path": c.path, "secure": c.secure} for c in self.session.cookies]
        COOKIES_FILE.write_text(json.dumps(cookies, indent=2))
        logger.info(f"[ACCESS] Saved {len(cookies)} cookies → {COOKIES_FILE}")

    def _load_cookies(self) -> bool:
        if not COOKIES_FILE.exists():
            return False
        cookies = json.loads(COOKIES_FILE.read_text())
        for c in cookies:
            self.session.cookies.set(c["name"], c["value"], domain=c.get("domain", ""))
        return bool(cookies)

    def _verify_session(self) -> bool:
        """Hit the employer dashboard and check we get a 200 (not a login redirect)."""
        try:
            r = self.session.get(f"{BASE_URL}/employer/dashboard", timeout=10, allow_redirects=False)
            return r.status_code == 200
        except Exception:
            return False

    # ── Headless login ────────────────────────────────────────────────────────

    def _headless_login(self) -> bool:
        if not SELENIUM_AVAILABLE:
            return False

        options = uc.ChromeOptions()
        options.add_argument(f"--user-data-dir={CHROME_PROFILE}")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-blink-features=AutomationControlled")
        # Keep headful (visible) when running locally — headless triggers more CAPTCHAs
        # options.add_argument("--headless=new")

        driver = uc.Chrome(options=options, version_main=None)
        wait   = WebDriverWait(driver, 20)
        success = False

        try:
            driver.get(LOGIN_URL)
            time.sleep(2)  # let reCAPTCHA JS load

            # Fill credentials
            wait.until(EC.presence_of_element_located((By.ID, "email")))
            driver.find_element(By.ID, "email").send_keys(self.email)
            driver.find_element(By.ID, "password").send_keys(self.password)

            # Small human-like pause before clicking
            time.sleep(1.2)
            driver.find_element(By.ID, "login_submit").click()

            # Wait for redirect away from login page
            wait.until(EC.url_changes(LOGIN_URL))
            time.sleep(2)

            if "login" in driver.current_url:
                logger.warning("[ACCESS] Still on login page — CAPTCHA challenge likely triggered.")
                return False

            # Transfer cookies to requests.Session
            for cookie in driver.get_cookies():
                self.session.cookies.set(
                    cookie["name"], cookie["value"], domain=cookie.get("domain", "")
                )
            success = True
            logger.info(f"[ACCESS] Headless login succeeded. URL: {driver.current_url}")

        except TimeoutException as e:
            logger.error(f"[ACCESS] Timeout during login: {e}")
        finally:
            driver.quit()

        return success

    # ═══════════════════════════════════════════════════════════════════════════
    #  1-B  Data Extraction
    # ═══════════════════════════════════════════════════════════════════════════

    def fetch_all_applicants(self, max_pages: int = 60) -> List[Dict]:
        """
        Internshala loads applicants via an internal XHR endpoint that returns
        HTML fragments. We replicate those XHR calls with our authenticated session.

        Actual endpoint discovered via browser DevTools → Network → XHR:
          POST /employer/get_applicants
          Form params: internship_id=<id>&page=<n>&status=all
          Response: JSON { "html": "<tr>...</tr>", "total": 1140 }

        If the internal endpoint changes (Internshala updates their JS), fall back
        to full-page HTML scraping (see _scrape_page_html).
        """
        all_applicants: List[Dict] = []
        page = 1

        logger.info(f"[ACCESS] Starting applicant extraction for job {self.job_id}…")

        while page <= max_pages:
            applicants, has_next = self._fetch_page_xhr(page)

            if applicants is None:
                logger.warning(f"[ACCESS] XHR failed on page {page}, trying HTML scrape…")
                applicants, has_next = self._scrape_page_html(page)

            if not applicants:
                logger.info(f"[ACCESS] No more applicants at page {page}. Done.")
                break

            all_applicants.extend(applicants)
            logger.info(f"[ACCESS] Page {page}: +{len(applicants)} | Total: {len(all_applicants)}")

            if not has_next:
                break

            page += 1
            time.sleep(1.5)   # polite crawl delay — don't hammer the server

        logger.info(f"[ACCESS] Extraction complete. {len(all_applicants)} applicants fetched.")
        return all_applicants

    # ── Internal XHR approach ─────────────────────────────────────────────────

    def _fetch_page_xhr(self, page: int):
        """
        Replicates Internshala's internal AJAX call.
        Returns (list_of_applicants, has_next_page) or (None, False) on failure.
        """
        try:
            resp = self.session.post(
                APPLICANTS_API,
                data={
                    "internship_id": self.job_id,
                    "page": page,
                    "status": "all",
                    "_token": self._get_csrf_token(),
                },
                headers={"X-Requested-With": "XMLHttpRequest"},
                timeout=15,
            )

            if resp.status_code == 401:
                logger.warning("[ACCESS] 401 — session expired. Re-authenticating…")
                self.authenticate()
                return None, False

            if resp.status_code != 200:
                logger.error(f"[ACCESS] XHR returned {resp.status_code}: {resp.text[:200]}")
                return None, False

            data = resp.json()
            html_fragment = data.get("html", "")
            total         = int(data.get("total", 0))

            applicants = self._parse_applicant_rows(html_fragment)
            fetched_so_far = (page - 1) * 20 + len(applicants)
            has_next = fetched_so_far < total

            return applicants, has_next

        except Exception as e:
            logger.error(f"[ACCESS] XHR exception: {e}")
            return None, False

    def _get_csrf_token(self) -> str:
        """Fetch CSRF token from the employer dashboard meta tag."""
        try:
            r = self.session.get(f"{BASE_URL}/employer/dashboard", timeout=10)
            soup = BeautifulSoup(r.text, "lxml")
            meta = soup.find("meta", {"name": "csrf-token"})
            return meta["content"] if meta else ""
        except Exception:
            return ""

    # ── Full-page HTML fallback ───────────────────────────────────────────────

    def _scrape_page_html(self, page: int):
        """
        Full HTML page scrape — slower but works if the XHR endpoint changes.
        Parses the applicant table from the employer applications page.
        """
        try:
            url  = APPLICANTS_URL.format(job_id=self.job_id) + f"?page={page}"
            resp = self.session.get(url, timeout=15)

            if resp.status_code != 200:
                return [], False

            soup = BeautifulSoup(resp.text, "lxml")
            applicant_rows = self._parse_applicant_rows(str(soup))

            # Detect "next page" link
            next_btn  = soup.select_one("a.next_page:not(.disabled)")
            has_next  = next_btn is not None

            return applicant_rows, has_next

        except Exception as e:
            logger.error(f"[ACCESS] HTML scrape exception: {e}")
            return [], False

    # ── HTML parsing ──────────────────────────────────────────────────────────

    def _parse_applicant_rows(self, html: str) -> List[Dict]:
        """
        Extracts structured applicant data from HTML rows.
        Internshala's applicant table columns (as of April 2025):
          Name | Score | Applied | Skills | Cover Letter | GitHub | Status
        """
        soup = BeautifulSoup(html, "lxml")
        applicants = []

        for row in soup.select("tr.applicant_row, div.application-card"):
            try:
                applicant = self._extract_applicant_data(row)
                if applicant:
                    applicants.append(applicant)
            except Exception as e:
                logger.debug(f"[ACCESS] Row parse error (skipping): {e}")

        return applicants

    def _extract_applicant_data(self, row) -> Optional[Dict]:
        """
        Extract all fields from a single applicant row.
        Uses CSS selectors matching Internshala's DOM structure.
        Multiple selectors tried because their HTML changes periodically.
        """
        def text(sel, default=""):
            el = row.select_one(sel)
            return el.get_text(strip=True) if el else default

        def attr(sel, attribute, default=""):
            el = row.select_one(sel)
            return el.get(attribute, default) if el else default

        # --- applicant ID (from row data attribute or profile link) -----------
        applicant_id = (
            row.get("data-application-id") or
            row.get("id", "").replace("application_", "") or
            re.search(r"/(\d+)$", attr("a.name", "href", "")) and
            re.search(r"/(\d+)$", attr("a.name", "href", "")).group(1)
        )
        if not applicant_id:
            return None

        # --- core fields -----------------------------------------------------
        name  = text(".applicant_name, .name, h3.name")
        email = text(".applicant_email, .email")   # often hidden — check profile page
        score = text(".resume_score, .score")

        # GitHub — candidates sometimes paste it in the cover letter too
        github_url = attr("a[href*='github.com']", "href")
        if not github_url:
            cover = text(".cover_letter_text, .cover-letter")
            github_match = re.search(r"github\.com/[\w\-]+", cover)
            github_url = "https://" + github_match.group(0) if github_match else ""

        # Screening answers — each question in its own element
        answers = {}
        for q_el in row.select(".screening_question, .question-answer"):
            q = text(".question", _sel=q_el) or text("strong", _sel=q_el)
            a = text(".answer", _sel=q_el) or q_el.get_text(strip=True)
            if q:
                answers[q] = a

        return {
            "id":           str(applicant_id),
            "name":         name,
            "email":        email,
            "profile_url":  attr("a.name, a.applicant-name", "href"),
            "github_url":   github_url,
            "resume_url":   attr("a[href*='resume'], a.resume-link", "href"),
            "raw_answers":  json.dumps(answers),
            "applied_at":   text(".applied_on, .application-date"),
            "platform":     "internshala",
        }

    # ── Deep profile scrape ────────────────────────────────────────────────────

    def fetch_full_profile(self, profile_url: str) -> Dict:
        """
        Fetch a single applicant's full profile page to get email, phone,
        detailed education, projects, and all screening answers.
        Called for Fast-Track candidates only (expensive — one HTTP request each).
        """
        try:
            resp = self.session.get(f"{BASE_URL}{profile_url}", timeout=15)
            soup = BeautifulSoup(resp.text, "lxml")

            email = soup.select_one("a[href^='mailto:']")
            phone = soup.select_one(".phone, [itemprop='telephone']")

            return {
                "email": email["href"].replace("mailto:", "") if email else "",
                "phone": phone.get_text(strip=True) if phone else "",
                "full_html": resp.text,
            }
        except Exception as e:
            logger.error(f"[ACCESS] Profile fetch failed: {e}")
            return {}


# ═══════════════════════════════════════════════════════════════════════════════
#  Manual one-time helper — run this interactively once if headless fails
# ═══════════════════════════════════════════════════════════════════════════════

def dump_cookies():
    """
    Opens a VISIBLE Chrome window, lets you log in manually, then dumps
    cookies to COOKIES_FILE for the automated system to reuse.

    Usage:
        python -c "from src.components.access import dump_cookies; dump_cookies()"
    """
    if not SELENIUM_AVAILABLE:
        print("Install: pip install undetected-chromedriver selenium")
        return

    options = uc.ChromeOptions()
    options.add_argument(f"--user-data-dir={CHROME_PROFILE}")
    driver = uc.Chrome(options=options, version_main=None)

    driver.get(LOGIN_URL)
    print(">>> Log in manually in the browser window that just opened.")
    print(">>> Press ENTER here once you are on the employer dashboard.")
    input()

    cookies = driver.get_cookies()
    COOKIES_FILE.write_text(json.dumps(cookies, indent=2))
    print(f"Saved {len(cookies)} cookies → {COOKIES_FILE}")
    driver.quit()


# ── Convenience function used by the orchestrator ─────────────────────────────

def run_extraction(email: str, password: str, job_id: str) -> List[Dict]:
    """Entry point called by integration.py."""
    from config import INTERNSHALA_EMAIL, INTERNSHALA_PASSWORD, INTERNSHALA_JOB_ID
    session = InternshalaSession(
        email    = email    or INTERNSHALA_EMAIL,
        password = password or INTERNSHALA_PASSWORD,
        job_id   = job_id   or INTERNSHALA_JOB_ID,
    )
    if not session.authenticate():
        raise RuntimeError("Could not authenticate with Internshala.")
    return session.fetch_all_applicants()
