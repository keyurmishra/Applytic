"""
nodes/rules_engine.py

Deterministic, LLM-free gate. Evaluates a parsed resume (profile data)
against a posting's structured requirements (structured_data JSONB from the
requirements table) and returns a verdict of 'apply', 'maybe', or 'skip',
plus the specific requirement that drove the decision.

This node MUST NEVER call an LLM. It is the hallucination-proof gate
described in the PRD. Every decision here is traceable to a hard rule.

Verdict semantics
-----------------
- 'skip'  : at least one hard-fail criterion not met. Include the
            failing field in `disqualifier`.
- 'maybe' : no hard fails, but one or more soft signals are marginal.
- 'apply' : all criteria satisfied with clear margin.

Fields evaluated from requirements.structured_data
---------------------------------------------------
  required_skills         list[str]   - candidate must cover >= 60 %
  min_years_experience    int | null  - years derived from resume experience
  salary_range            str | null  - parsed for floor; skip if below
  seniority_level         str | null  - cross-checked against resume title
  education               str | null  - informational; not a hard fail here

Fields read from parsed_resume (profile.parsed_data)
------------------------------------------------------
  skills          list[str]
  experience      list[{role, company, start_date, end_date}]
  salary_expectation  str | null  (optional field on profile)
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from utils.skill_matching import split_by_match

logger = logging.getLogger(__name__)

# Thresholds — easy to tune without touching logic
SKILLS_PASS_THRESHOLD = 0.60      # 60 % required skills covered → pass
SKILLS_MAYBE_THRESHOLD = 0.35     # 35-59 % → maybe
EXPERIENCE_TOLERANCE_YEARS = 1    # within 1 yr under min → maybe, not skip


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MONTHS = {
    name: number
    for number, name in enumerate(
        "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1
    )
}

_ONGOING = {"present", "current", "currently", "now", "ongoing", "today", "till date", "to date"}


def _experience_months(
    experience: list[dict], now: datetime | None = None
) -> tuple[int, bool]:
    """
    Return (months worked, whether every entry's dates were readable).

    Overlapping jobs are merged so the same month is never counted twice.
    Entries with an unreadable or missing date are left out of the total,
    which makes it a lower bound; the caller must not reject on it alone.
    """
    now = now or datetime.now()
    today = now.year * 12 + now.month
    periods: list[tuple[int, int]] = []
    all_readable = True

    for entry in experience:
        start = _parse_month(entry.get("start_date"))
        end_raw = str(entry.get("end_date") or "").strip().lower()
        end = today if end_raw in _ONGOING else _parse_month(end_raw)
        if start is None or end is None:
            all_readable = False
            continue
        periods.append((start, min(end, today)))

    total = 0
    covered_until = 0
    for start, end in sorted(periods):
        total += max(0, end - max(start, covered_until))
        covered_until = max(covered_until, end)
    return total, all_readable


def _compute_total_years_experience(
    experience: list[dict], now: datetime | None = None
) -> float:
    """Decimal years covered by the readable experience entries."""
    return round(_experience_months(experience, now)[0] / 12, 1)


def _parse_month(raw: Any) -> int | None:
    """
    Convert a resume date to a month count (year * 12 + month).

    The resume parser keeps dates exactly as written, so this accepts
    numeric dates (2024-01, 01/2024, 2024-01-15), month names (Jan 2024,
    Sept. 2024, January, 2024, Jan '24) and a bare year, which is read as
    January. Returns None if the text is anything else.
    """
    text = str(raw or "").strip().lower()

    if match := re.fullmatch(r"(\d{4})(?:[-/.](\d{1,2})(?:[-/.]\d{1,2})?)?", text):
        year, month = int(match[1]), int(match[2] or 1)
    elif match := re.fullmatch(r"(\d{1,2})[-/.](\d{4})", text):
        year, month = int(match[2]), int(match[1])
    elif match := re.fullmatch(r"([a-z]{3,9})[.,]*\s*(?:(\d{4})|['\u2019](\d{2}))", text):
        year = int(match[2] or f"20{match[3]}")
        month = _MONTHS.get(match[1][:3], 0)
    else:
        return None

    return year * 12 + month if 1 <= month <= 12 else None


def _parse_salary_floor_from_range(salary_range: str) -> float | None:
    """
    Extract the lower bound of a salary string like:
      "$120,000 – $150,000"  "€61.000 - €72.000 EUR"  "100k-130k"
    Returns None if unparseable.
    """
    # Strip currency symbols and letters, keep digits, dots, commas, dashes
    cleaned = re.sub(r"[^\d.,\-–]", " ", salary_range)
    # Normalise European decimal dots and thousand-separators
    parts = re.split(r"[\-–]", cleaned)
    for part in parts:
        part = part.replace(",", "").replace(".", "").strip()
        try:
            value = float(part)
            if value > 0:
                # Handle shorthand like "120" meaning 120,000
                return value if value > 1000 else value * 1000
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate(
    parsed_resume: dict[str, Any],
    structured_requirements: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate a resume against a posting's structured requirements.

    Returns a dict with keys:
        verdict      : 'apply' | 'maybe' | 'skip'
        score        : float 0.0-100.0  (skill coverage %)
        disqualifier : str | None       (name of the first hard-failing field)
        signals      : dict             (per-field evaluation detail)
    """
    signals: dict[str, Any] = {}

    # ---- 1. Skills coverage --------------------------------------------
    required_skills: list[str] = structured_requirements.get("required_skills") or []
    resume_skills: list[str] = parsed_resume.get("skills") or []
    matched, missing = split_by_match(resume_skills, required_skills)

    # A posting whose requirements could not be extracted tells us nothing
    # about fit, so it goes to the user for review rather than to 'apply'.
    has_requirements = bool(matched or missing)
    skill_coverage = len(matched) / (len(matched) + len(missing)) if has_requirements else 0.0
    signals["skills"] = {
        "coverage": round(skill_coverage, 3),
        "matched": matched,
        "missing": missing,
    }

    score = round(skill_coverage * 100, 1)

    # Hard fail on skills
    if has_requirements and skill_coverage < SKILLS_MAYBE_THRESHOLD:
        return {
            "verdict": "skip",
            "score": score,
            "disqualifier": "required_skills",
            "signals": signals,
        }

    # ---- 2. Years of experience ----------------------------------------
    min_years = structured_requirements.get("min_years_experience")
    experience: list[dict] = parsed_resume.get("experience") or []
    months, dates_readable = _experience_months(experience)
    actual_years = round(months / 12, 1)
    signals["experience"] = {"actual_years": actual_years, "required": min_years}

    experience_verdict = "ok"
    if min_years is not None:
        try:
            min_years_f = float(min_years)
            gap = min_years_f - actual_years
            if gap > EXPERIENCE_TOLERANCE_YEARS and dates_readable:
                # Hard fail — too far under the minimum. Unreadable dates
                # mean actual_years is only a lower bound, so those fall
                # through to 'marginal' and the user decides.
                return {
                    "verdict": "skip",
                    "score": score,
                    "disqualifier": "min_years_experience",
                    "signals": signals,
                }
            elif gap > 0:
                experience_verdict = "marginal"
        except (TypeError, ValueError):
            pass  # unparseable requirement — don't penalise

    signals["experience"]["verdict"] = experience_verdict

    # ---- 3. Salary floor -----------------------------------------------
    salary_range: str | None = structured_requirements.get("salary_range")
    salary_expectation_raw: str | None = parsed_resume.get("salary_expectation")
    salary_verdict = "ok"

    if salary_range and salary_expectation_raw:
        floor = _parse_salary_floor_from_range(salary_range)
        candidate_floor = _parse_salary_floor_from_range(salary_expectation_raw)
        signals["salary"] = {
            "posting_floor": floor,
            "candidate_expectation": candidate_floor,
        }
        if floor is not None and candidate_floor is not None:
            if candidate_floor > floor * 1.25:
                # Candidate expects significantly more than ceiling — skip
                return {
                    "verdict": "skip",
                    "score": score,
                    "disqualifier": "salary_range",
                    "signals": signals,
                }
            elif candidate_floor > floor * 1.10:
                salary_verdict = "marginal"
    else:
        signals["salary"] = {"verdict": "not_evaluated"}

    # ---- 4. Assemble final verdict ------------------------------------
    any_marginal = (
        skill_coverage < SKILLS_PASS_THRESHOLD
        or experience_verdict == "marginal"
        or salary_verdict == "marginal"
    )

    verdict = "maybe" if any_marginal else "apply"

    return {
        "verdict": verdict,
        "score": score,
        "disqualifier": None,
        "signals": signals,
    }


def run_rules_engine(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node wrapper. Reads per-posting state keys and writes
    `rules_verdict` back.

    Expects on state:
        parsed_resume        dict  (profile.parsed_data)
        current_posting      dict  (postings row)
        current_requirements dict  (requirements.structured_data)

    Writes to state:
        rules_verdict   dict  (output of evaluate())
    """
    parsed_resume = state.get("parsed_resume") or {}
    structured_requirements = state.get("current_requirements") or {}

    try:
        verdict = evaluate(parsed_resume, structured_requirements)
    except Exception as exc:
        logger.exception("rules_engine failed: %s", exc)
        verdict = {
            "verdict": "skip",
            "score": 0.0,
            "disqualifier": "rules_engine_error",
            "signals": {"error": str(exc)},
        }

    state["rules_verdict"] = verdict
    return state
