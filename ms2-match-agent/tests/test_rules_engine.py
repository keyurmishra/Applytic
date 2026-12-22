"""Tests for the deterministic apply / maybe / skip gate."""

from datetime import datetime

import pytest

from nodes.rules_engine import _compute_total_years_experience, evaluate
from nodes.skill_matcher import match_skills

NOW = datetime(2026, 7, 1)


def job(start, end):
    return {"role": "Engineer", "company": "Acme", "start_date": start, "end_date": end}


def verdict_for(skills, required, experience=(), min_years=None):
    return evaluate(
        {"skills": list(skills), "experience": list(experience)},
        {"required_skills": list(required), "min_years_experience": min_years},
    )


# --- Skill matching --------------------------------------------------------

@pytest.mark.parametrize(
    "resume_skill, required_skill",
    [
        ("Java", "JavaScript"),
        ("JavaScript", "Java"),
        ("C++", "Docker"),
        ("C++", "C#"),
        ("C", "C++"),
        ("R", "React"),
        ("R", "R&D experience"),
        ("Go", "Django"),
        ("Go", "Go-to-market strategy"),
        ("React", "React Native"),
        ("SQL", "NoSQL"),
        ("++", "Rust"),
        ("", "Python"),
    ],
)
def test_unrelated_skills_do_not_match(resume_skill, required_skill):
    result = verdict_for([resume_skill], [required_skill])
    assert result["signals"]["skills"]["missing"] == [required_skill]
    assert result["verdict"] == "skip"


@pytest.mark.parametrize(
    "resume_skill, required_skill",
    [
        ("python", "Python"),
        ("Python", "Backend programming (Java, Kotlin, Scala, or Python)"),
        ("Python programming", "Python"),
        ("C++", "C++17 or C++"),
        ("C#", "C#/.NET"),
        ("Node.js", "NodeJS"),
        ("React.js", "React"),
        ("React Native", "React"),
        ("CI/CD", "CI/CD pipelines"),
        ("PostgreSQL", "SQL"),
        ("REST APIs", "REST API design"),
        ("Data analysis", "Data-analysis"),
    ],
)
def test_related_skills_match(resume_skill, required_skill):
    result = verdict_for([resume_skill], [required_skill])
    assert result["signals"]["skills"]["matched"] == [required_skill]
    assert result["verdict"] == "apply"


@pytest.mark.parametrize(
    "covered, expected", [(1, "skip"), (2, "maybe"), (3, "apply"), (5, "apply")]
)
def test_verdict_follows_skill_coverage(covered, expected):
    required = ["Python", "Docker", "Kubernetes", "Kafka", "Terraform"]
    assert verdict_for(required[:covered], required)["verdict"] == expected


@pytest.mark.parametrize("required", [[], [None], ["  "]])
def test_posting_without_requirements_is_never_an_automatic_apply(required):
    result = verdict_for(["Python"], required)
    assert result["verdict"] == "maybe"
    assert result["score"] == 0.0


def test_resume_score_uses_the_same_matching_as_the_verdict():
    state = {
        "parsed_resume": {"skills": ["Java", "React.js"]},
        "parsed_job": {"required_skills": ["JavaScript", "React"]},
    }
    result = match_skills(state)
    assert result["matched_skills"] == ["React"]
    assert result["missing_skills"] == ["JavaScript"]
    assert result["match_score"] == 50.0


# --- Experience ------------------------------------------------------------

@pytest.mark.parametrize(
    "start, end",
    [
        ("2024-01", "2026-01"),
        ("01/2024", "01/2026"),
        ("Jan 2024", "Jan 2026"),
        ("January, 2024", "January, 2026"),
        ("Jan. 2024", "Jan. 2026"),
        ("Jan '24", "Jan '26"),
        ("2024", "2026"),
        ("2024-01-15", "2026-01-15"),
        ("2024/01", "2026/01"),
    ],
)
def test_common_date_formats(start, end):
    assert _compute_total_years_experience([job(start, end)], NOW) == 2.0


def test_sept_abbreviation():
    assert _compute_total_years_experience([job("Sept 2024", "Sept 2025")], NOW) == 1.0


@pytest.mark.parametrize("end", ["Present", "current", "Ongoing", "Till date"])
def test_current_job_counts_until_today(end):
    assert _compute_total_years_experience([job("Jul 2024", end)], NOW) == 2.0


def test_overlapping_jobs_are_counted_once():
    jobs = [job("01/2024", "01/2026"), job("01/2024", "01/2026")]
    assert _compute_total_years_experience(jobs, NOW) == 2.0


def test_partly_overlapping_and_separate_jobs():
    jobs = [
        job("01/2025", "01/2026"),
        job("01/2020", "01/2021"),
        job("07/2024", "07/2025"),
    ]
    assert _compute_total_years_experience(jobs, NOW) == 2.5


@pytest.mark.parametrize(
    "end, expected", [("01/2024", "apply"), ("06/2023", "maybe"), ("01/2022", "skip")]
)
def test_minimum_experience(end, expected):
    result = verdict_for(["Python"], ["Python"], [job("01/2020", end)], min_years=4)
    assert result["verdict"] == expected


def test_no_experience_is_a_skip_when_years_are_required():
    result = verdict_for(["Python"], ["Python"], [], min_years=3)
    assert result["verdict"] == "skip"
    assert result["disqualifier"] == "min_years_experience"


@pytest.mark.parametrize("start, end", [("a while ago", "Present"), ("2020", "unclear"), ("2020", "")])
def test_unreadable_dates_ask_for_review_instead_of_rejecting(start, end):
    result = verdict_for(["Python"], ["Python"], [job(start, end)], min_years=3)
    assert result["verdict"] == "maybe"
    assert result["disqualifier"] is None
