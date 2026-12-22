"""
utils/skill_matching.py

Decides whether a resume skill satisfies a required skill. Used by both
the rules engine and the resume-score node so the two always agree.

Skills are compared as whole words, never as raw substrings: "Java" must
not satisfy "JavaScript", and "C++" must not satisfy every phrase that
contains the letter "c". Phrases still match in both directions, so
"Python" satisfies "Backend programming (Java or Python)" and
"Python programming" satisfies "Python".
"""

import re

# Names whose meaning depends on punctuation or on neighbouring words.
# Each is rewritten to a single word before splitting, so its parts can't
# match something else ("React" vs "React Native", "R" vs "R&D").
_COMPOUNDS: list[tuple[re.Pattern, str]] = [
    (re.compile(pattern), f" {word} ")
    for pattern, word in [
        (r"(?<!\w)objective[\s-]c(?!\w)", "objectivec"),
        (r"(?<!\w)c\+\+(\d\d)?(?!\w)", "cplusplus"),
        (r"(?<!\w)c#", "csharp"),
        (r"(?<!\w)f#", "fsharp"),
        (r"(?<!\w)(asp)?\.net(?!\w)", "dotnet"),
        (r"(?<!\w)(node|react|vue|next|express|angular)\.js(?!\w)", r"\1js"),
        (r"(?<!\w)react[\s-]native(?!\w)", "reactnative"),
        (r"(?<!\w)java[\s-]script(?!\w)", "javascript"),
        (r"(?<!\w)ci\s*[/&-]\s*cd(?!\w)", "cicd"),
        (r"(?<!\w)r\s*&\s*d(?!\w)", "researchdevelopment"),
        (r"(?<!\w)go[\s-]to[\s-]market(?!\w)", "gotomarket"),
        (r"(?<!\w)c[\s-](suite|level)(?!\w)", r"c\1"),
    ]
]

_ALIASES = {
    "apis": "api",
    "angularjs": "angular",
    "expressjs": "express",
    "golang": "go",
    "js": "javascript",
    "k8s": "kubernetes",
    "nodejs": "node",
    "postgres": "postgresql",
    "reactjs": "react",
    "ts": "typescript",
    "vuejs": "vue",
}

# Knowing the key also demonstrates the value, but not the reverse.
_IMPLIES = {
    "mysql": "sql",
    "postgresql": "sql",
    "sqlite": "sql",
    "reactnative": "react",
}


def _words(skill: str) -> list[str]:
    text = skill.lower()
    for pattern, replacement in _COMPOUNDS:
        text = pattern.sub(lambda m, r=replacement: m.expand(r), text)
    return [_ALIASES.get(word, word) for word in re.findall(r"\w+", text)]


def _contains(phrase: list[str], part: list[str]) -> bool:
    """True if `part` appears in `phrase` as consecutive whole words."""
    size = len(part)
    return any(phrase[i : i + size] == part for i in range(len(phrase) - size + 1))


def skill_satisfies(resume_skill: str, required_skill: str) -> bool:
    have, need = _words(resume_skill), _words(required_skill)
    if not have or not need:
        return False

    implied = [_IMPLIES.get(word, word) for word in have]
    return any(
        _contains(need, candidate) or _contains(candidate, need)
        for candidate in (have, implied)
    )


def split_by_match(
    resume_skills: list, required_skills: list
) -> tuple[list[str], list[str]]:
    """Return (matched, missing) required skills, ignoring blank entries."""
    have = [s for s in resume_skills if isinstance(s, str)]
    matched: list[str] = []
    missing: list[str] = []
    for required in required_skills:
        if not isinstance(required, str) or not required.strip():
            continue
        found = any(skill_satisfies(skill, required) for skill in have)
        (matched if found else missing).append(required)
    return matched, missing
