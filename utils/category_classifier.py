"""
Rule-based auto-categorization for uploaded/linked resources.

This is intentionally a transparent keyword + source-type rule engine
(not an ML classifier) so users can see and extend exactly why a document
landed in a given category -- important for an enterprise audit trail.
Swap in an embedding-similarity classifier later without touching callers,
since everything routes through `classify_resource()`.
"""

from __future__ import annotations

from typing import Optional

# Keyword -> category rules, checked against resource name + source type.
# Order matters: first match wins.
_RULES = [
    ("who", "Disease Intelligence"),
    ("ihme", "Disease Intelligence"),
    ("disease burden", "Disease Intelligence"),
    ("clinicaltrials", "Innovation Intelligence"),
    ("clinical trial", "Innovation Intelligence"),
    ("fda", "Innovation Intelligence"),
    ("cdsco", "Innovation Intelligence"),
    ("patent", "Innovation Intelligence"),
    ("annual report", "Competition Intelligence"),
    ("investor presentation", "Competition Intelligence"),
    ("cipla annual", "Competition Intelligence"),
    ("competitor", "Competition Intelligence"),
    ("nppa", "Pricing Intelligence"),
    ("price", "Pricing Intelligence"),
    ("pricing", "Pricing Intelligence"),
    ("api cost", "Pricing Intelligence"),
    ("policy", "Policy Intelligence"),
    ("government scheme", "Policy Intelligence"),
    ("healthcare reform", "Policy Intelligence"),
    ("regulation", "Policy Intelligence"),
    ("gdp", "Macro Intelligence"),
    ("pollution", "Macro Intelligence"),
    ("urbanisation", "Macro Intelligence"),
    ("urbanization", "Macro Intelligence"),
    ("ageing", "Macro Intelligence"),
    ("aging", "Macro Intelligence"),
    ("physician", "Physician Intelligence"),
    ("prescriber", "Physician Intelligence"),
    ("doctor", "Physician Intelligence"),
    ("clinical guideline", "Physician Intelligence"),
    ("market size", "Market Intelligence"),
    ("prescription volume", "Market Intelligence"),
    ("brand ranking", "Market Intelligence"),
]

_SOURCE_TYPE_DEFAULTS = {
    "Government Website": "Policy Intelligence",
    "Medical Journal": "Physician Intelligence",
    "Clinical Guidelines": "Physician Intelligence",
    "News Feed": "Market Intelligence",
    "Annual Report": "Competition Intelligence",
    "Investor Presentation": "Competition Intelligence",
    "Research Paper": "Innovation Intelligence",
}

CATEGORY_TO_FOLDER = {
    "Market Intelligence": "market",
    "Competition Intelligence": "competition",
    "Disease Intelligence": "disease",
    "Innovation Intelligence": "innovation",
    "Pricing Intelligence": "pricing",
    "Policy Intelligence": "policy",
    "Macro Intelligence": "macro",
    "Physician Intelligence": "guidelines",
    "General": "news",
}


def classify_resource(resource_name: str, source_type: str, notes: str = "") -> str:
    """Return the best-guess category for a resource.

    Checks (in order): explicit keyword rules against name+notes, then
    source-type defaults, then falls back to 'General'.
    """
    haystack = f"{resource_name} {notes}".lower()

    for keyword, category in _RULES:
        if keyword in haystack:
            return category

    if source_type in _SOURCE_TYPE_DEFAULTS:
        return _SOURCE_TYPE_DEFAULTS[source_type]

    return "General"


def folder_for_category(category: str) -> str:
    return CATEGORY_TO_FOLDER.get(category, "news")
