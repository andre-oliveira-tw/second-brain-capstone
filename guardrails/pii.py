import re
from dataclasses import dataclass, field

_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone_br": re.compile(r"\b(?:\+55\s?)?(?:\(?\d{2}\)?\s?)(?:9\s?)?\d{4}[-\s]?\d{4}\b"),
    "cpf": re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
}

_REPLACEMENTS = {
    "email": "[EMAIL]",
    "phone_br": "[PHONE]",
    "cpf": "[CPF]",
    "credit_card": "[CARD]",
}


@dataclass
class PIIResult:
    cleaned: str
    found: list[str] = field(default_factory=list)


def scrub(text: str) -> PIIResult:
    found: list[str] = []
    cleaned = text
    for name, pattern in _PATTERNS.items():
        if pattern.search(cleaned):
            found.append(name)
            cleaned = pattern.sub(_REPLACEMENTS[name], cleaned)
    return PIIResult(cleaned=cleaned, found=found)
