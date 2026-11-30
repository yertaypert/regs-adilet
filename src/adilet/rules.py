"""Rule-based modality baseline and heuristic span extraction.

This is the transparent baseline. It is deliberately lexical and must be tuned
on the validation split only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import SPAN_IMPLICIT, SPAN_NONE

# Order matters: prohibitions are checked before obligations and permissions.
PROHIBITION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bне\s+вправе\b", "не вправе"),
    (r"\bне\s+допускается\b", "не допускается"),
    (r"\bне\s+допускаются\b", "не допускаются"),
    (r"\bне\s+разрешается\b", "не разрешается"),
    (r"\bзапрещается\b", "запрещается"),
    (r"\bзапрещено\b", "запрещено"),
    (r"\bзапрещен(?:а|о|ы)?\b", "запрещено"),
    (r"\bзапрет\w*\b", "запрет"),
    (r"\bне\s+может\s+быть\b", "не может быть"),
    (r"\bне\s+может\s+\w+(?:ть|ться)\b", "не может"),
    (r"\bне\s+могут\s+\w+(?:ть|ться)\b", "не могут"),
)

OBLIGATION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bобязан(?:а|о|ы)?\b", "обязан"),
    (r"\bобязуется\b", "обязуется"),
    (r"\bобязуются\b", "обязуются"),
    (r"\bдолж(?:ен|на|но|ны)\b", "должен"),
    (r"\bподлежит\b", "подлежит"),
    (r"\bподлежат\b", "подлежат"),
    (r"\bвозлагается\b", "возлагается"),
    (r"\bвозлагаются\b", "возлагаются"),
    (r"\bвозложить\b", "возложить"),
    (r"\bнеобходимо\b", "необходимо"),
    (r"\bтребуется\b", "требуется"),
)

IMPERATIVE_START_RE = re.compile(
    r"^\s*(?:обеспечить|утвердить|установить|предусмотреть|принять|"
    r"разработать|организовать|осуществить|внести|представить|"
    r"направить|определить|создать|провести)\b",
    re.IGNORECASE,
)

PERMISSION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bвправе\b", "вправе"),
    (r"\bимеет\s+право\b", "имеет право"),
    (r"\bимеют\s+право\b", "имеют право"),
    (r"\bпредоставляется\s+право\b", "предоставляется право"),
    (r"\bразрешается\b", "разрешается"),
    (r"\bдопускается\b", "допускается"),
    (r"\bдопускаются\b", "допускаются"),
    (r"\bможет\b(?!\s+быть\b)[^.;]{0,120}?\b\w+(?:ть|ться)\b", "может"),
    (r"\bмогут\b(?!\s+быть\b)[^.;]{0,120}?\b\w+(?:ть|ться)\b", "могут"),
)

COMPILED_PROHIBITION = tuple((re.compile(pattern, re.IGNORECASE), label)
                             for pattern, label in PROHIBITION_PATTERNS)
COMPILED_OBLIGATION = tuple((re.compile(pattern, re.IGNORECASE), label)
                            for pattern, label in OBLIGATION_PATTERNS)
COMPILED_PERMISSION = tuple((re.compile(pattern, re.IGNORECASE), label)
                            for pattern, label in PERMISSION_PATTERNS)

# Negative constructions that must not be read as their positive cue.
NOT_A_DUTY_RE = re.compile(r"\bне\s+обязан(?:а|о|ы)?\b", re.IGNORECASE)
NOT_SUBJECT_RE = re.compile(r"\bне\s+подлежит\b", re.IGNORECASE)

_NUMBER_WORD = (
    r"(?:\d+|одного|двух|тр[её]х|четыр[её]х|пяти|шести|семи|восьми|"
    r"девяти|десяти|пятнадцати|двадцати|тридцати|сорока|пятидесяти|"
    r"шестидесяти|девяноста|ста)"
)
DEADLINE_PATTERNS: tuple[str, ...] = (
    r"\b(?:в\s+течение|до\s+истечения)\s+"
    r"(?:года|полугода|месяца|дня|недели|суток)"
    r"(?:\s+(?:с|со|после)\s+[^,;.!?]{1,50})?",
    r"\b(?:в\s+течение|не\s+позднее\s+чем\s+через|не\s+позднее|до\s+истечения)\s+"
    + _NUMBER_WORD
    + r"\s+(?:(?:рабочих|календарных)\s+)?"
    r"(?:дн(?:я|ей)?|месяц(?:а|ев)?|год(?:а|ов)?|лет|час(?:а|ов)?|суток|"
    r"недел(?:и|ь|я|ю)?)"
    r"(?:\s+(?:с|со)\s+(?:даты|дня|момента)\s+[^,;.!?]{1,60})?"
    r"(?:\s+после\s+[^,;.!?]{1,60})?",
    r"\bв\s+срок\s*,\s*не\s+превышающий\s+[^,;.!?]{1,100}",
    r"\bв\s+срок(?:и)?\s+(?:до\s+)?[^,;.!?]{1,80}",
    r"\bпо\s+истечении\s+[^,;.!?]{1,80}",
    r"\b(?:до|не\s+позднее)\s+\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",
    r"\b(?:до|не\s+позднее)\s+\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|"
    r"августа|сентября|октября|ноября|декабря)\s+\d{4}\s*(?:года)?\b",
    r"\b(?:со\s+дня|с\s+даты|с\s+момента)\s+[^,;.!?]{1,120}",
)
COMPILED_DEADLINES = tuple(re.compile(pattern, re.IGNORECASE)
                           for pattern in DEADLINE_PATTERNS)

PENALTY_PATTERNS: tuple[str, ...] = (
    r"\bштраф\w*(?:[^.;]{0,100})?",
    r"\bпен(?:я|и|ей|ю)\w*(?:[^.;]{0,80})?",
    r"\bнеустойк\w*(?:[^.;]{0,80})?",
    r"\bлишени\w+\s+права[^.;]{0,80}",
    r"\bдисциплинарн\w+\s+ответственност\w*[^.;]{0,80}",
    r"\bадминистративн\w+\s+ответственност\w*[^.;]{0,80}",
    r"\bуголовн\w+\s+ответственност\w*[^.;]{0,80}",
    r"\bответственност\w*(?:[^.;]{0,120})?",
)
COMPILED_PENALTIES = tuple(re.compile(pattern, re.IGNORECASE)
                           for pattern in PENALTY_PATTERNS)

ACTOR_CUT_RE = re.compile(
    r"\b(?:не\s+вправе|не\s+допускается|запрещается|запрещено|"
    r"обязан|обязуется|должен|должна|должно|должны|подлежит|подлежат|"
    r"возлагается|вправе|имеет\s+право|имеют\s+право|может|могут)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RulePrediction:
    label: str
    trigger: str
    confidence: str


def _first_match(patterns, text: str) -> re.Match[str] | None:
    for regex, _label in patterns:
        match = regex.search(text)
        if match:
            return match
    return None


def predict_modality(text: str) -> RulePrediction:
    """Return the rule-predicted modality for one sentence."""
    if not text.strip():
        return RulePrediction("OTHER", "", "low")

    # Explicit negative cases that should not trigger a positive cue.
    # "не подлежит возврату/налогообложению/изъятию" is a status statement in
    # the v2 policy, so it is OTHER even when it looks like a prohibition.
    if NOT_SUBJECT_RE.search(text):
        return RulePrediction("OTHER", "не подлежит", "high")
    if NOT_A_DUTY_RE.search(text):
        return RulePrediction("OTHER", "не обязан", "high")

    match = _first_match(COMPILED_PROHIBITION, text)
    if match:
        return RulePrediction("PROHIBITION", match.group(0), "high")

    if IMPERATIVE_START_RE.search(text):
        return RulePrediction("OBLIGATION", "imperative", "medium")

    match = _first_match(COMPILED_OBLIGATION, text)
    if match:
        return RulePrediction("OBLIGATION", match.group(0), "high")

    match = _first_match(COMPILED_PERMISSION, text)
    if match:
        confidence = "high" if "прав" in match.group(0).lower() else "medium"
        return RulePrediction("PERMISSION", match.group(0), confidence)

    return RulePrediction("OTHER", "", "low")


def extract_deadline(text: str) -> str:
    for regex in COMPILED_DEADLINES:
        match = regex.search(text)
        if match:
            return match.group(0).strip(" ,;:—-")
    return SPAN_NONE


def extract_penalty(text: str) -> str:
    for regex in COMPILED_PENALTIES:
        match = regex.search(text)
        if match:
            return match.group(0).strip(" ,;:—-")
    return SPAN_NONE


DATIVE_ACTOR_RE = re.compile(
    r"^\s*На\s+(.+?)\s+(?:возлагается|возлагаются|распространяется|"
    r"распространяются|налагается|налагаются)\b",
    re.IGNORECASE,
)


def extract_actor(text: str, label: str) -> str:
    if label == "OTHER":
        return SPAN_NONE
    dative = DATIVE_ACTOR_RE.match(text)
    if dative:
        return dative.group(1).strip(" ,;:—-()\"«»")
    match = ACTOR_CUT_RE.search(text)
    if not match:
        return SPAN_IMPLICIT
    prefix = text[:match.start()].strip(" ,;:—-()\"«»")
    if not prefix:
        return SPAN_IMPLICIT
    # Keep the right-most noun phrase-ish span, up to 8 words.
    words = prefix.split()
    actor = " ".join(words[-8:]).strip(" ,;:—-()\"«»")
    return actor or SPAN_IMPLICIT


def extract_all(text: str) -> dict[str, str]:
    prediction = predict_modality(text)
    return {
        "label": prediction.label,
        "trigger": prediction.trigger,
        "confidence": prediction.confidence,
        "actor_text": extract_actor(text, prediction.label),
        "deadline_text": extract_deadline(text),
        "penalty_text": extract_penalty(text),
    }
