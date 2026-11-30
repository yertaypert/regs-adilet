"""Shared text handling for the Adilet extraction project."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, TextIO

FOOTNOTE_RE = re.compile(
    r"^\s*(?:сноска|примечание|примечания|footnote|note)\s*(?:[.:]|$)",
    re.IGNORECASE,
)
PURE_EDITORIAL_RE = re.compile(
    r"^\s*(?:"
    r"\(\s*исключен[а-я]*\s*\)"
    r"|примечание\s+изпи[!.]?"
    r"|статья\s+\d+[.\-]?\s*$"
    r")\s*$",
    re.IGNORECASE,
)
ABBREVIATION_RE = re.compile(
    r"(?<!\w)(?:и\s+т\.\s*д|и\s+т\.\s*п|т\.\s*д|т\.\s*п|"
    r"респ|г|гор|ст|пп|п|чч|ч|подп|абз|разд|гл|им|ул|д|см|ср|др)\.(?=\s|$)",
    re.IGNORECASE,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[«„\"(\[А-ЯЁ])")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
ENUMERATION_RE = re.compile(r"^\s*(?:\d+[\-\.]?\d*\)|[а-яё]\)|\d+\.)\s*", re.IGNORECASE)
ACTION_START_RE = re.compile(
    r"^(?:обеспечивать|обеспечивает|предоставлять|предоставляет|"
    r"представлять|представляет|направлять|направляет|принимать|принимает|"
    r"осуществлять|осуществляет|вести|ведет|соблюдать|соблюдает|"
    r"организовывать|организует|проводить|проводит|рассматривать|рассматривает|"
    r"уведомлять|уведомляет|возмещать|возмещает|устанавливать|устанавливает|"
    r"утверждать|утверждает|разрабатывать|разрабатывает)\b",
    re.IGNORECASE,
)


def open_text(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def load_records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object on line {line_number}")
            yield line_number, record


def normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    if not text.strip():
        return []
    marker = "\uE000"
    protected = ABBREVIATION_RE.sub(lambda m: m.group(0)[:-1] + marker, text)
    chunks = SENTENCE_SPLIT_RE.split(protected)
    out: list[str] = []
    for chunk in chunks:
        sentence = chunk.replace(marker, ".").strip()
        if sentence:
            out.append(sentence)
    return out


def split_long_unit(text: str, max_len: int) -> list[str]:
    """Split very long enumerations on semicolons, keeping usable clauses."""
    if len(text) <= max_len:
        return [text]
    parts: list[str] = []
    buffer = ""
    for piece in re.split(r"(?<=;)\s+", text):
        candidate = f"{buffer} {piece}".strip() if buffer else piece.strip()
        if len(candidate) <= max_len:
            buffer = candidate
            continue
        if buffer:
            parts.append(buffer)
        buffer = piece.strip()
    if buffer:
        parts.append(buffer)
    return parts


def strip_leading_editorial_note(text: str) -> tuple[str, str, bool]:
    """Return cleaned text, preprocessing note and pure-editorial flag."""
    if not FOOTNOTE_RE.match(text):
        return text, "", False
    boundaries = list(re.finditer(r"\)\.\s+(?=[А-ЯЁ«])", text))
    if boundaries:
        suffix = text[boundaries[-1].end():].strip()
        if suffix:
            return suffix, "leading_amendment_note_removed", False
    return "", "", True


def is_pure_editorial(text: str) -> bool:
    return bool(PURE_EDITORIAL_RE.match(text)) or bool(FOOTNOTE_RE.match(text))


def has_cyrillic(text: str) -> bool:
    return bool(CYRILLIC_RE.search(text))


def digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(ch.isdigit() for ch in text) / len(text)


def stable_id(*parts: Any) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def looks_like_table(text: str) -> bool:
    if "\n" in text or "\t" in text:
        return True
    if text.count("  ") >= 3:
        return True
    # Long runs of numbers separated by spaces are usually budget tables.
    numeric_tokens = re.findall(r"\b\d[\d\s.,]*\b", text)
    return sum(len(token) for token in numeric_tokens) / max(1, len(text)) > 0.35


def is_enumerated_action(text: str, article_title: str) -> bool:
    heading_duty = bool(re.search(r"обязанност", article_title, re.IGNORECASE))
    return bool(heading_duty and ENUMERATION_RE.match(text) and ACTION_START_RE.search(text))
