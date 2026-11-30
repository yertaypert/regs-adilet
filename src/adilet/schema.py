"""Canonical labels, columns and validation rules for the v2 annotation set."""
from __future__ import annotations

from dataclasses import dataclass

LABELS = ("OBLIGATION", "PROHIBITION", "PERMISSION", "OTHER")
NORMATIVE_LABELS = ("OBLIGATION", "PROHIBITION", "PERMISSION")
CONFIDENCES = ("high", "medium", "low")
REVIEW_STATUSES = ("llm", "double_llm", "human_audited", "adjudicated")

POOL_COLUMNS = [
    "example_id", "doc_id", "doc_type", "title", "lang", "chapter", "section",
    "part", "article_id", "article_no", "article_title", "paragraph_id",
    "paragraph_number", "sentence_index", "text", "paragraph_text",
    "preprocessing_note", "url", "candidate_group", "candidate_cues",
    "label", "actor_text", "deadline_text", "penalty_text",
    "confidence", "rationale", "annotator_notes",
]

ANNOTATION_COLUMNS = [
    "example_id", "doc_id", "doc_type", "title", "lang", "chapter", "section",
    "part", "article_id", "article_no", "article_title", "paragraph_id",
    "paragraph_number", "sentence_index", "text", "paragraph_text",
    "preprocessing_note", "url",
    "label", "actor_text", "deadline_text", "penalty_text",
    "confidence", "rationale",
    "label_source", "review_status", "second_label", "second_confidence",
    "second_rationale", "human_label", "human_notes",
]

SPLIT_COLUMNS = [
    "example_id", "doc_id", "text", "paragraph_text", "article_title",
    "title", "url", "label", "actor_text", "deadline_text", "penalty_text",
    "confidence", "rationale", "review_status",
]

# Exact substring spans must be copied from the sentence. These sentinels are
# allowed instead of an empty cell so that annotators can distinguish "none"
# from "not annotated".
SPAN_NONE = "NONE"
SPAN_IMPLICIT = "IMPLICIT"


@dataclass(frozen=True)
class LabelPolicy:
    name: str
    definition: str
    examples: tuple[str, ...]


POLICY: tuple[LabelPolicy, ...] = (
    LabelPolicy(
        name="PROHIBITION",
        definition=(
            "The provision forbids an actor from doing something, or declares "
            "conduct inadmissible. Includes запрещается, не допускается, "
            "не вправе, prohibitive не может, and explicit запрет."
        ),
        examples=(
            "Запрещается вмешательство в деятельность Национальной гвардии.",
            "Работодатель не вправе требовать от работника выполнения работы, "
            "не обусловленной трудовым договором.",
        ),
    ),
    LabelPolicy(
        name="OBLIGATION",
        definition=(
            "The provision imposes a required action or binding function on an "
            "actor. Includes обязан, должен, подлежит (when it means must be "
            "done), возлагается, обязуется, imperative infinitives, and binding "
            "competence statements such as 'Правительство обеспечивает...'."
        ),
        examples=(
            "Заявление должно содержать сведения, предусмотренные настоящей статьей.",
            "Правительство Республики Казахстан обеспечивает исполнение законодательства.",
        ),
    ),
    LabelPolicy(
        name="PERMISSION",
        definition=(
            "The provision grants a right, legal option, authorization or "
            "discretion. Includes вправе, имеет право, предоставляется право, "
            "разрешается, допускается (when it means is allowed), and permission "
            "может."
        ),
        examples=(
            "Апелляционная жалоба может быть подана в течение пятнадцати суток.",
            "Собственник вправе требовать устранения нарушений.",
        ),
    ),
    LabelPolicy(
        name="OTHER",
        definition=(
            "No independent duty, prohibition or permission is imposed. Includes "
            "definitions, scope, classifications, legal consequences, descriptions, "
            "mere jurisdiction allocation, editorial notes and cross-references."
        ),
        examples=(
            "В настоящем Законе используются следующие основные понятия.",
            "Действие настоящего Закона не распространяется на отношения, "
            "регулируемые другим законом.",
        ),
    ),
)


def validate_label(value: str) -> str:
    value = (value or "").strip().upper()
    if value not in LABELS:
        raise ValueError(f"Unknown label {value!r}; expected one of {LABELS}")
    return value


def validate_span(value: str, sentence: str) -> str | None:
    """Return the span if it is an exact substring, else None.

    NONE / IMPLICIT sentinels are returned unchanged.
    """
    value = (value or "").strip()
    if not value:
        return None
    if value in (SPAN_NONE, SPAN_IMPLICIT):
        return value
    return value if value in sentence else None
