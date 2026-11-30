# Annotation guide v2 — Russian legal modality and spans

This guide is the single source of truth for the v2 dataset. Every annotator
(LLM or human) must follow it. The unit is **one sentence** from AdiletCodex
(`text`). Use `paragraph_text` and `article_title` when the sentence is a
fragment.

## Output contract

Return one JSON object per input row, in the same order, with exactly these
fields:

```json
{"example_id":"...","label":"OBLIGATION","actor_text":"...","deadline_text":"NONE","penalty_text":"NONE","confidence":"high","rationale":"..."}
```

Rules:

- `label` is one of `OBLIGATION`, `PROHIBITION`, `PERMISSION`, `OTHER`.
- `actor_text`, `deadline_text`, `penalty_text` must be **exact substrings** of
  `text`, or the sentinel `NONE`, or `IMPLICIT` for an unnamed actor.
- `confidence` is `high`, `medium`, or `low`.
- `rationale` is one short sentence (max 25 words).
- Do not add fields. Do not wrap the output in markdown fences.

## Label decision tree

Apply these questions in order to the **main legal effect** of the sentence:

1. **Does it forbid an actor from doing something?** → `PROHIBITION`
   (`запрещается`, `не допускается`, `не вправе`, prohibitive `не может`,
   `запрет`).
2. **Does it impose a required action or binding function on an actor?** →
   `OBLIGATION` (`обязан`, `должен`, `подлежит` when it means must be done,
   `возлагается`, `обязуется`, imperative infinitive, binding competence
   statements such as `Правительство обеспечивает...`).
3. **Does it grant a right, legal option, authorization or discretion?** →
   `PERMISSION` (`вправе`, `имеет право`, `предоставляется право`,
   `разрешается`, `допускается` when it means is allowed, permission `может`).
4. **Otherwise** → `OTHER` (definitions, scope, classifications, legal
   consequences, descriptions, mere jurisdiction allocation, editorial notes,
   cross-references).

If a sentence contains more than one modality, choose the one that creates the
primary legal effect on the main actor, and say so in `rationale`.

## What counts as OBLIGATION in this project

Binding functions count. A provision such as `Правительство Республики
Казахстан обеспечивает исполнение законодательства` is `OBLIGATION` because it
assigns a required function to a state body. A provision that merely allocates
jurisdiction without requiring action (`К ведению ... относится ...`) is
`OTHER`.

A requirement on a document's content (`Заявление должно содержать ...`) is
`OBLIGATION`; the actor is `IMPLICIT` because the document is not an actor.

## Hard cases

| Cue | Label | Reason |
|---|---|---|
| `не вправе` | `PROHIBITION` | forbids conduct |
| `не обязан` | `OTHER` | absence of a duty, not a duty |
| `не подлежит возврату` | `OTHER` | legal status/consequence |
| `не подлежит изъятию` | `OTHER` | status of property; no actor is forbidden |
| `может быть + participle` | `OTHER` unless it grants a named actor an option | possibility/description |
| `может + infinitive` | `PERMISSION` if the actor has a legal option | discretion |
| `вправе требовать` | `PERMISSION` | a right, not a duty |
| `обязан обеспечить` | `OBLIGATION` | duty |
| `влечет ответственность` | `OTHER` | legal consequence; annotate `penalty_text` |
| `К полномочиям ... относятся` | `OTHER` | allocation/classification |
| `Правительство обеспечивает` | `OBLIGATION` | binding function |
| `подлежит опубликованию` | `OBLIGATION` | must be published |
| `признаются ничтожными` | `OTHER` | legal consequence |
| `в соответствии с ...` | `OTHER` unless the sentence imposes a duty | cross-reference |

Additional rules:

- An impersonal prohibition (`Запрещается вмешательство ...`) is
  `PROHIBITION`; `actor_text` is `IMPLICIT`.
- A prohibition whose subject is a thing or a term (`Срок ... не может
  превышать ...`) is `PROHIBITION`; the actor is `IMPLICIT`.
- A sentence that only states eligibility (`Гидом может являться только
  гражданин ...`) is `OTHER`; it restricts status, not conduct.
- Definitions (`... является ...`, `... понимается ...`) are `OTHER`.
- A sentence that lists punishment for a violation is `OTHER`; still copy the
  sanction into `penalty_text`.
- If the subject is in the previous sentence and is not repeated, use
  `IMPLICIT`. Do not guess an actor that is not in the text.
- Do not label based on `candidate_group` or `candidate_cues`. They are
  sampling metadata and are deliberately not shown to annotators.

## Span rules

### `actor_text`

The entity that bears the duty, prohibition, or right.

- Copy the exact noun phrase, including modifiers: `Энергоснабжающие
  организации`, `Субъекты общественного контроля`, `Правительство Республики
  Казахстан`.
- Do not include the modal verb or the action: not `организации не вправе`, only
  `организации`.
- If the actor is unnamed, generic, or only implied: `IMPLICIT`.
- If the label is `OTHER`: `NONE`.
- If several actors share the duty, copy the main one and mention the others in
  `rationale`.

### `deadline_text`

The explicit time limit attached to the main action.

- Copy the full temporal phrase, including the preposition and any anchor:
  `в течение пятнадцати рабочих дней`, `не позднее 1 января 2027 года`,
  `в течение тридцати календарных дней с даты получения уведомления`.
- If there is no explicit time limit: `NONE`.
- Do not convert to a normalized date. Copy the text.

### `penalty_text`

The explicit sanction or liability phrase.

- Copy the sanction phrase: `штраф`, `пеня`, `неустойка`, `лишение права`,
  `дисциплинарную ответственность педагога`, `ответственность,
  установленную законами Республики Казахстан`.
- If there is no explicit sanction: `NONE`.
- `влечет ответственность` is a consequence, but the sanction phrase is still
  annotated in `penalty_text`.

## Confidence

- `high`: explicit cue, clear actor, unambiguous label.
- `medium`: implicit duty, `может` ambiguity, mixed modalities, long
  enumeration, fragment that needs context.
- `low`: genuinely unclear; still choose a label and explain why in `rationale`.
  These rows will be reviewed first.

## Common mistakes to avoid

1. Labeling `не подлежит` as `OBLIGATION` just because it contains `подлежит`.
2. Labeling `не обязан` as `OBLIGATION`.
3. Treating every `может` as `PERMISSION`.
4. Treating a competence list as `OTHER` when it imposes a binding function.
5. Copying a paraphrased actor or deadline instead of an exact substring.
6. Using the sampling group as a label.
7. Labeling a definition as `OBLIGATION` because it contains `обеспечивает`.
8. Forgetting to annotate the penalty in a `влечет ответственность` sentence.

## Few-shot examples

The canonical examples are in
`data/annotations/few_shot_examples.jsonl`. Read them before annotating. They
cover explicit and implicit duties, prohibitions, permissions, definitions,
legal consequences, status statements, penalties and deadlines.
