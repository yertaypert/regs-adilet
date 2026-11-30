# 13-slide presentation outline (final)

1. **Title** — Extracting legal modality, actors and deadlines from Kazakhstan
   legislation; course and year.
2. **Problem and task** — input, output, four labels, intended users, success
   criteria; why sentence-level extraction is useful.
3. **Data source and shape** — AdiletCodex v2.0, raw JSONL shape (65,807 article
   records / 343 acts), Russian subset (22,112 records), key columns, final
   dataset (1,700 sentences / 194 acts), cleaning, near-duplicate limitation.
4. **Annotation, labels and splits** — label distribution, written policy,
   LLM-assisted annotation, double annotation (κ = 0.953), 9 human-audited rows,
   document-level 70/15/15 split.
5. **Pipeline and preprocessing** — cleaning, sentence filtering, title +
   sentence input, WordPiece, max 256, padding/attention mask; TF-IDF n-grams.
6. **Four approaches** — rules, zero-shot MiniLMv2, TF-IDF + LogReg,
   ruBERT-tiny2; architecture diagram.
7. **Training methodology** — AdamW, LR 2e-5, batch 16, 10 epochs, warmup,
   class weights, label smoothing, early stopping, seeds 42/43/44.
8. **Training evidence** — loss curve, validation macro-F1 curve, best epochs,
   checkpoint selection; hardware and timing.
9. **Results** — ruBERT 0.884, rules 0.804, TF-IDF 0.788, zero-shot 0.384;
   macro-F1 with bootstrap CIs; McNemar tests.
10. **Per-class results and confusion matrix** — per-class F1, ruBERT confusion
    matrix, obligation↔other boundary.
11. **Error analysis** — 31 ruBERT errors vs 51 rule errors; correct and
    incorrect examples.
12. **Spans, external test and demo** — span table, external ranking, terminal
    output from the live demo.
13. **Conclusion** — a small fine-tuned transformer wins; lexical rules remain a
    strong explainable baseline; limitations, ethics and next steps.
