# Report outline (v2)

1. **Abstract** — task, data, four approaches, main result (ruBERT 0.887,
   rules 0.807, TF-IDF 0.786, zero-shot 0.380).
2. **Introduction** — legal modality, actors, deadlines, penalties; why
   Kazakhstan/Russian; contributions.
3. **Related work** — norm classification, legal event extraction, zero-shot NLI
   in low-resource settings.
4. **Data** — AdiletCodex v2.0; filtering; 1,700 sentences / 194 acts; label
   policy; annotation process; κ = 0.953; split table.
5. **Methods** — rules; zero-shot MiniLMv2 with prior correction; TF-IDF +
   LogReg; ruBERT-tiny2.
6. **Evaluation** — macro-F1, per-class, document-level bootstrap, McNemar,
   external test, span metrics.
7. **Results** — main table, per-class table, statistical tests, external test,
   span extraction, error analysis.
8. **Discussion** — why lexical rules are strong; why zero-shot fails; what
   TF-IDF learns; ruBERT trade-offs; label-quality caveats.
9. **Limitations** — LLM labels + partial human audit; 254-row test; heuristic
   spans; Russian only; rare penalties.
10. **Conclusion and future work** — dependency parsing/LLM span extraction;
    more consequence articles for penalties; Kazakh/English transfer.
11. **Reproducibility** — numbered scripts and data provenance.
12. **References** — AdiletCodex citation.
