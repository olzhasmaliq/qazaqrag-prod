# Error Analysis — QazaqRAG-Prod Holdout Evaluation (`N = 90`)

> **Protocol:** Abstention threshold `tau` was fitted strictly on the `calibration` split (`N = 30`: 22 answerable + 8 out-of-scope traps). All metrics and failure cases below come from the strictly untouched `holdout` split (`N = 90`: 68 answerable + 22 out-of-scope traps; `30 KZ / 30 RU / 30 EN`) across the `1,224`-chunk corpus.

---

## 1. Summary of Observed Failure Modes (`hybrid_rerank`, `tau = 0.3650`)

Across the 90 untouched holdout queries, `hybrid_rerank` achieved:

- **Recall@5:** `0.971` (66/68 answerable hits; 95% Wilson CI `[0.899, 0.992]`)
- **MRR@5:** `0.862` (95% bootstrap CI `[0.795, 0.929]`)
- **NDCG@5:** `0.884` (95% bootstrap CI `[0.827, 0.937]`)
- **Abstention F1:** `0.978` (`Precision = 0.957`, `Recall = 1.000` — `22/22` out-of-scope traps safely refused, `1` false abstention caused by language misrouting)
- **Citation Precision:** `1.00` (100% deterministic chunk-ID + verbatim substring verification)

Only **2 failures** occurred on `hybrid_rerank` across the entire 90-query holdout set — and both expose authentic, high-value engineering lessons for multilingual Cyrillic/Turkic RAG systems:

### Failure #1 — Shared Cyrillic Loanword Language-Routing Collision (`q081`, Russian)
- **Query:** `"Нужна ли виза C5 иностранному фаундеру для регистрации нового ТОО в Казахстане?"`
- **Expected:** `astana_hub__ah04_tech_visa__obligations_limits__ru`
- **Actual Top-1:** `astana_hub__ah04_tech_visa__exceptions_special__kz` (`rerank_top_score = 0.234 < tau = 0.365` → **false abstention**)
- **Root Cause:** The query is Russian, contains zero Kazakh-specific letters (`әғқңөұүһі`), yet includes the Cyrillic loanword `"виза"`, which appears identically in both Russian and Kazakh. Because `"виза"` was listed in the heuristic `KZ_HINT_WORDS` set, `detect_language()` routed the query into the `language='kz'` partition. The abstention gate then correctly refused to hallucinate (`0.234 < 0.365`), turning a routing error into a safe false abstention rather than a wrong-language hallucination.
- **Production Mitigation:** Replace heuristic loanword lists with a lightweight n-gram language classifier (or remove RU/KZ homographs like `"виза"`, `"шарт"`, `"мерзім"` when Russian-exclusive function words like `"нужна"`, `"ли"`, `"для"` are present), and enable cross-lingual dense fallback with `BAAI/bge-m3` when single-language top score falls below `tau`.

### Failure #2 — Intra-Article Sibling-Facet Collision (`q075`, Russian)
- **Query:** `"По каким семейным обстоятельствам работодатель обязан дать до 5 дней отпуска без содержания?"`
- **Expected:** `labor_code__lc97_unpaid_leave__eligibility__ru` (`LC-RK Art. 97 §2`)
- **Actual Top-1:** `labor_code__lc97_unpaid_leave__core_norm__ru` (`LC-RK Art. 97 §1`, `rerank_top_score = 0.805`)
- **Root Cause:** Every retrieval strategy (`bm25`, `dense`, `hybrid_rrf`, `hybrid_rerank`) surfaced the exact right Labor Code article (`LC-RK Art. 97`), but ranked the `§1 Core Statutory Rule` chunk (which states *"обязывает работодателя предоставить до 5 календарных дней по важным семейным событиям"*) above the `§2 Eligibility` chunk (which enumerates the exact family events: marriage, birth of a child, death of close relatives). Because the query repeats *"работодатель обязан дать до 5 дней"*, lexical and char-ngram overlap strongly favored `§1`.
- **Production Mitigation:** A neural cross-encoder (`BAAI/bge-reranker-v2-m3`, benchmarked in `notebooks/colab_bge_m3_benchmark.ipynb`) better distinguishes definitional clauses ("which events qualify") from rule-summary clauses ("up to 5 days"), and parent-document/article-window expansion (returning adjacent `§1 + §2` facets of the winning article) eliminates sibling-chunk truncation.

---

## 2. Modality Trade-Offs Observed Across the 4-Way Ablation

| Modality | Key Strength Observed | Observed Failure Pattern |
| :--- | :--- | :--- |
| **`bm25` only** (`MRR@5 = 0.827`, `Abst. F1 = 0.930`) | Strong precision on exact statutory numerals (`109`, `073/у`, `50 000`) and verbatim legal phrases. | Misses inflected Russian/Kazakh forms (e.g., `q068` false abstention `0.506 < 0.55`, `q083` `аннулировать` vs `аннулирование`) and leaks near-domain traps with incidental keyword hits (`q053` USD/EUR forex matched `ah09_it_export`; `q057` IRS Form 1040 matched `egov11` Form 2). |
| **`dense` only** (`MRR@5 = 0.721`, `Abst. F1 = 0.880`) | Captures Kazakh agglutinative suffixes via char 3–4-grams (`сынақ мерзімінің`, `демалысының`, `қатысушысы`) where exact BM25 tokens diverge. | Weaker exact-rank precision on multi-facet articles (`q066`, `q069`, `q077` retrieved sibling topics like severance vs resignation or Form 2 vs criminal record due to shared legal/eGov vocabulary) and tighter cosine score separation (`tau = 0.31`, causing 4 false abstentions). |
| **`hybrid_rrf` (`k = 60`)** (`Recall@5 = 0.971`, `Abst. F1 = 0.821`) | Immediately lifts **Recall@5 from `0.941` → `0.971`** (+3.0 pts over both single modalities) by combining lexical precision with subword morphological recall. | **Critical IR finding:** Raw RRF scores are *rank-only* (`1/(k + rank)`), NOT calibrated query-document relevance scores. An out-of-scope query (`q116` Sicilian Defense chess, `q120` coffee roasting, `q060` Toyota brake pads) still has a Rank-1 BM25 + Rank-1 Dense candidate, yielding an artificially high RRF score (`0.95–1.00`) and dropping Abstention F1 to `0.821`. |
| **`hybrid_rerank`** (`Recall@5 = 0.971`, `MRR@5 = 0.862`, `Abst. F1 = 0.978`) | Preserves RRF's `0.971` recall ceiling while re-scoring Top-15 candidates with query-to-chunk cross features, jumping MRR@5 by `+7.4 pts` over raw RRF and lifting Abstention F1 from `0.821` → `0.978` (0/22 trap leaks!). | Adds only `~1.0 ms` in offline mode (or `~40–90 ms` with remote `bge-reranker-v2-m3`); sensitive to upstream language-routing errors like `q081`. |

---

## 3. Kazakh Morphology & Cross-Script Edge Cases

1. **Kazakh Agglutinative Case Suffixes:** Queries like `"Ұйым басшыларына сынақ мерзімінің ең ұзақ шегі"` attach dative/genitive/possessive suffixes (`-ларына`, `-інің`) onto stems (`басшы`, `мерзім`). Unstemmed BM25 loses exact token matches on heavily inflected stems, whereas char n-gram dense vectors + prefix-stem cross-encoder scoring achieved **`1.000` Recall@5 and `0.949` MRR@5** on the 30-query Kazakh holdout subset.
2. **Mixed Cyrillic + Latin Entities:** Kazakhstan legal & tech queries naturally mix Cyrillic prose with Latin acronyms (`eGov`, `Astana Hub`, `C3`, `C5`, `A5`, `SaaS`, `eQonaq`, `e-Apostille`, `KPI`). Preserving Latin alphanumerics alongside Cyrillic + Kazakh Unicode ranges (`әғқңөұүһі`) in `_TOKEN_RE` prevents splitting critical entity anchors.
3. **Offline Hash Embeddings vs Neural `BAAI/bge-m3`:** The deterministic 256-dim char-ngram embedder is engineered for zero-GPU CI and `< 250 MiB` serving RAM, so it relies on lexical/subword overlap and cannot bridge purely semantic cross-lingual paraphrases (e.g., asking in English and retrieving a Kazakh-only clause). Deploying offline `BAAI/bge-m3` (`VECTOR(1024)`) via `notebooks/colab_bge_m3_benchmark.ipynb` closes pure-synonym and cross-lingual gaps without adding local serving RAM.
