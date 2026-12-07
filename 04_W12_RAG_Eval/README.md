# Woche 12 · Tokens, Embeddings, Knowledge Graph und Evaluation (AP02 Teil 2)

Vorlesung vom 30.11.2026 (Jasmin Heierli), zwei Teile: **Tokenization and Embedding: Getting the Right Evidence into
the Answer** und **Improving RAG Systems**. Roter Faden: *Similarity is not relevance or support.*

Hier liegt nur, was gegenüber Woche 11 **neu** ist. Chunking, Cosine, Top-k, Grounding-Prompt, Verweigerung und
Belegprüfung stehen in `../03_W11_LLM_RAG/`.

## Was hier liegt

| Ordner / Datei | Inhalt | Braucht Modell/API |
|---|---|---|
| `Original_ZHAW/RAG_and_embeddings/` | Originalübung «Tokens, Embeddings and Retrieval» (Kopie von `nilsm0123/RAG-and-embeddings`), dazu `RAG-and-embeddings_Loesung.ipynb` mit allen TODOs gelöst und erklärt | ja (Hugging Face, DeepInfra) |
| `Original_ZHAW/RAG_graphs_and_eval/` | Originalübung «Knowledge Graph and Evaluation» (Kopie von `nilsm0123/RAG-graphs-and-eval`), dazu `RAG-graphs-and-eval_Loesung.ipynb` | ja (Google, OpenAI) |
| `Uebungen_offline/` | `W12_Uebungen.ipynb` und `W12_Loesungen.ipynb`: 50 Aufgaben in 10 Stufen, mit denselben Quellen wie die Originale, **ohne** Modellaufruf | nein |
| `W12_Rezepte.ipynb` | 25 Code-Rezepte (R01–R25) mit Stichwörtern für Ctrl+F | nein |
| `../Probepruefungen/AP02_P3_Graph_Eval/` | Probeprüfung P3, 40 Punkte, mit Musterlösung | nein |

## Was in W12 neu ist (und wo es geübt wird)

| Thema | Original | Übung | Rezept |
|---|---|---|---|
| Tokens, Tokenizer (WordPiece `##`, SentencePiece `▁`), Modellwahl | Embeddings TODO 2 | 1.1, 1.2 | R01 |
| Token-Limit `max_seq_length`, Truncation, Chunk-Grösse | Embeddings TODO 1 | 1.3 | R02 |
| One-Hot vs. Embedding, Bedeutung aus Kontext | Slides Teil 1 | 1.4, K1–K3 | R03 |
| Cosine, Euklid (L2), Manhattan (L1), Normierung | Slides Teil 1/2 | 2.1–2.3 | R04 |
| SentenceTransformer + FAISS, Index und Chunks speichern/laden | Embeddings Schritte 4–5 | 3.1, 3.2 | R05, R06 |
| Retriever reparieren (Shape, Normierung, `[0]`, `k > ntotal`) | Embeddings TODO 3 | 3.3, 3.4, FJ4 | R07 |
| Proben (direct, paraphrase, german, out_of_scope), UMAP deuten | Embeddings TODO 4, 5 | 4.1, 4.3 | R08 |
| Distance Thresholding | Slides Teil 2 | 4.2 | R09 |
| Knowledge Graph (networkx), `predecessors`/`successors`, Graph-Filter + Vektorsuche | Graphs TODO 1 | 5.1–5.6, FJ2, FJ3 | R10–R12 |
| hit@k, precision@k, recall@k, Konfigurationen vergleichen | Graphs TODO 3 · Slides | 6.1, 6.3, 6.4, FJ1 | R13, R14 |
| Eval-Fragen generieren, Query Rewrite | Graphs TODO 2, 4 | 6.2 | R15, R24 |
| Hybrid Search, HyDE/Query Expansion, Subquestions, Reranking, ANN | Slides Teil 2 | 7.1–7.4 | R16–R18, R25 |
| System-/User-Message, DeepInfra-Aufruf reparieren, Folgefrage mit Verlauf | Embeddings TODO 6a–c | 8.1–8.4, FJ5, FJ7 | R19, R20 |
| Decision Model mit `choice`, Abgleich mit menschlichen Labels | Graphs TODO 5 | 9.1–9.3, FJ6 | R21, R22 |
| Evidence Log, vier Verdicts | Slides Teil 2 | 9.4 | R23 |

## Wie offline geübt wird: Daten und Attrappen

Die Quellen sind **echt**: die fünf Esports-Berichte (`es_*`) und die vier Abstimmungsbüchlein mit
`initiatives.json` (`ab_*`). Die Chunks entstehen mit demselben Splitter wie im Original.

**Simuliert** sind die Vektoren, die Token-Beispiele, die «generierten» Eval-Fragen, Rewrites, HyDE-Texte,
Cross-Encoder-Scores, Chat-Antworten und Urteile des Decision Models. Die Vektoren haben wenige lesbare Dimensionen
(Stichwortzählung über ein festes Vokabular plus vier Rest-Dimensionen) statt 384 bzw. 3072. Rechnungen wie
Normierung, Skalarprodukt, Top-k und FAISS sind dieselben wie mit echten Vektoren.

`Uebungen_offline/attrappen.py` ersetzt, was im Original ein Modell oder eine API braucht, **mit derselben
Schnittstelle**: `SimEmbedder.encode(...)` (statt `SentenceTransformer`), `FakeChatClient.chat.completions.create(...)`
(statt DeepInfra), `fake_post(...)` (statt `requests.post` an die Decisions API) und `tokens_schaetzen(...)` (statt
eines echten Tokenizers). Darum funktioniert der Code der Original-TODOs offline unverändert, auch die typischen
Fehler (`message=` statt `messages=` gibt denselben `TypeError`).

**Hinweis zu `networkx`:** Es ist neu in `requirements.txt`. Falls es an der Prüfung fehlt, zeigen Übung 5.5 und
Rezept R12, wie man denselben Filter mit pandas baut.

## Reihenfolge

1. Slides W12 Teil 1 und 2, dazu `PRUEFUNG_Nachschlagen/AP02_1_Theorie.md`.
2. Die beiden Originale lesen, dann ihre Lösungen.
3. `Uebungen_offline/W12_Uebungen.ipynb`, Kernprogramm ★ (ca. 3 Stunden).
4. Probeprüfung P3 unter Prüfungsbedingungen (60 Minuten, mit Rezepten, ohne Musterlösung).

## Dateien neu erzeugen

```bash
python tools/build_w12_originale_loesungen.py                     # Lösungen zu den Originalen
python tools/generate_w12_data.py && python tools/build_w12_uebungen.py
python tools/build_w12_rezepte.py
python tools/generate_ap02_p3_data.py && python tools/build_ap02_p3.py
```
