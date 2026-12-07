# Woche 11 · Language Models und Retrieval Augmented Generation (RAG)

Vorlesung vom 23.11.2026 (Jasmin Heierli), zwei Teile: **Language Models — Fluent Answers, Fragile Facts** und
**Retrieval Augmented Generation**. Theorie und Fehlerkatalog: `PRUEFUNG_Nachschlagen/AP02_1_Theorie.md` und `AP02_2_Fehler_TypB.md`.

## Was hier liegt

| Ordner / Datei | Inhalt | Braucht API-Key |
|---|---|---|
| `Original_ZHAW/LLM_Intro/` | Originalübung «Compare four LLM APIs» (Fork von `nilsm0123/LLM-Intro`), dazu `llm_intro_Loesung.ipynb` mit allen fünf TODOs gelöst und erklärt | ja |
| `Original_ZHAW/RAG_with_vector/` | Originalübung «Simple RAG From PDFs» (Fork von `nilsm0123/RAG-with-vector`) mit den fünf Berichts-PDFs, dazu `ml2_exercise2_Loesung.ipynb` | ab Schritt 3 |
| `Uebungen_offline/` | `W11_Uebungen.ipynb` und `W11_Loesungen.ipynb`: 36 Aufgaben im Prüfungsformat, HR-Daten, **ohne** Modellaufruf | nein |
| `W11_Rezepte.ipynb` | 17 Code-Rezepte mit Stichwörtern für Ctrl+F | nein |

## Warum zweimal Übungen

Die Originalübungen sind der verbindliche Stoff: Sie zeigen, welche Aufgaben die Dozierenden stellen. Sie rufen
aber APIs auf (OpenAI, Google, DeepInfra, Anthropic) und brauchen Schlüssel und Guthaben.

**Im LNW II wird im Notebook kein Modell aufgerufen.** Das zeigt die Übungsprüfung zum AP1: Die Modellausgaben
liegen als CSV-Dateien vor und werden mit Python und pandas ausgewertet. Genau das trainieren die Offline-Übungen,
mit demselben Stoff und derselben Begriffswelt.

**Reihenfolge:** zuerst die Originalübung lesen (und, wenn du Schlüssel hast, ausführen), dann die Lösung dazu,
danach die Offline-Übungen.

## Die Lösungen zu den Originalübungen

Sie sind **nicht ausgeführt**, weil dafür API-Keys nötig wären; der Code folgt den Anleitungen in den Markdown-Zellen
der Originale. Die Zahlen in der Begründung zum Chunking sind offline nachgerechnet:
`python tools/check_w11_chunks.py`.

Gelöst sind:

- **LLM_Intro:** `ask_google`, `ask_openai`, `ask_deepinfra`, `ask_anthropic`, `ask_openai_decisions`
- **RAG_with_vector:** Chunk-Grösse und Überlappung (TODO 1), Beobachtung zum Retrieval (TODO 2), Grounding-Prompt
  (TODO 3), die beiden Fehlerfälle (TODO 4), `rewrite_query_if_vague` und der Vergleich (TODO 5), Schlussreflexion

## Die Offline-Übungen

HR-Szenario: Die fiktive AlpenTech AG baut einen HR-Assistenten über drei interne Reglemente (Personal,
Weiterbildung, Spesen). Alle Dokumente, Antworten und Modellausgaben sind erfunden.

| Stufe | Thema | Entspricht im Original |
|---|---|---|
| 1 | Chunking | RAG, Schritte 1–2 (TODO 1) |
| 2 | Embeddings und Cosine-Similarity | RAG, Schritt 3 |
| 3 | Retrieval bewerten und verweigern | RAG, TODO 2 und 4 |
| 4 | Grounding-Prompt | RAG, TODO 3 |
| 5 | Antworten prüfen (Belege, erfundene Zahlen) | RAG, Schritte 5–6 |
| 6 | Vage Fragen umformulieren | RAG, TODO 5 |
| 7 | Modellvergleich und Decisions | LLM-Intro, Abschnitte A–C und Decisions |
| 8 | Fehlerjagd (FJ1–FJ6) und Konzeptfragen (K1–K5) | Prüfungsformat Teil B und Teil A |

Die «Embeddings» sind simuliert: 10 Dimensionen statt 1536, gebaut aus den Themenanteilen der Abschnitte. Sie sind
absichtlich klein und lesbar, damit sich die Cosine-Similarity von Hand nachrechnen lässt. Die Rechnung ist dieselbe
wie bei echten Embeddings.

## Dateien neu erzeugen

```bash
python tools/generate_w11_data.py              # HR-Daten für die Offline-Übungen
python tools/build_w11_uebungen.py             # Übungen und Lösungen
python tools/build_w11_rezepte.py              # Rezept-Notebook
python tools/build_w11_originale_loesungen.py  # Lösungen zu den Originalübungen
python tools/check_w11_chunks.py               # Chunk-Zahlen für die Begründung zu TODO 1
```

## Fortsetzung

Woche 12 (Tokens, Embeddings, Knowledge Graph, Evaluation) liegt in `../04_W12_RAG_Eval/`.
