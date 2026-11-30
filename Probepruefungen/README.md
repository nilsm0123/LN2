# Probeprüfungen

Alle im Format der offiziellen Übungsprüfung: **40 Punkte**, Richtzeit 60 Minuten, Teil A Konzeptfragen (12),
Teil B Fehleranalyse (16), Teil C Code ergänzen (12). In keiner wird ein Modell oder eine API aufgerufen.

| Ordner | AP | Grundlage | Aufgaben | Daten |
|---|---|---|---|---|
| `AP1_Large_Language_Models/` | AP01 | **offiziell, von der ZHAW** | Prompting, Konsistenz, Kosten, Belege | Reviews «WohnWerk» |
| `AP02_P1_Esports/` | AP02 | ZHAW-Übung `RAG-with-vector` | Chunking, Retrieval, Grounding, Belege, Decisions | die echten fünf Team-PDFs |
| `AP02_P2_Abstimmung/` | AP02 | ZHAW-Übung `LLM-Intro` | vier Anbieter, mit/ohne Quelltext, Deutsch/Englisch, Tokens und Kosten | Volksinitiative 2016 |
| `AP02_P3_Graph_Eval/` | AP02 | ZHAW-Übungen W12 `RAG-graphs-and-eval`, `RAG-and-embeddings` | Tokenizer und Token-Limit, Graph-Filter, hit@k/precision@k/recall@k, Rewrite, Schwelle, Folgefrage mit Verlauf, Decision Model | Abstimmungsbüchlein 2016–2026 |

Zusätzlich liegt in `02_W10_LLM_Prompting/Uebungspruefung_HR/` eine weitere Übungsprüfung zum AP01 mit HR-Daten.

## Vorgehen

1. **Zuerst selbst lösen**, 60 Minuten, mit den eigenen Unterlagen (Rezept-Notebooks, Theoriedokumente), ohne
   generative KI und ohne Musterlösung.
2. Danach die Musterlösung öffnen und mit der Punktetabelle am Ende des Notebooks selbst bewerten.
3. Ziel: **mindestens 24 von 40.** Alles darunter heisst: die betroffenen Rezepte und Theorieabschnitte noch einmal
   durchgehen.

Die offizielle Übungsprüfung zum AP01 ist die aussagekräftigste Standortbestimmung — darum ihre Musterlösung und
`Lecture_Concept_Fragen_und_Antworten.ipynb` erst nach dem eigenen Versuch öffnen.

## Zu den simulierten Embeddings

In `AP02_P1_Esports` sind die Berichte echt, die Embeddings simuliert: 14 Dimensionen statt 1536, gebildet aus
Stichwortzählungen plus einem kleinen, aus dem Text abgeleiteten Zufallsanteil. Dadurch lässt sich jede Rechnung
(Cosine-Similarity, Top-k) nachvollziehen, ohne eine API aufzurufen. Die Rechnung ist dieselbe wie bei echten
Embeddings; nur die Bedeutung ist gröber erfasst.

## Neu erzeugen

```bash
python tools/generate_ap02_esports_data.py && python tools/build_ap02_esports.py
python tools/generate_ap02_abstimmung_data.py && python tools/build_ap02_abstimmung.py
python tools/generate_w12_data.py && python tools/generate_ap02_p3_data.py && python tools/build_ap02_p3.py
```

`AP02_P3_Graph_Eval/attrappen.py` ist eine Kopie von `04_W12_RAG_Eval/Uebungen_offline/attrappen.py` (Attrappen für
Chat-Client und Decisions API mit derselben Schnittstelle wie das Original).
