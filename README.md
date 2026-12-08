# LN2 Data Science – Vorbereitung

Material für den **Leistungsnachweis 2** im Modul Data Science (MSc Wirtschaftsinformatik, ZHAW, HS2026).

**Prüfung: Montag, 14.12.2026, 08:00–11:45**, Live-Programmierprüfung, 50 % der Modulnote.
**Zwei Arbeitspakete** im Format des LN1: Teil A Konzeptfragen, Teil B Fehleranalyse, Teil C Code ergänzen.
Im Notebook wird **kein Modell und keine API** aufgerufen. Generative KI ist verboten, eigene Unterlagen sind erlaubt.

> **Für die Prüfung:** Ordner [`PRUEFUNG_Nachschlagen/`](PRUEFUNG_Nachschlagen/00_START_HIER.md) – pro AP Theorie,
> Fehlerkatalog und Code. Einstieg: `00_START_HIER.md`.

## Die zwei Arbeitspakete

| AP | Wochen | Thema | Prüfungsschwerpunkt | Offizielle Probeprüfung |
|---|---|---|---|---|
| **AP01** | W10 + W13 | Arbeiten mit LLMs (Prompting, Evaluation, Kosten, Sicherheit) + Multimodal (Bilder/Videos extrahieren und erzeugen) | eher **Theorie**; Code nur aus W10 | ja: «WohnWerk» |
| **AP02** | W11 + W12 | Language Models, RAG mit Vektorsuche, Tokens/Embeddings, Knowledge Graph, Evaluation | Inhalte der vier ZHAW-Übungen | nein (eigene P1, P3) |

## Aufbau des Repositorys

| Ordner / Datei | Inhalt |
|---|---|
| `PRUEFUNG_Nachschlagen/` | **Spick-Set** (siehe unten) |
| `02_W10_LLM_Prompting/Uebungspruefung_HR/` | AP01: zusätzliche Übungsprüfung mit HR-Daten, 40 Punkte, mit Musterlösung |
| `03_W11_LLM_RAG/Original_ZHAW/` | AP02: ZHAW-Übungen `LLM-Intro`, `RAG-with-vector` mit Lösungen zu allen TODOs |
| `03_W11_LLM_RAG/Uebungen_offline/`, `W11_Rezepte.ipynb` | AP02: Übungen ohne Modellaufruf, 17 lauffähige Rezepte |
| `04_W12_RAG_Eval/Original_ZHAW/` | AP02: ZHAW-Übungen `RAG-and-embeddings`, `RAG-graphs-and-eval` mit Lösungen |
| `04_W12_RAG_Eval/Uebungen_offline/`, `W12_Rezepte.ipynb` | AP02: Übungen ohne Modellaufruf, 25 lauffähige Rezepte |
| `Probepruefungen/` | AP01 offiziell «WohnWerk»; AP02 P1 «Esports», P3 «Graph & Eval» |
| `_Archiv/` | nicht mehr nötig: LN1-Transfer, Python-Block, alte Chat-Prompts, AP02-P2 «Abstimmung» |
| `tools/` | Skripte, die Daten und Notebooks erzeugen |

### Spick-Set `PRUEFUNG_Nachschlagen/`

| Datei | Wofür |
|---|---|
| `00_START_HIER.md` | welche Datei für welche Aufgabe, Einrichtung in VS Code |
| `Musterloesungen/` | Kopien aller Musterlösungen (AP01 offiziell, HR, AP02 P1/P3) und gelösten ZHAW-Übungen W10–W13 |
| `AP01_1_Theorie.md` | W10 (A–F) + W13 (G–K) als Fragen und Antworten, **24 wahrscheinliche Prüfungsfragen**, Stichwortverzeichnis |
| `AP01_2_Fehler_TypB.md` | Symptom → Fehler, Fehlerkatalog W10, Denkfehler W13, Top-10 stille Fehler |
| `AP01_3_Code_Rezepte.ipynb` | Code W10 (40 Rezepte) und W13 (18 Muster) in **einem** Notebook, läuft ohne Keys |
| `AP02_1_Theorie.md` | W11 + W12 mit Fachbegriffen, Glossar, **22 wahrscheinliche Prüfungsfragen** |
| `AP02_2_Fehler_TypB.md` | Symptom → Fehler, Fehlerkatalog nach Pipeline-Schritt, Top-10 stille Fehler |
| `AP02_3_Code_Sammlung.ipynb` | 41 Code-Muster aus den vier ZHAW-Übungen (mit API-Keys, nur lesen) |
| `AP02_4_Code_Rezepte.ipynb` | 42 Rezepte W11 + W12, laufen ohne Keys (Daten in `data_AP02/`) |

## Was zuerst öffnen, was später

Musterlösungen der Probeprüfungen erst **nach** dem eigenen Versuch öffnen – besonders
`Probepruefungen/AP1_Large_Language_Models/` (Musterlösung und `Lecture_Concept_Fragen_und_Antworten.ipynb`):
Das ist die offizielle Übungsprüfung und damit die beste Standortbestimmung.

## Umgebung

**Codespaces:** Code → Codespaces → Create codespace on main; Notebook aus seinem eigenen Ordner starten.
Bei `ModuleNotFoundError`: im Terminal `pip install -r requirements.txt` (im Ordner `/workspaces/LN2`), dann Kernel neu starten.

**Lokal (für die Prüfung):** siehe `PRUEFUNG_Nachschlagen/00_START_HIER.md`.

Die ZHAW-Originalübungen brauchen API-Keys in einer `.env` (Vorlage `.env.example`, wird nie committet).

## Notebooks neu erzeugen

```bash
# AP01
python tools/build_ap1_rezepte.py              # -> PRUEFUNG_Nachschlagen/AP01_3_Code_Rezepte.ipynb
LN2_SEED=1412 LN2_OUT=02_W10_LLM_Prompting/Uebungspruefung_HR python tools/generate_ln1_transfer_data.py
python tools/build_ap1_uebungspruefung_hr.py

# AP02
python tools/build_ap02_code_sammlung.py       # -> PRUEFUNG_Nachschlagen/AP02_3_Code_Sammlung.ipynb
python tools/generate_w11_data.py && python tools/build_w11_uebungen.py && python tools/build_w11_rezepte.py
python tools/build_w11_originale_loesungen.py
python tools/generate_ap02_esports_data.py && python tools/build_ap02_esports.py
python tools/build_w12_originale_loesungen.py
python tools/generate_w12_data.py && python tools/build_w12_uebungen.py && python tools/build_w12_rezepte.py
python tools/build_ap02_rezepte.py             # -> PRUEFUNG_Nachschlagen/AP02_4_Code_Rezepte.ipynb
python tools/generate_ap02_p3_data.py && python tools/build_ap02_p3.py
```

Bei jedem Push führt GitHub Actions alle Lösungs- und Rezept-Notebooks aus (`_Archiv/` ausgenommen). Die Lösungen zu
den ZHAW-Originalübungen (`*_Loesung.ipynb`) rufen APIs auf und laufen nicht in CI.
