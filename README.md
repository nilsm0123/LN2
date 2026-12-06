# LN2 Data Science – Vorbereitung

Material für den **Leistungsnachweis 2** im Modul Data Science (MSc Wirtschaftsinformatik, ZHAW, HS2026).

**Prüfung: Montag, 14.12.2026, 08:00–11:45**, Live-Programmierprüfung, 180 Minuten, 50 % der Modulnote.
Drei Arbeitspakete im Format des LN1: Teil A Konzeptfragen, Teil B Fehleranalyse, Teil C Code ergänzen.
Im Notebook wird **kein Modell und keine API** aufgerufen; die Modellausgaben liegen als Dateien vor und werden mit
Python und pandas ausgewertet. Generative KI ist an der Prüfung verboten, eigene Unterlagen sind erlaubt.

Alle Übungsdaten sind frei erfunden. Die Theoriedokumente zum Nachschlagen liegen im Claude-Projekt «Data Sience».

## Die drei Arbeitspakete

| AP | Semesterwoche | Thema | Quellen | Material hier | Stand |
|---|---|---|---|---|---|
| **AP01** | W10 | Arbeiten mit LLMs, Prompting | Slides W10, offizielle Übungsprüfung | `02_W10_LLM_Prompting/`, `Probepruefungen/AP1_Large_Language_Models/` | vollständig |
| **AP02** | W11 + W12 | Language Models vergleichen, Retrieval Augmented Generation | Slides W11 und W12 (je 2 Teile), Repos `LLM-Intro`, `RAG-with-vector`, `RAG-and-embeddings`, `RAG-graphs-and-eval` | `03_W11_LLM_RAG/`, `04_W12_RAG_Eval/`, `Probepruefungen/AP02_P1_Esports/`, `AP02_P2_Abstimmung/`, `AP02_P3_Graph_Eval/` | vollständig |
| **AP03** | W13 | Multimodal: Bilder und Videos erzeugen und auswerten | Slides W13 fehlen noch | folgt | offen |

Dazu zwei kleine **Verstehensblöcke**, in denen nichts selbst geschrieben wird:

| Block | Inhalt | Zeit |
|---|---|---|
| **T** | `00_LN1_Transfer/Transfer_Kompakt.ipynb` – die Werkzeuge aus dem LN1, die im LN2 wieder vorkommen | ca. 60 Min. Lesen |
| **P** | `01_Python_fuer_LN2/Python_Kompakt.ipynb` – die Python-Bausteine der Code-Aufgaben | ca. 45 Min. Lesen |

Die ausführlichen Aufgabensammlungen zu T und P (48 + 24 Aufgaben zum Selberschreiben) bleiben im Repository, sind
aber **optional**.

## Lernplan

Zeitbudget 4–6 Stunden pro Woche, in der letzten Woche mehr: Bis zur Prüfung bleiben rund **14 bis 18 Stunden**.
Darum gilt **AP vor Grundlagen**. Wird die Zeit knapp, fallen in dieser Reihenfolge weg: zuerst die optionalen
Aufgabensammlungen, dann die zweite Probeprüfung je AP, nie die Theorie und nie der Navigator.

### Woche 30.11.–06.12. (ca. 6 h) — AP01 abschliessen, AP02 Teil 1

| Nr. | Aufgabe | Zeit |
|---|---|---|
| 1 | Block T lesen (`Transfer_Kompakt.ipynb`) | 1.0 h |
| 2 | AP01: Theorie W10 durcharbeiten, `AP1_Rezepte.ipynb` einmal ganz durchgehen | 1.5 h |
| 3 | AP01: offizielle Übungsprüfung «WohnWerk» lösen, 60 Min., mit Rezepten, ohne Musterlösung | 1.5 h |
| 4 | AP02: Theorie W11 (beide Teile) durcharbeiten, `W11_Rezepte.ipynb` durchgehen | 1.5 h |
| 5 | AP02: die beiden ZHAW-Originalübungen und ihre Lösungen lesen | 0.5 h |

### Woche 07.12.–13.12. (ca. 8–10 h) — AP02 Teil 2, AP03, Generalprobe

| Nr. | Aufgabe | Zeit |
|---|---|---|
| 6 | Block P lesen (`Python_Kompakt.ipynb`) | 0.75 h |
| 7 | AP02: Probeprüfung «Esports» lösen, 60 Min. | 1.5 h |
| 8 | AP02: Probeprüfung «Abstimmung» lösen, 60 Min. | 1.5 h |
| 9 | AP02: W12 nacharbeiten (`04_W12_RAG_Eval/`: Originale lesen, Übungen ★, dann Probeprüfung P3) | 2.5 h |
| 10 | AP03: W13 nacharbeiten, sobald die Slides da sind | 1.5 h |
| 11 | **Prüfungs-Navigator** durchgehen und ergänzen (siehe unten) | 1.0 h |
| 12 | Generalprobe über alle drei AP, bis Freitag 11.12. | 2.0 h |
| 13 | Persönliche Fehlerliste wiederholen, Unterlagen bereitstellen (bis Samstag 12.12.) | 1.0 h |

**Risiko:** Die Slides zu W13 kommen erst am 07.12. Alles, was nicht von ihnen abhängt, sollte darum vorher erledigt
sein. W12 ist seit dem 30.11. eingearbeitet.

## Prüfungs-Navigator (Schlussleistung)

Sobald die Unterlagen zu W12 und W13 vorliegen, entsteht **ein** Notebook für die Prüfung:

`PRUEFUNGS_NAVIGATOR.ipynb` — sämtliche Code-Aufgabentypen aus allen drei Arbeitspaketen **und** aus Block T und P,
je als eigene Zelle mit Stichwörtern für die Suche mit Ctrl+F. In der Prüfung suchst du darin ein Wort aus der
Aufgabe, kopierst die Zelle und passt nur die Variablennamen an.

Aufbau: Übersichtstabelle (Stichwort → Nummer), dann die Rezepte nach Thema; zu jedem Rezept die typische
Aufgabenstellung, der Code, Varianten und die typische Falle. Er fasst zusammen, was heute in `AP1_Rezepte.ipynb`
(28 Rezepte), `W11_Rezepte.ipynb` (17 Rezepte), `W12_Rezepte.ipynb` (25 Rezepte) und den beiden Kompakt-Blöcken
verteilt steht, und ergänzt W13.

## Inhalt des Repositorys

| Ordner / Datei | Inhalt | Stand |
|---|---|---|
| `00_LN1_Transfer/Transfer_Kompakt.ipynb` | Block T: 8 Abschnitte zum Lesen, mit Verstehensfragen | fertig |
| `00_LN1_Transfer/00_LN1_Transfer_Uebungen.ipynb` | 48 Aufgaben zum Selberschreiben (optional), mit Lösungen | fertig |
| `01_Python_fuer_LN2/Python_Kompakt.ipynb` | Block P: 8 Abschnitte zum Lesen, mit Verstehensfragen | fertig |
| `01_Python_fuer_LN2/01_Python_fuer_LN2_Uebungen.ipynb` | 24 Aufgaben zum Selberschreiben (optional), mit Lösungen | fertig |
| `02_W10_LLM_Prompting/AP1_Rezepte.ipynb` | **AP01:** 28 Code-Rezepte mit Stichwörtern | fertig |
| `02_W10_LLM_Prompting/Uebungspruefung_HR/` | **AP01:** zusätzliche Übungsprüfung mit HR-Daten, 40 Punkte | fertig |
| `Probepruefungen/AP1_Large_Language_Models/` | **AP01:** offizielle Übungsprüfung «WohnWerk» mit Musterlösung | fertig |
| `03_W11_LLM_RAG/Original_ZHAW/` | **AP02:** die beiden ZHAW-Übungen (`LLM-Intro`, `RAG-with-vector`) mit Lösungen zu allen TODOs | fertig |
| `03_W11_LLM_RAG/Uebungen_offline/` | **AP02:** 36 Aufgaben im Prüfungsformat ohne Modellaufruf | fertig |
| `03_W11_LLM_RAG/W11_Rezepte.ipynb` | **AP02:** 17 Code-Rezepte mit Stichwörtern | fertig |
| `Probepruefungen/AP02_P1_Esports/` | **AP02:** Probeprüfung aus `RAG-with-vector`, 40 Punkte, mit Musterlösung | fertig |
| `Probepruefungen/AP02_P2_Abstimmung/` | **AP02:** Probeprüfung aus `LLM-Intro`, 40 Punkte, mit Musterlösung | fertig |
| `04_W12_RAG_Eval/Original_ZHAW/` | **AP02:** die beiden ZHAW-Übungen zu W12 (`RAG-and-embeddings`, `RAG-graphs-and-eval`) mit Lösungen zu allen TODOs | fertig |
| `04_W12_RAG_Eval/Uebungen_offline/` | **AP02:** 50 Aufgaben zu W12 ohne Modellaufruf (mit Attrappen für Embedder, Chat und Decisions) | fertig |
| `04_W12_RAG_Eval/W12_Rezepte.ipynb` | **AP02:** 25 Code-Rezepte zu W12 mit Stichwörtern | fertig |
| `Probepruefungen/AP02_P3_Graph_Eval/` | **AP02:** Probeprüfung zu W12 (Graph, Evaluation, Tokens, Messages, Decisions), 40 Punkte | fertig |
| `AP02_Code_Sammlung.ipynb` | **AP02:** alle Code-Muster aus den vier ZHAW-Übungen W11/W12 mit API-Keys (K01–K41), zum Nachschlagen | fertig |
| `AP02_Fehler_und_Theorie.md` | **AP02:** Fehlerkatalog für Teil B und Theorie mit Fachbegriffen und Glossar für Teil A | fertig |
| `05_W13_…/` | AP03 | folgt |
| `PRUEFUNGS_NAVIGATOR.ipynb` | Schlussleistung, siehe oben | folgt |
| `CHAT_PROMPTS.md` | Start-Prompts für die Chats je Block | fertig |
| `tools/` | Skripte, die Daten und Notebooks erzeugen | |

### Was zuerst öffnen, was später

Die Musterlösungen der Probeprüfungen erst **nach** dem eigenen Versuch öffnen. Das gilt besonders für
`Probepruefungen/AP1_Large_Language_Models/AP01_..._Musterloesung.ipynb` und
`Lecture_Concept_Fragen_und_Antworten.ipynb`: Das ist die offizielle Übungsprüfung und damit die beste
Standortbestimmung.

## Umgebung

Das Repository startet in **GitHub Codespaces** mit derselben Umgebung wie die Prüfungsumgebung des LNW I
(Python 3.12, gleiche Paketversionen, PostgreSQL). Wie an der Prüfung sind KI-Assistenten (Copilot usw.) und die
automatische Code-Vervollständigung **ausgeschaltet**, damit du unter Prüfungsbedingungen übst.

1. Auf GitHub: **Code → Codespaces → Create codespace on main** (Settings Sync ausgeschaltet).
2. Warten, bis das Setup fertig ist.
3. Notebook öffnen, Kernel «Python 3» wählen, Zellen von oben nach unten ausführen. Notebooks immer aus ihrem
   eigenen Ordner starten, damit die Datendateien gefunden werden.

Datenbank (falls ein Arbeitspaket sie braucht): Host `localhost`, Port `5432`, Datenbank `postgres`,
Benutzer `pgadmin`, Passwort `geheim`.

Sobald das offizielle Repository für den LNW II vorliegt, werden `requirements.txt` und `.devcontainer/` daran
angeglichen.

## Notebooks neu erzeugen

```bash
# Block T und P
python tools/build_kompakt.py
python tools/generate_ln1_transfer_data.py && python tools/build_ln1_transfer.py
python tools/build_block0.py

# AP01 (Woche 10)
python tools/build_ap1_rezepte.py
python tools/build_ap1_uebungspruefung_hr.py

# AP02 (Woche 11)
python tools/generate_w11_data.py && python tools/build_w11_uebungen.py
python tools/build_w11_rezepte.py
python tools/build_w11_originale_loesungen.py
python tools/generate_ap02_esports_data.py && python tools/build_ap02_esports.py
python tools/generate_ap02_abstimmung_data.py && python tools/build_ap02_abstimmung.py

# AP02 (Woche 12)
python tools/build_w12_originale_loesungen.py
python tools/generate_w12_data.py && python tools/build_w12_uebungen.py
python tools/build_w12_rezepte.py
python tools/generate_ap02_p3_data.py && python tools/build_ap02_p3.py
```

Bei jedem Push führt GitHub Actions alle Lösungs-Notebooks aus (`.github/workflows/loesungen.yml`). Ausgenommen
sind die Lösungen zu den ZHAW-Originalübungen (`*_Loesung.ipynb`): Sie rufen APIs auf und brauchen Schlüssel.
