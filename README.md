# LN2 Data Science – Vorbereitung (Block III: Foundation Models)

Übungen, Probeprüfungen und Code-Rezepte für den **Leistungsnachweis 2** im Modul Data Science (MSc
Wirtschaftsinformatik, ZHAW, HS2026). Prüfung: **Montag, 14.12.2026, 08:00–11:45**, Live-Programmierprüfung,
180 Minuten, 50 % der Modulnote.

Die Theorie zu jedem Block liegt als Dokument im Claude-Projekt «Data Sience». Alle Übungsdaten sind frei
erfunden.

## Was im LN2 geprüft wird

Drei Arbeitspakete (AP) im gleichen Format wie im LN1: Teil A Konzeptfragen (12 P.), Teil B Fehleranalyse (16 P.),
Teil C Python-Code ergänzen (12 P.). **Im Notebook wird kein Modell und keine API aufgerufen**: Die Antworten der
Language Models liegen als Dateien vor und werden mit Python und pandas ausgewertet. Generative KI ist an der
Prüfung verboten.

| Woche | Thema | Unterlagen |
|---|---|---|
| W10 | Arbeiten mit LLMs, Prompting (AP1) | Slides und Probeprüfung vorhanden |
| W11 | Language Models (Teil 1) und Retrieval Augmented Generation (Teil 2) | Slides und zwei Übungs-Repositories vorhanden |
| W12 | RAG vertiefen | folgt |
| W13 | Multimodal: Bilder und Videos erzeugen und auswerten | folgt |

## Lernplan

Zeitbudget: 4–6 Stunden pro Woche, in der letzten Woche mehr.

| Block | Zeitraum | Inhalt | Meilenstein |
|---|---|---|---|
| **0 Python für LN2** | 16.–29.11. (parallel zu Block 1) | **Einstieg: `00_LN1_Transfer` Stufen 1–5** (Python-Bausteine, pandas, JSON, Regex, Rechnen), danach weitere kurze Übungen zu den Code-Mustern der Prüfung | Kernaufgaben (★) der Stufen 1–5 ohne Hilfe; 15 von 20 Zusatzübungen ohne Hilfe |
| **1 LLMs & Prompting (W10)** | 16.–29.11. (parallel zu Block 0) | **Einstieg: `00_LN1_Transfer` Stufen 6–8** (Güte, Fehlerjagd, Konzeptfragen), dann Theorie W10 und `AP1_Rezepte.ipynb`; AP1-Probeprüfung in 2–3 Wochen | Kernaufgaben (★) der Stufen 6–8 ohne Hilfe; AP1-Probeprüfung mit mindestens 24/40 |
| **2 Language Models & RAG (W11)** | 23.11.–06.12. | Theorie W10 und W11, Originalübungen der ZHAW mit Lösungen, Offline-Übungen und Rezepte W11 | Kernaufgaben (★) der W11-Übungen ohne Hilfe; AP1-Übungsprüfung bestanden |
| **3 RAG vertiefen (W12)** | 30.11.–06.12. | sobald die Slides vorliegen; W11 Teil 2 hat RAG bereits eingeführt | Übungsaufgaben im Prüfungsformat gelöst |
| **4 Multimodal (W13) + Abschluss** | 07.–13.12. | W13 nacharbeiten, Generalprobe über alle AP | Probeprüfung unter Prüfungsbedingungen |

## Inhalt des Repositorys

| Ordner / Datei | Inhalt | Stand |
|---|---|---|
| `00_LN1_Transfer/` | `00_LN1_Transfer_Uebungen.ipynb` und `00_LN1_Transfer_Loesungen.ipynb`: 48 Aufgaben in 8 Stufen (Python-Bausteine, pandas, JSON, Regex, Rechnen, Güte, Fehlerjagd, Konzeptfragen) mit HR-Daten der fiktiven AlpenTech AG | fertig |
| `Probepruefungen/AP1_Large_Language_Models/` | offizielle Übungsprüfung AP1 («WohnWerk») mit Musterlösung, Daten und ergänzender Lernkontrolle | fertig |
| `01_Python_fuer_LN2/` | Block 0: `01_Python_fuer_LN2_Uebungen.ipynb` und `…_Loesungen.ipynb`, 24 Zusatzaufgaben (Python ohne pandas, pandas, Mini-Fehlerjagd) in zwei Niveaus | fertig |
| `02_W10_LLM_Prompting/AP1_Rezepte.ipynb` | Block 1: 28 Code-Rezepte zu AP1 mit Stichwörtern für Ctrl+F (Tokens, Kosten, Accuracy, Konsistenz, Zitate, JSON Schema, Prompt, Injection) | fertig |
| `02_W10_LLM_Prompting/Uebungspruefung_HR/` | Block 1: zusätzliche Übungsprüfung AP1 mit HR-Daten (40 Punkte, Aufgaben und Musterlösung, eigener Datensatz) | fertig |
| `02_W10_LLM_Prompting/` | Block 1: Fehlerkatalog AP1 | folgt |
| `03_W11_LLM_RAG/Original_ZHAW/` | Woche 11: die beiden Originalübungen der ZHAW (LLM-Intro, RAG-with-vector) samt Daten, je mit Lösungs-Notebook zu allen TODOs | fertig |
| `03_W11_LLM_RAG/Uebungen_offline/` | Woche 11: 36 Aufgaben im Prüfungsformat ohne Modellaufruf (Chunking, Embeddings, Retrieval, Grounding, Antwortprüfung, Umformulieren, Decisions, Fehlerjagd, Konzeptfragen) | fertig |
| `03_W11_LLM_RAG/W11_Rezepte.ipynb` | Woche 11: 17 Code-Rezepte mit Stichwörtern für Ctrl+F | fertig |
| `CHAT_PROMPTS.md` | Start-Prompts für die Chats der einzelnen Blöcke | fertig |
| `tools/` | Skripte, die Daten und Notebooks erzeugen | |

### Wichtig zur AP1-Probeprüfung

Öffne `AP01_Large_Language_Models_Musterloesung.ipynb` und `Lecture_Concept_Fragen_und_Antworten.ipynb` **erst**,
nachdem du `AP01_Large_Language_Models_Aufgaben.ipynb` selbst gelöst hast (60 Minuten, mit `AP1_Rezepte.ipynb`
als erlaubtem Hilfsmittel, wie an der Prüfung).

## So arbeitest du mit den Übungen

1. Jede Übung gibt es als **Übungen** und als **Lösungen**. Erst selbst lösen.
2. Unter jeder Codezelle der Übungen steht eine aufklappbare **Kontrolle** mit der erwarteten Ausgabe.
3. Aufgaben mit ★ sind das Kernprogramm.
4. Notebooks immer aus ihrem eigenen Ordner starten, damit die Datendateien gefunden werden.

## Umgebung

Das Repository startet in **GitHub Codespaces** mit derselben Umgebung wie die Prüfungsumgebung des LNW I
(Python 3.12, gleiche Paketversionen, PostgreSQL). Wie an der Prüfung sind KI-Assistenten (Copilot usw.) und die
automatische Code-Vervollständigung **ausgeschaltet**, damit du unter Prüfungsbedingungen übst.

1. Auf GitHub: **Code → Codespaces → Create codespace on main** (Settings Sync ausgeschaltet).
2. Warten, bis das Setup fertig ist (Pakete installiert, Datenbank gestartet).
3. Notebook öffnen, Kernel «Python 3» wählen, Zellen von oben nach unten ausführen.

Datenbank (nur falls ein Arbeitspaket sie braucht): Host `localhost`, Port `5432`, Datenbank `postgres`,
Benutzer `pgadmin`, Passwort `geheim`.

Sobald das offizielle Repository für den LNW II vorliegt, werden `requirements.txt` und `.devcontainer/` daran
angeglichen.

## Notebooks neu erzeugen

```bash
python tools/generate_ln1_transfer_data.py   # Daten für 00_LN1_Transfer
python tools/build_ln1_transfer.py           # Übungen und Lösungen bauen und ausführen
python tools/build_ap1_rezepte.py            # Rezept-Notebook AP1 bauen und ausführen
python tools/build_block0.py                 # Block 0: Übungen und Lösungen
python tools/build_ap1_uebungspruefung_hr.py # Übungsprüfung AP1 (HR); Daten: siehe Kopf des Skripts

# Woche 11
python tools/generate_w11_data.py              # HR-Daten für die Offline-Übungen
python tools/build_w11_uebungen.py             # Übungen und Lösungen W11
python tools/build_w11_rezepte.py              # Rezept-Notebook W11
python tools/build_w11_originale_loesungen.py  # Lösungen zu den ZHAW-Originalübungen
```

Bei jedem Push führt GitHub Actions alle Lösungs-Notebooks aus (`.github/workflows/loesungen.yml`). Ausgenommen
sind die Lösungen zu den ZHAW-Originalübungen (`*_Loesung.ipynb`): Sie rufen APIs auf und brauchen Schlüssel.
