# START HIER – Spick-Set für die LN2-Prüfung (14.12.2026, 08:00–11:45)

**Erlaubt:** eigene Unterlagen. **Verboten:** generative KI (auch Copilot). Im Prüfungsnotebook wird kein Modell
aufgerufen; die Modellausgaben liegen als Dateien vor.

**Nur diesen Ordner offen haben.** Alles andere im Repository ist Übungsmaterial.

## Welche Datei für welche Aufgabe?

| Aufgabe | AP01 (W10 + W13) | AP02 (W11 + W12) |
|---|---|---|
| **Teil A** Konzeptfrage («Hat er recht? Begründen Sie.») | `AP01_1_Theorie.md` | `AP02_1_Theorie.md` |
| **Teil B** Fehler finden und korrigieren | `AP01_2_Fehler_TypB.md` | `AP02_2_Fehler_TypB.md` |
| **Teil C** Code ergänzen | `AP01_3_Code_Rezepte.ipynb` (R01–R40) | `AP02_4_Code_Rezepte.ipynb` (W01–W17, V01–V25) |
| Code **lesen** (API-Aufrufe, W13) | gleiches Notebook, Teil 2 (M01–M18) | `AP02_3_Code_Sammlung.ipynb` (K01–K41) |

Die beiden Rezept-Notebooks laufen ohne API-Key und ohne Internet.

**Rezepte oder Sammlung (AP02)?** `AP02_4_Code_Rezepte` = **ausführen und kopieren** (Teil C). `AP02_3_Code_Sammlung` =
**lesen und vergleichen**: Original-Code der ZHAW-Übungen mit API-Aufrufen (vor allem Teil B).

## Zuerst hier schauen: `Musterloesungen/`

Die Prüfung fragt dieselben Themen mit anderen Werten. Darum zuerst die ähnlichste gelöste Aufgabe suchen, dann die Rezepte.
**Werte, Spaltennamen und Begründung immer an die Prüfungsaufgabe anpassen.**

| Ordner | Inhalt |
|---|---|
| `AP01_1_Offizielle_Probepruefung` | **offizielle Musterlösung «WohnWerk»** + Konzeptfragen mit Antworten |
| `AP01_2_HR_Uebungspruefung` | eigene Übungsprüfung im gleichen Format |
| `AP01_3_ZHAW_Uebungen_W10` | 7 Übungen, Antworten unter «Hints for self-check» |
| `AP01_4_ZHAW_Uebungen_W13` | Beispiele und Tasks, Lösungen unter «Solution» |
| `AP02_1_ZHAW_Uebungen_W11_W12` | 4 Übungen, alle TODOs gelöst und erklärt (eigene Lösungen) |
| `AP02_2_…`, `AP02_3_Probepruefung_…` | eigene Probeprüfungen (zu AP02 gibt es keine offizielle) |

## Vorgehen pro Aufgabe (60 Minuten pro AP)

1. **Aufgabe lesen**, ein Schlüsselwort markieren (z.B. «Kosten», «Konsistenz», «Normierung», «hit@k»).
2. **Suchen:** `Ctrl+Shift+F` (Suche über alle Dateien in VS Code) mit dem Schlüsselwort, oder `Ctrl+F` in der
   offenen Datei. AP01-Theorie: **Stichwortverzeichnis** am Ende; AP02-Theorie: **Glossar A–Z**.
3. **Teil A:** beurteilen → **Fachbegriff** → mit den **Zahlen der Aufgabe** begründen. 1–2 Sätze pro Teilfrage.
4. **Teil B:** Ausgabe lesen → Tabelle «Symptom → Fehler» → Antwortmuster «Fehler / Korrektur / Folge (still oder Absturz)».
5. **Teil C:** Rezept kopieren, **Variablennamen anpassen**, ausführen, Ergebnis auf Plausibilität prüfen.
6. **Zeit:** Nach 20 Minuten auf einer Teilaufgabe weitergehen; Teilpunkte sammeln.

## Vor der Prüfung einrichten (einmal, bis Sonntag 13.12.)

1. Repository lokal holen: in VS Code `Ctrl+Shift+P` → **Git: Clone** → `https://github.com/nilsm0123/LN2` →
   z.B. in `Dokumente`. (Oder auf GitHub **Code → Download ZIP** und entpacken.)
2. In VS Code **File → Open Folder** → `LN2/PRUEFUNG_Nachschlagen`.
3. Extensions **Python** und **Jupyter** installiert? Ein `.ipynb` öffnen, Kernel wählen. Im Terminal einmal:
   `pip install pandas scikit-learn faiss-cpu networkx langchain-text-splitters pypdf ipykernel`
   Danach in `AP01_3_Code_Rezepte.ipynb` und `AP02_4_Code_Rezepte.ipynb` je **Run All**: kein Fehler = bereit.
4. Markdown schöner lesen: Rechtsklick auf eine `.md` → **Open Preview** (`Ctrl+Shift+V`). Suchen geht aber nur in
   der normalen Ansicht zuverlässig.
5. Testlauf: Suche nach `nunique`, `normalize`, `predecessors`, `Cohen` – kommt jeweils ein Treffer?

## Die 6 Sätze, die fast immer passen

- «Ein JSON Schema/festes Format garantiert die **Form**, nicht die **Richtigkeit** → gegen Gold Labels evaluieren.»
- «**Konsistenz ≠ Korrektheit**: fünfmal dasselbe falsche Label ist konsistent.»
- «Der Prompt fällt bei **jedem Aufruf** an; Kosten = Tokens / 1 Mio. × Preis.»
- «Ohne **L2-Normierung** ist das Skalarprodukt keine Cosine Similarity (Werte > 1, falsche Reihenfolge).»
- «Ohne **Grounding-Satz** und **Schwelle** halluziniert das Modell statt zu verweigern.»
- «**Retrieval und Generation getrennt bewerten**: hit@k sagt nichts darüber, ob die Antwort belegt ist.»
