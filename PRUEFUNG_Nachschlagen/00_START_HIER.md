# START HIER – Spick-Set für die LN2-Prüfung (14.12.2026, 08:00–11:45)

**Erlaubt:** eigene Unterlagen. **Verboten:** generative KI (auch Copilot). Im Prüfungsnotebook wird kein Modell
aufgerufen; die Modellausgaben liegen als Dateien vor.

**Nur diesen Ordner offen haben.** Alles andere im Repository ist Übungsmaterial.

## Welche Datei für welche Aufgabe?

| Aufgabe | AP01 (W10 + W13) | AP02 (W11 + W12) |
|---|---|---|
| **Teil A** Konzeptfrage («Hat er recht? Begründen Sie.») | `AP01_1_Theorie.md` | `AP02_1_Theorie.md` |
| **Teil B** Fehler finden und korrigieren | `AP01_2_Fehler_TypB.md` | `AP02_2_Fehler_TypB.md` |
| **Teil C** Code ergänzen | `AP01_3_Code_Rezepte.ipynb` (R01–R28, lauffähig) | `AP02_3_Code_Sammlung.ipynb` (K01–K41) |
| W13-Code (nur zum Verstehen) | `AP01_3b_Code_W13.ipynb` (M01–M18) | – |

Zusätzlich lauffähig ohne Keys (AP02): `../03_W11_LLM_RAG/W11_Rezepte.ipynb`, `../04_W12_RAG_Eval/W12_Rezepte.ipynb`.

## Vorgehen pro Aufgabe (60 Minuten pro AP)

1. **Aufgabe lesen**, ein Schlüsselwort markieren (z.B. «Kosten», «Konsistenz», «Normierung», «hit@k»).
2. **Suchen:** `Ctrl+Shift+F` (Suche über alle Dateien in VS Code) mit dem Schlüsselwort, oder `Ctrl+F` in der
   offenen Datei. In den Theorie-Dateien hilft das **Stichwortverzeichnis** am Ende.
3. **Teil A:** beurteilen → **Fachbegriff** → mit den **Zahlen der Aufgabe** begründen. 1–2 Sätze pro Teilfrage.
4. **Teil B:** Ausgabe lesen → Tabelle «Symptom → Fehler» → Antwortmuster «Fehler / Korrektur / Folge (still oder Absturz)».
5. **Teil C:** Rezept kopieren, **Variablennamen anpassen**, ausführen, Ergebnis auf Plausibilität prüfen.
6. **Zeit:** Nach 20 Minuten auf einer Teilaufgabe weitergehen; Teilpunkte sammeln.

## Vor der Prüfung einrichten (einmal, bis Sonntag 13.12.)

1. Repository lokal holen: in VS Code `Ctrl+Shift+P` → **Git: Clone** → `https://github.com/nilsm0123/LN2` →
   z.B. in `Dokumente`. (Oder auf GitHub **Code → Download ZIP** und entpacken.)
2. In VS Code **File → Open Folder** → `LN2/PRUEFUNG_Nachschlagen`.
3. Extensions **Python** und **Jupyter** installiert? Ein `.ipynb` öffnen, Kernel wählen, das Setup der
   `AP01_3_Code_Rezepte.ipynb` einmal ausführen (braucht `pandas`, `scikit-learn`).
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
