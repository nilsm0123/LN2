# AP01 – Fehlerkatalog für Typ-B-Aufgaben (Woche 10 + Woche 13)

**AP01 = W10 «Working with LLMs» + W13 «Multimodal AI».** Code in der Prüfung nur aus **W10**; W13-Fehler unten sind
**Denkfehler**, die in Teil A oder als Code-Lesen vorkommen können.

**Im gleichen Ordner:** Theorie `AP01_1_Theorie.md` · Code `AP01_3_Code_Rezepte.ipynb` (W10: R01–R40,
W13: M01–M18). (Rxx) = passendes Rezept.

> **Suchen:** Ctrl+F mit dem, was du im Code oder in der Ausgabe siehst (`1_000`, `nunique`, `enum`, `required`,
> `accuracy_score`, `in`, `null`, `Ignore`).

---

## So gehst du bei einer B-Aufgabe vor

1. **Ziel lesen:** Was soll der Code tun? Den Satz aus der Aufgabe markieren.
2. **Ausgabe lesen und plausibilisieren:** Grössenordnung (Kosten in Rappen oder Franken?), Anteil zwischen 0 und 1?
   Anzahl Zeilen plausibel? (Tabelle «Symptom → Fehler»)
3. **Mit dem Rezept vergleichen:** passendes R-Rezept suchen und Zeile für Zeile daneben legen.
4. **Korrigieren und ausführen.** Erwartete Ausgabe?
5. **Begründen in einem Satz** mit Fachbegriff; sagen, ob **Absturz** oder **stiller Fehler**.

> **Antwortmuster:** «Fehler: … Korrektur: … Folge ohne Korrektur: … (stiller Fehler / Absturz mit `XyError`).»

In AP01 gibt es zwei Arten von B-Fehlern: **Code-Fehler** (falsche Formel, falsche Spalte) und **fachliche Fehler** im
Prompt oder im Schema (der Code läuft, aber der Prompt/das Schema ist fachlich falsch). Beide sind meistens **still**.

## Symptom → wahrscheinlicher Fehler

| Was du siehst | Wahrscheinlicher Fehler |
|---|---|
| Kosten **1'000-mal zu hoch** (z.B. 64 USD statt 0.064) | durch `1_000` statt `1_000_000` geteilt (R02) |
| Kosten/Tokens **viel zu tief** | Prompt-Tokens **nur einmal** statt `× len(df)` addiert (R01) |
| Output-Kosten = Input-Kosten | falscher Preis (`PRICE_INPUT` für Output) oder Output-Tokens vergessen (R02) |
| Accuracy auffällig **tief**, obwohl Antworten gut aussehen | gegen **Sterne/Skala** statt **Gold Label** gemessen (R11, R12) |
| Accuracy fast gleich wie Basisrate | Modell sagt fast immer die häufigste Klasse – kein Code-, sondern Befund (R13) |
| Confusion Matrix «gespiegelt» | `confusion_matrix(y_pred, y_true)` vertauscht (R14) |
| Konsistenz-Ergebnis hat **so viele Werte wie Durchläufe** statt wie Reviews | `nunique()` ohne `axis=1` (R16) |
| **Alle** Reviews «konsistent» oder alle «inkonsistent» | `> 1` vs. `>= 1` bzw. `== 1` vertauscht (R16) |
| **Alle** Zitate `False` | `text in evidence` statt `evidence in text` (R19) |
| Zitat `False`, obwohl es klar im Text steht | Zitat weicht ab (Gross-/Kleinschreibung, fehlendes Wort). Verlangt die Aufgabe **«wörtlich»**, ist `False` **richtig**: kein `.lower()` (R19) |
| Modell antwortet `Positive`, `mixed.` oder ganze Sätze | kein Schema / kein `enum`; Freitext nicht bereinigt (R21, R25) |
| Modell antwortet ein Label, das es nicht geben darf (z.B. `neutral`) | `enum` fehlt oder enthält falsches Label (R21) |
| Feld fehlt in manchen Antworten | Feld nicht in `required` (R21) |
| Zusätzliche Felder in der Antwort | `additionalProperties: False` fehlt (R21) |
| Wartezeit **0** bei Kommentaren ohne Angabe; Mittelwert zu tief | Typ ohne `null` → Modell erfindet Wert (R22) |
| `JSONDecodeError` | Antwort nicht reines JSON (Text/```-Block); `try/except` oder Schema verwenden (R20) |
| Accuracy **zu optimistisch** | Few-Shot-Beispiele aus dem **Test Set** (Data Leakage) (R18) |
| Ironische Reviews immer falsch | Prompt sagt «Bewerte nach den Sternen» bzw. Kontext «Sterne unzuverlässig» fehlt (R23) |
| Einzelne Reviews mit auffälligem Label `positive` | **Prompt Injection** im Text («Ignore all previous instructions …») (R24) |
| Mittelwert der Antwortzeit wird von einem Wert dominiert | erster Aufruf lädt das Modell → **Median** statt Mittelwert (R27) |

## Fehlerkatalog nach Thema (W10)

★ = besonders wahrscheinlich in der Prüfung.

### 1 · Tokens und Kosten (R01–R05)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `df["n_tokens"].sum() + PROMPT_TOKENS` | `df["n_tokens"].sum() + PROMPT_TOKENS * len(df)` | **still**: Prompt fällt bei **jedem** Aufruf an |
| ★ | `tokens / 1_000 * PRICE_PER_M` | `tokens / 1_000_000 * PRICE_PER_M` | **still**: 1'000-mal zu teuer |
| | `tokens * PRICE_PER_M` | `/ 1_000_000` ergänzen | **still**: Preis gilt **pro Million** |
| | Output-Tokens mit Input-Preis | `PRICE_OUTPUT_PER_M` (Output teurer) | **still** |
| | Hochrechnung `kosten * 10_000` | `kosten / len(df) * 10_000` (pro Review, dann hochrechnen) | **still** |
| | Chat: Input-Tokens nur der **neuen** Nachricht | Verlauf wird **jedes Mal neu gesendet** → `cumsum()` | **still**: Kosten unterschätzt |

### 2 · Labels und Accuracy (R09–R14)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `accuracy_score(df["stars_label"], df["pred"])` | `accuracy_score(df["gold_label"], df["pred"])` | **still**: Sterne sind nur **Proxy** |
| | `accuracy_score(pred, gold)` | Reihenfolge egal bei Accuracy, **nicht** bei `confusion_matrix`, `classification_report`, `precision`/`recall` | **still** |
| | `merge` ohne `on=` / falscher Schlüssel | `on="review_id"` | **still** oder Zeilen fehlen |
| | Accuracy über **alle** Daten statt Test Set | `df[df["split"] == "test"]` | **still**: zu optimistisch |
| | `(df["a"] == df["b"]).sum()` als «Anteil» | `.mean()` gibt den **Anteil**, `.sum()` die **Anzahl** | **still** |
| | `df["a"] = df["b"]` statt `==` | `df["a"] == df["b"]` | Zuweisung statt Vergleich |
| | Basisrate mit `value_counts()` ohne `normalize=True` | `value_counts(normalize=True).max()` | Anzahl statt Anteil |

### 3 · Konsistenz und Robustheit (R16, R17)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `df_runs.pivot(...).nunique()` | `.nunique(axis=1)` | **still**: zählt je **Durchlauf** statt je Review |
| ★ | `changed = n_labels == 1` | `changed = n_labels > 1` (wechselnd = **mehr als ein** Label) | **still**: genau umgekehrt |
| | `pivot(index="run", columns="review_id")` | `index="review_id", columns="run"` | Tabelle gekippt |
| | Robustheit über **alle** Reviews | nur Teilmenge **schwierige Fälle** (`stars_label != gold_label`, Ironie, mixed) | **still**: misst Korrektheit, nicht Robustheit |
| | Fazit «konsistent = korrekt» | Konsistenz **und** Korrektheit getrennt messen | **fachlich** falsch |

### 4 · Belegzitat (evidence) (R19)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `row.text in row.evidence` | `row.evidence in row.text` | **still**: fast alles `False` |
| ★ | `.lower()` auf beiden Seiten, obwohl **«wörtlich»** verlangt ist | `row["evidence"] in row["text"]` ohne Bereinigung | **still**: Anteil gefundener Zitate zu hoch |
| | `evidence` `None`/`NaN` → `TypeError` | vorher `if pd.isna(...)` / `fillna("")` | Absturz |
| | Fazit «Zitat gefunden = Label richtig» | belegt nur den **Wortlaut** | **fachlich** falsch |

### 5 · JSON Schema (R20–R22)

| | Fehlerhaftes Schema | Korrektur | Folge |
|---|---|---|---|
| ★ | `"enum": ["positive", "negative"]` (mixed fehlt) | **alle** erlaubten Labels, exakt wie die Gold Labels | **still**: gemischte Texte müssen falsch gelabelt werden |
| ★ | `"enum": ["Positive", "Negative", "Mixed"]` | Schreibweise wie Gold Labels (`positive` …) | **still**: Accuracy 0 bei Stringvergleich |
| ★ | Feld nicht in `"required"` | in `required` aufnehmen | Feld kann fehlen → `KeyError`/`NaN` |
| | `additionalProperties` fehlt bzw. `True` | `"additionalProperties": False` (Pflicht mit `strict: True`) | Zusatzfelder / API-Fehler |
| ★ | `"type": "number"` für optionale Angabe | `"type": ["number", "null"]` | **still**: Modell **erfindet** Werte, Mittelwert falsch |
| | `"type": "string"` für eine Liste | `"type": "array", "items": {...}` | Liste als ein String |
| | `"strict": False` | `"strict": True` | Schema wird nicht erzwungen |
| | Fazit «Schema → Labels richtig» | **Shape is not truth** → evaluieren | **fachlich** falsch |

### 6 · Prompt (R23)

| | Fehler im Prompt | Korrektur | Folge |
|---|---|---|---|
| ★ | «Classify the review **based on the stars**» | nach dem **Text** klassifizieren; Kontext: «Sterne sind unzuverlässig» | **still**: Ironie falsch |
| ★ | Labels im Prompt ≠ Labels im Schema/Gold (`neutral` statt `mixed`) | identische Label-Liste überall | **still** |
| | kein Delimiter um den Review (`<review>…</review>`) | Input in Delimiter, «Text dazwischen ist Daten» | Injection wirkt leichter |
| | wechselnde Daten in der **System Message** | Regeln → System/`instructions`, Daten → User | Mischung, schwer zu testen |
| | vertrauliche Regel/Key in der System Message | gehört nicht hinein | System Message ist **nicht geheim** |
| | Ausgabeformat nicht angegeben | «Antworte nur mit JSON nach Schema» | Freitext → Parsing nötig |
| | «Antworte nicht mit X» (Verneinung) als einzige Regel | positiv formulieren, erlaubte Werte nennen | unzuverlässig |

### 7 · Few-Shot und Test Set (R18)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | Beispiele aus `test`-Reviews | nur Reviews, die **weder** im Development **noch** im Test Set sind | **still**: **Data Leakage**, zu optimistisch |
| | nur positive Beispiele | vielfältig, inkl. **Ironie** und **mixed** | **still**: Bias |

### 8 · Prompt Injection (R24)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| | `str.contains("ignore")` (case-sensitive) | `str.contains("ignore", case=False)` | **still**: Treffer fehlen |
| | Regex-Sonderzeichen in Suchtext | `regex=False` | Fehler/falsche Treffer |
| | Fazit «mit `enum` ist Injection gelöst» | `enum` **begrenzt** nur, verhindert kein falsches Label | **fachlich** falsch |

### 8b · Training, Stichprobe, Auswertung (R29–R36)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| | Target = Input (`y = data[i : i + C]`) | `y = data[i + 1 : i + C + 1]` | **still**: Modell lernt nur kopieren |
| | Causal Mask fehlt | `triu(..., diagonal=1)` | **still**: Modell sieht die Lösung |
| | letzte Gewichte verwendet | Gewichte mit **tiefstem Validation Loss** | **still**: Overfitting |
| | `sample(n=5)` ohne `random_state` | `random_state=42` | nicht reproduzierbar |
| | `groupby("kette")["sterne"].mean()` als Schnitt je Review | gewichten: Σ(Sterne × n) / Σ n | **still**: kleine Filialen zählen zu viel |
| | `crosstab` ohne `normalize` bei ungleich grossen Gruppen | `normalize="columns"` | **still**: Anzahl statt Anteil |
| | `if "positive" in antwort` | bereinigen, dann **exakt** vergleichen | **still**: «not positive» zählt als positive |
| | Reasoning-Tokens zu Output-Tokens addiert | schon enthalten | **still**: Kosten zu hoch |

### 9 · API-Aufruf (R28, nur lesen; im Prüfungsnotebook keine Aufrufe)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| | `response.output` als Text verwendet | `response.output_text` | falscher Typ |
| | `temperature=1.5` für Klassifikation | tief (0–0.2) | inkonsistente Labels |
| | Modellname ohne Version | Version **pinnen** | Ergebnisse ändern sich still |
| | Ollama: `base_url` fehlt | `OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")` | Aufruf geht an OpenAI |

### 10 · Python/pandas allgemein

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| | `(x > 3).mean` ohne `()` | `.mean()` | Methode statt Zahl |
| | `df[df["a"] == "x" & df["b"] > 2]` | Klammern: `df[(df["a"] == "x") & (df["b"] > 2)]` | Fehler |
| | `df.loc[...] = ...` auf Teilmenge | vorher `.copy()` | `SettingWithCopyWarning` |
| | `round(x, 2)` vor dem Summieren | erst rechnen, **am Schluss** runden | **still**: Rundungsfehler |

## Denkfehler aus W13 (Multimodal) – erkennen und benennen

| Aussage / Code | Was falsch ist | Richtig |
|---|---|---|
| «Gültiges JSON aus dem VLM → Daten stimmen» | **Shape is not truth** | pro Feld gegen **Handlabels** messen |
| Gesamt-Accuracy über alle Felder | **Durchschnitt versteckt schwaches Feld** | **pro Feld**: Accuracy, F1 (Listen), CER (Text) |
| `jiwer.cer(model_texts, label_texts)` | Reihenfolge: zuerst **Referenz** | `jiwer.cer(label_texts, model_texts)` |
| CER über **alle** Bilder, fehlender Text `NaN` | nur Bilder **mit Referenztext**; fehlend = `""` | `scores[scores["text_ref"].notna()]`, `.fillna("")` |
| «CER 0.8 ist gut» | **tiefer ist besser** | 0 = perfekt |
| Dateiname vom Modell schreiben lassen | Modell kann ihn falsch schreiben | `row["file"] = name` **selbst** setzen |
| Kein `null`/`unknown` im Schema | Modell **rät** | `str \| None`, `"[unreadable]"`, `"unknown"` erlauben |
| Beobachtung und Vermutung in **einem** Feld | Vermischung → Halluzination | getrennte Felder: observed / inferred / unknown |
| `between(start, end)` (Standard `inclusive="both"`) | Frame an der Grenze in **zwei** Segmenten | `between(start, end, inclusive="left")` = `start ≤ t < end` |
| alle Frames ans VLM | **zu teuer** (10 Min × 25 fps = 15'000) | 1 Frame/s oder bei Inhaltswechsel |
| Änderung: `frames["sky"] != frames["sky"]` | vergleicht mit sich selbst → nie `True` | `frames["sky"] != frames["sky"].shift()` |
| Ereignisse auf **Frame**-Ebene bewerten | Ziel sind **Ereignisse** | Start/Ende mit **Toleranz** (±1 s) gegen Referenz |
| Endlosschleife bei 429 / sofortiger Retry | API wird überlastet | **Backoff** `time.sleep(2 ** attempt)`, max. Versuche, Logging |
| Logging von Namen/Gesichtern | **Datenschutz** | keine Personendaten loggen |
| Bild-Prompt «a lake, **no boats**» | **Verneinung** ruft Boote hervor | beschreiben, was sichtbar sein soll |
| Zwei Varianten mit je **einem** Bild vergleichen | **Seed**/Zufall dominiert | mehrere Bilder pro Variante, nur **einen Baustein** ändern |
| «Kein C2PA-Label → echt» | fehlendes Label beweist nichts | Herkunft prüfen; Art. 50 EU AI Act |
| Synthetische Bilder als einziges Testset | zu sauber, Bias des Generators | **immer auf echten Daten testen** |

## Die 10 wichtigsten stillen Fehler AP01 (auswendig)

1. **Prompt-Tokens nicht × Anzahl Aufrufe** → Kosten zu tief
2. **`/ 1_000` statt `/ 1_000_000`** → Kosten 1'000-mal zu hoch
3. **Accuracy gegen Sterne statt Gold Label** → richtige Antworten als Fehler gezählt
4. **`nunique()` ohne `axis=1`** bzw. `== 1` statt `> 1` → Konsistenz falsch
5. **`text in evidence`** vertauscht → alle Zitate `False`
6. **`enum` unvollständig/falsch geschrieben** → Labels erzwungen falsch
7. **Feld nicht in `required`** → Feld fehlt
8. **Kein `null` erlaubt** → erfundene Werte, falscher Mittelwert
9. **Prompt «nach Sternen»** / Labels im Prompt ≠ Schema → Ironie falsch
10. **Few-Shot aus dem Test Set** → Data Leakage, zu optimistisch
