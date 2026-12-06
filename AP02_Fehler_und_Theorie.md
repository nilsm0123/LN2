# AP02 – Fehlerkatalog (Teil B) und Theorie mit Fachbegriffen (Teil A)

Woche 11 (Language Models, RAG) und Woche 12 (Tokens, Embeddings, Knowledge Graph, Evaluation). Grundlage: die vier
ZHAW-Übungen `LLM-Intro`, `RAG-with-vector`, `RAG-and-embeddings`, `RAG-graphs-and-eval`, die Slides W11/W12 und
die Probeprüfungen P1–P3. Stand 06.12.2026.

Code zum Nachschlagen: `AP02_Code_Sammlung.ipynb` (K01–K41). Ausführbar ohne Keys: `W11_Rezepte.ipynb`,
`W12_Rezepte.ipynb`. Ausführliche Theorie: `LN2_Theorie_2_W11` und `LN2_Theorie_3_W12` im Projekt.

---

# TEIL 1 · FEHLERKATALOG FÜR TEIL B

## So gehst du bei einer B-Aufgabe vor

1. **Ziel lesen:** Was soll der Code tun? Den Satz aus der Aufgabe unterstreichen.
2. **Ausgabe lesen:** Die Ausgabe des fehlerhaften Codes verrät oft schon den Fehler (siehe Tabelle «Symptom → Fehler»).
3. **Zeile für Zeile mit dem Muster vergleichen:** passendes K-Muster aus der Code-Sammlung suchen (Ctrl+F) und daneben legen.
4. **Korrigieren und ausführen.** Kommt jetzt die erwartete Ausgabe?
5. **Begründen in einem Satz** mit Fachbegriff, und sagen, ob der Fehler **abstürzt** oder **still** ist.

> **Antwortmuster:** «Fehler: … Korrektur: … Folge ohne Korrektur: … (stiller Fehler / Absturz mit `XyError`).»

**Stiller Fehler:** Der Code läuft ohne Fehlermeldung, nur das Ergebnis ist falsch. Diese Fehler sind in der
Prüfung besonders beliebt, weil man sie nur durch **Lesen der Ausgabe** findet.

## Symptom → wahrscheinlicher Fehler

| Was du in der Ausgabe siehst | Wahrscheinlicher Fehler |
|---|---|
| Similarity-Wert **über 1** | **L2-Normierung fehlt** (bei Chunks oder Frage) |
| Derselbe Chunk mehrfach in den Treffern, oft der **letzte** | `idx == -1` nicht abgefangen bzw. `k > ntotal`; oder `add` zweimal ausgeführt |
| `ntotal` doppelt so gross wie die Anzahl Chunks | `faiss_index.add(...)` zweimal ausgeführt |
| Treffer sind die **unähnlichsten** Chunks (tiefe Scores oben) | `argsort` ohne Minus / `ascending=True` |
| **Leere** Trefferliste, obwohl es Kandidaten gibt | Graph: `successors` statt `predecessors`, Präfix `chunk:` nicht entfernt; `allowed_chunk_ids=[]` |
| Treffer aus dem **falschen Jahr** | Datumsfilter fehlt oder Datum im Format `TT.MM.JJJJ` verglichen |
| **Alle** Zitate `False` | `in` vertauscht (`kontext in zitat`) |
| hit@k **auffällig hoch** | Initiative statt Gold-**Chunk** verglichen |
| Recall **sinkt**, wenn k grösser wird | durch `k` statt durch `len(relevant)` geteilt (das ist Precision) |
| Verweigerungsquote **0** oder **unplausibel** | Verweigerungssatz nicht wörtlich bzw. `str.contains` statt `==` |
| `nan` als Urteil / `KeyError: 'choice'` / `'probability'` | `refusal` nicht abgefangen |
| `TypeError: list indices must be integers` | `["answers"]` ohne `[0]`, `choices.message` ohne `[0]` |
| `TypeError: ... unexpected keyword argument` | Parametername falsch: `message=`, `max_token=`, `input=` bei Google |
| `KeyError: 'contex'` beim `.format` | Platzhalter im Template falsch geschrieben |
| `ValueError` beim Splitter | `chunk_overlap >= chunk_size` |
| `not enough values to unpack` / Assertion in `search` | Frage als `(d,)` statt `(1, d)`: `encode(query)` statt `encode([query])`, `[ ]` vergessen |
| Antwort klingt gut, hat aber **Details, die nicht im Kontext stehen** | Grounding-Satz fehlt im Prompt |
| Antwort ohne Quellen / nicht nachprüfbar | `retrieved` nicht zurückgegeben oder Quelle beim `join` verloren |
| Rollen `['system','user','user','user']` | eigene Antwort als `user` statt `assistant` angehängt |
| Nur 1–2 Nachrichten bei einer Folgefrage | `messages = [...]` neu erstellt statt `append` |
| `"..."` hinter einer kurzen Antwort | Kürzen ohne `if len(...) > 400` |
| `key configured: False` / `None` | `.env` fehlt, falscher Ordner, `load_dotenv()` fehlt, Name falsch |
| HTTP **401** | Key ungültig bzw. falscher Key zur `base_url` |

## Fehlerkatalog nach Pipeline-Schritt

★ = kommt in den Übungen und Probeprüfungen besonders oft vor.

### 1 · API-Keys und Modellaufrufe

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `api_key="sk-abc..."` im Code | `os.getenv("OPENAI_API_KEY")` nach `load_dotenv()` | Key landet auf GitHub (Sicherheit) |
| | `load_dotenv()` vergessen | einmal am Anfang aufrufen | Key ist `None` → später 401 |
| ★ | DeepInfra ohne `base_url` | `OpenAI(api_key=..., base_url="https://api.deepinfra.com/v1/openai")` | 401 (Key passt nicht zu OpenAI) |
| ★ | `chat.completions.create(message=[...])` | `messages=[...]` | Absturz `TypeError` |
| ★ | `max_token=200` | `max_tokens=200` | Absturz `TypeError` |
| ★ | `response.choices.message.content` | `response.choices[0].message.content` | Absturz (Liste) |
| | `messages={"role": "user", ...}` (Dict statt Liste) | `messages=[{...}]` | Absturz |
| | Google: `generate_content(input=prompt)` | `contents=prompt` | Absturz |
| | OpenAI Responses: `response.text` | `response.output_text` | Absturz `AttributeError` |
| | Anthropic ohne `max_tokens` | `max_tokens=4096` (Pflicht) | Absturz |
| | Anthropic: `return response.content` | Blöcke mit `type == "text"` sammeln | Liste von Objekten statt Text |
| | `EMBEDDING_MODEL` für die Antwort benutzt | `MODEL_NAME` (generatives Modell) | Fehler: Embedding-Modell kann nicht antworten |

### 2 · Decisions API

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `refusal` nicht abgefangen | `if result["type"] == "refusal": ...` **vor** `choice`/`probability` | `KeyError` oder `nan` (still) |
| ★ | `return response.json()["answers"]` bei **einer** Frage, dann `result["choice"]` | `["answers"][0]` | `TypeError` (Liste) |
| | `"questions": grounding_question` | `"questions": [grounding_question]` (Liste) | Fehler 400 |
| | `response.json` ohne `()` | `response.json()` | Methode statt Daten |
| | `raise_for_status()` fehlt | ergänzen | Fehler (401) erst später, unklare Meldung |
| | `"Authorization": openai_api_key` | `f"Bearer {openai_api_key}"` | 401 |
| | `probability` als Wahrscheinlichkeit der **Wahl** gelesen | `probability` = P(**Ja**); bei `choice` → `confidence` | Fehlinterpretation |
| | eigenes Label nach **Weltwissen** vergeben | nur nach dem **Kontext** (historisch richtig, nicht im Kontext → INSUFFICIENT_EVIDENCE) | falsche Referenz |
| | Schwelle `> 0.5` vs. `>= 0.5` | wie in der Aufgabe verlangt | Randfall falsch |

### 3 · Dokumente und Chunking

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `chunk_overlap=900, chunk_size=800` | Overlap < Size, Richtwert 10–20 % | `ValueError` |
| ★ | Quelle nicht im Dictionary (`{"chunk_text": chunk}`) | `"source": doc["source"]`, `"chunk_id": ...` | **still**: kein Filter, kein Zitat |
| ★ | Chunk länger als `max_seq_length` (z.B. 800 Zeichen bei 128 Tokens) | kleinere `chunk_size` oder Modell mit grösserem Limit | **still**: **Truncation**, Ende nicht auffindbar |
| | `enumerate` als ab 1 gedacht | zählt ab **0** | Off-by-one |
| | `reader.pages[page]` | `reader.pages[page - 1]` | falsche Seite (still) |
| | `page.extract_text()` ohne `or ""` | `or ""` | `None` im Text → Fehler beim `join` |
| | Splitter auf alle Dokumente zusammen statt pro Dokument | Schleife `for doc in documents` | Chunks über Dokumentgrenzen, Quelle falsch |

### 4 · Embeddings und Normierung

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | **Normierung vergessen** (Chunks oder Frage) | `faiss.normalize_L2(...)` bzw. `normalize_embeddings=True` auf **beiden** Seiten | **still**: Werte > 1, falsche Reihenfolge |
| ★ | Frage mit **anderem** Embedding-Modell als die Chunks | dasselbe Modell | Shape-Fehler oder sinnlose Werte |
| | `vectors.append(...)` statt `extend` | `extend` | Liste von Listen, falsche Shape |
| | `np.array(vectors)` ohne `dtype="float32"` | `dtype="float32"` / `.astype("float32")` | FAISS-Fehler |
| | `x = faiss.normalize_L2(x)` | `faiss.normalize_L2(x)` (in place) | `x` ist `None` |
| | `np.linalg.norm(vectors)` ohne `axis=1, keepdims=True` | `axis=1, keepdims=True` | durch die Gesamtlänge geteilt, falsch normiert |
| | Gemini: Chunks mit `RETRIEVAL_QUERY` | Chunks `RETRIEVAL_DOCUMENT`, Frage `RETRIEVAL_QUERY` | schlechtere Treffer (still) |

### 5 · FAISS und Retrieval

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `IndexFlatIP(emb.shape[0])` | `shape[1]` (Dimensionen) | Absturz beim `add` |
| ★ | `embedder.encode(query)` bzw. `np.array(...embedding)` ohne `[ ]` | `encode([query])` / `np.array([...])` → Shape `(1, d)` | Absturz in `search` |
| ★ | `for score, idx in zip(scores, indices)` | `zip(scores[0], indices[0])` | Absturz / Arrays statt Zahlen |
| ★ | `k > ntotal` ohne Schutz, `-1` nicht abgefangen | `k = min(k, index.ntotal)`, `if idx == -1: continue` | **still**: `chunks[-1]` = letzter Chunk mehrfach |
| | `chunks[idx]` mit NumPy-Zahl | `chunks[int(idx)]`, `float(score)` | meist ok, aber unsaubere Typen beim Speichern |
| | `add` zweimal ausgeführt | Index neu bauen; `ntotal` prüfen | **still**: Duplikate in den Treffern |
| ★ | `np.argsort(scores)` | `np.argsort(-scores)` | **still**: unähnlichste zuerst |
| | `sort_values("similarity")` | `ascending=False` | **still**: unähnlichste zuerst |
| | `Q @ E` statt `Q @ E.T` | `.T` | `shapes not aligned` |
| | nur Index gespeichert, `chunk_records` nicht | beides speichern, `ntotal == len(...)` prüfen | Treffer ohne Text |
| | `pickle.dump` mit `"w"` | `"wb"` / beim Laden `"rb"` | Fehler (binär) |

### 6 · Schwelle und Verweigerung

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `scores.mean() < SCHWELLE` | **bester** Treffer: `max()` bzw. `retrieved[0]["similarity"]` | verweigert zu oft (still) |
| | Schwelle aus anderem Modell übernommen | an **diesen** Daten kalibrieren (positive/negative Fragen) | falsche Trennung |
| | Schwelle an zu wenigen Fragen bestimmt | mehr Kalibrierfragen, auch umschriebene | **Fehlalarme** |
| | vage Frage mit Verweigerung behandelt | **Rückfrage** / **Query Rewrite** | unnötige Verweigerung |

### 7 · Prompt

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | **Grounding-Satz fehlt** («Use only the context …») | ergänzen | **still**: **Halluzination**, Allgemeinwissen |
| ★ | Verweigerungssatz frei formuliert («Sag, wenn du es nicht weisst») | **wörtlich** vorgeben: `answer exactly: I don't know based on the provided context.` | Verweigerungsquote nicht zählbar |
| ★ | `{contex}` im Template | `{context}`; Platzhalter = Namen in `.format(...)` | `KeyError` |
| | andere `{ }` im Template (z.B. JSON-Beispiel) | verdoppeln `{{ }}` | `KeyError`/`ValueError` |
| | Kontext in die **System**-Message | System = Regeln, **User** = Kontext + Frage | schlechtere Trennung, Regeln wechseln je Frage |
| | Prompt-Vorlage ohne «Gib nur … zurück» (Eval-Frage, Rewrite) | ergänzen | Einleitung/Erklärung landet in der Suche |
| | Eval-Frage-Prompt ohne «Initiative nennen» | ergänzen | unbeantwortbare Fragen, tiefe hit@k |

### 8 · Generation und Antwort

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `return answer` (ohne Treffer) | `return answer, retrieved` | **still**: nicht nachprüfbar (Traceability) |
| ★ | `answer = generate_answer(q)` | `answer, used = generate_answer(q)` | Tupel statt Text |
| ★ | Kontext = **alle** Chunks statt der Treffer | nur `retrieved` | Retrieval wirkungslos, Token-Kosten |
| | Kontext = Vektoren statt Texte | **Texte** der Treffer | Unsinn: LLM liest Text |
| | `"\n\n".join(item["chunk_text"] ...)` ohne Quelle | `f"[{item['chunk_id']}] {item['chunk_text']}"` | Quelle verloren, kein Zitat |
| | `answer_question` ruft das LLM auch ohne Treffer auf | `if not hits: return "No evidence found..."` | Antwort ohne Grundlage |

### 9 · Chat-Verlauf (System/User/Assistant)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | eigene Antwort mit `"role": "user"` angehängt | `"role": "assistant"` | **still**: Modell verwechselt Sprecher |
| ★ | `messages = [{"role": "user", "content": follow_up}]` | `messages.append(...)` (Verlauf behalten) | **still**: Modell kennt den Kontext nicht |
| ★ | `final = answer[:400] + "..."` | nur wenn `len(answer) > 400` | **still**: «…» bei kurzen Antworten |
| | letzte Nachricht ist `assistant` | letzte muss `user` sein | Fehler bzw. keine neue Antwort |
| | `role: "System"` / `"assistent"` | `"system"`, `"assistant"` (klein, englisch) | Fehler 400 |
| | Folgefrage mit **neuem** Retrieval erwartet | Folgefrage nutzt den Kontext der ersten User-Nachricht | Missverständnis (Teil A) |

### 10 · Knowledge Graph

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `graph.successors("topic:" + topic)` | `predecessors` (Kanten zeigen **von** der Initiative weg) | **still**: leere Liste |
| ★ | `ids.append(node)` mit Präfix `"chunk:"` | `node.replace("chunk:", "")` | **still**: keine ID passt, keine Treffer |
| ★ | Datum `"28.02.2016"` als Text verglichen | Format `JJJJ-MM-TT` oder echte Datumswerte | **still**: falsche Initiativen |
| | `date_from < vote_date < date_to` (ohne `=`) | `<=` | Randtag fehlt |
| | Jahr als Zahl mit Text verglichen (`2016 <= "2016-02-28"`) | `date[:4] == str(year)` oder `.startswith(str(year))` | `TypeError` |
| | Graph-Filter **nach** der Vektorsuche (nur Top 5 filtern) | **zuerst** filtern, dann suchen (`allowed_chunk_ids`) | zu wenige Treffer |
| | Knotenname `"topic:Steuern"` statt `"topic:steuern"` | exakt wie in den Metadaten | `NetworkXError` / leer |

### 11 · Evaluation

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| ★ | `hit = row["initiative"] in retrieved_initiatives` | `row["chunk_id"] in retrieved_chunk_ids` | **still**: hit@k zu gut |
| ★ | `precision = ... / len(relevant)` | `/ K` | das wäre Recall |
| ★ | `recall = gefunden / k` | `/ len(relevant)` | das wäre Precision |
| | Rewrite-Vergleich mit anderem K oder anderen Fragen | alles gleich lassen, nur **eine** Sache ändern | unfairer Vergleich |
| | Übereinstimmung inkl. `refusal`-Zeilen | refusals zuerst entfernen | `nan` / falscher Anteil |
| | `pd.crosstab(choice, human_label)` | `crosstab(human_label, choice)`: Zeilen = Referenz | vertauschte Lesart |
| ★ | `zitat in kontext` vertauscht | kurz **in** lang | **still**: alle `False` |
| | Zahlen mit Hochkomma (`12'000`) nicht bereinigt | `.replace("'", "")` vor `re.findall` | 12 und 000 als erfundene Zahlen |
| | `random.sample` ohne `random.seed` | `random.seed(7)` | jedes Mal andere Stichprobe |
| | Reranking erwartet Gold-Chunk, der nicht unter den Kandidaten ist | erst mehr Kandidaten holen | Reranking kann nichts zurückholen |

### 12 · Python/pandas allgemein (aus Block T)

| | Fehlerhafter Code | Korrektur | Folge |
|---|---|---|---|
| | `df["a"] = df["b"] = df["c"]` statt `==` | `df["a"] = df["b"] == df["c"]` | Zuweisung statt Vergleich |
| | `(x > 128).mean` ohne `()` | `.mean()` | Methode statt Zahl |
| | `x > 128.mean()` (Klammern) | `(x > 128).mean()` | Fehler |
| | `"Ferientage" in text` bei Kleinschreibung im Text | beide Seiten `.lower()` | **still**: `False` |
| | `merge` ohne `how=` | `how="left"` wenn keine Zeile verloren gehen darf | **still**: Zeilen fehlen |

## Die 10 wichtigsten stillen Fehler (auswendig)

1. **Normierung vergessen** → Werte > 1, falsche Reihenfolge
2. **`-1` nicht abgefangen** / `k > ntotal` → letzter Chunk mehrfach
3. **`argsort` ohne Minus** → unähnlichste zuerst
4. **Grounding-Satz fehlt** → Halluzination
5. **Quelle nicht mitgeführt** / `retrieved` nicht zurückgegeben → nicht nachprüfbar
6. **Chunk > Token-Limit** → Truncation
7. **`successors` statt `predecessors`** bzw. Präfix nicht entfernt → keine Kandidaten
8. **Datum als `TT.MM.JJJJ`** → falscher Zeitfilter
9. **hit mit Initiative statt Chunk** → Kennzahl zu gut
10. **Antwort als `user` angehängt** / Verlauf neu erstellt → Gespräch kaputt

---

# TEIL 2 · THEORIE MIT FACHBEGRIFFEN FÜR TEIL A

## Antwortmuster Teil A

> **Beurteilen → Fachbegriff nennen → mit den Zahlen/Daten der Aufgabe begründen.**
> Beispiel: «Die Antwort ist nicht belegt (**Halluzination**): Der Ja-Anteil von 59.9 % steht in keinem Chunk, und
> der Prompt enthält keinen **Grounding**-Satz.»

Fehlende Fachbegriffe kosten Punkte. Die fett gedruckten Begriffe unten sollten in deinen Antworten vorkommen.

## 1 · Wie LLMs funktionieren (W11 Teil 1)

- Ein **LLM** erzeugt Text **autoregressiv**: Es sagt **Token für Token** das wahrscheinlichste nächste Token voraus
  (**Next-Token-Prediction**). Sein Wissen steckt in den **Gewichten** aus dem **Training**; es schlägt nichts nach.
- Gleicher Prompt, andere Antwort: **Sampling** aus einer **Wahrscheinlichkeitsverteilung** → **Inkonsistenz**.
- **Flüssig ≠ richtig:** Menschen verbinden flüssige Sprache mit Kompetenz. Ein LLM kann plausibel klingende, falsche
  Angaben erfinden (**Halluzination**), z.B. «59.9 % Ja» zur Heiratsstrafe (tatsächlich knapp abgelehnt).
- Drei Arten von Grenzen: **Wissensgrenzen** (veraltet, keine internen Daten, allgemein statt fachspezifisch),
  **Verhaltensgrenzen** (Halluzination, Inkonsistenz, übertrieben selbstsicher), **Projektgrenzen**
  (**Datenschutz**, begrenzte **Erklärbarkeit**, Kosten und Wartung).
- Prompting hilft **teilweise** (Halluzination, Inkonsistenz), aber **nicht** bei fehlendem Zugriff auf interne Daten
  oder fehlender Nachvollziehbarkeit.
- **Generatives LLM vs. Decision Model:** Das LLM schreibt **freien Text**; seine Sicherheit («90 % sicher») ist
  **nicht kalibriert**. Das **Decision Model** wählt aus einer **festen Menge erlaubter Antworten** und gibt je Option
  eine **Wahrscheinlichkeit** (Softmax) → **Schwellen** möglich. Einsatz: **Routing**, **Guardrails**, Ja/Nein,
  **Entailment** (stützt der Text die Aussage?).
- **Benchmarks** sagen nicht, ob ein Modell **unsere** Quellen kennt oder Unwissen zugibt → an der eigenen Aufgabe testen.
- Offenheit: **API-only** (nur Zugriff, Anbieter kontrolliert Versionen) · **Open-Weight** (Gewichte herunterladbar,
  Trainingsdaten/Code evtl. geschlossen, **Lizenz** gilt) · **Fully Open** (Gewichte + Code + Trainingsdaten-Infos,
  z.B. **Apertus**). **Zugangsweg und Offenheit** sind zwei Dimensionen. **Offen ≠ unabhängig** (Hardware, Rechenleistung,
  Finanzierung bleiben nötig).
- Modellwahl: Qualität an der eigenen Aufgabe, **Kosten** pro Token, Geschwindigkeit, **Kontextfenster**, Sprachen,
  **Datenschutz**, Offenheit, Verhalten bei Unwissen.

## 2 · RAG-Grundlagen (W11 Teil 2)

- **Plain LLM** genügt für Entwürfe, Umformulieren, Zusammenfassen eines **mitgegebenen** Texts. **RAG** braucht es,
  wenn Antworten **faktenbasiert**, **aktuell**, aus **internen Quellen** und **nachprüfbar** sein müssen.
- **Grounding:** Die Antwort an mitgegebene Quellen binden («nur den Kontext verwenden», nichts erfinden, sonst
  verweigern). Grounding macht Antworten **nachvollziehbar, nicht wahr**.
- **RAG = Retrieval Augmented Generation:** ein **System** (keine Modellart), das **vor** der Antwort passende Passagen
  abruft (**Retrieval**), in den Prompt einfügt (**Augmented**) und das LLM antworten lässt (**Generation**).
  **Keine Änderung der Parameter**, kein Training: ein **temporäres Arbeitsgedächtnis**. Bild: **Open Book** statt
  **Closed Book**.
- RAG braucht **zwei Modelle**: **Embedding-Modell** (Text → Vektor, zum Suchen) und **generatives LLM** (Prompt → Text).
- **Plain LLM / RAG / Fine-tuning:** RAG ändert das **Wissen zur Antwortzeit**, **Fine-tuning** das **Verhalten**
  (Stil, Format), ist teuer und löst Aktualität und private Daten **nicht**.
- **Suche für Menschen ≠ Retrieval für Generierung:** Der Mensch sortiert selbst aus; bei RAG landet **jeder** Treffer
  im Prompt.
- Drei Fragen pro Anfrage: welche **Quelle**, welcher **Chunk**, **wie viel** Evidenz (top-k)?
- **Offline:** einlesen, **Chunking**, **einbetten und indexieren**, Updates und **Zugriffsrechte**. **Online:** Frage
  interpretieren, **abrufen**, **Grounding-Prompt**, **generieren**, **Belege** liefern, **verweigern** bei dünner Evidenz.
- Fünf Schritte: **Chunking → Embedding/Index → Retrieval → Grounding-Prompt → Antwort mit Quellen**.
- Werkzeuge (LangChain, LlamaIndex, FAISS, Chroma …) ändern sich schnell; **Design-Entscheide** zählen mehr: Quellenqualität,
  Chunking, Repräsentation/Index, Retrieval-Logik, Grounding-Prompt, **Provenance**, Evaluation/Monitoring.
  Echte Risiken: **stille Fehler**, versteckte **Defaults**.
- **Managed Service vs. eigene Pipeline:** schnell, aber intransparent und **Anbieterabhängigkeit** vs. mehr Aufwand, mehr
  **Kontrolle** und **Governance**.

## 3 · Die Pipeline technisch (W11/W12)

- **Chunk:** Textabschnitt mit **Quelle** (Metadaten für Filter und Zitate). **chunk_size** (Zeichen) zu klein → Kontext
  fehlt; zu gross → Rauschen, Tokens. **chunk_overlap** 10–20 %, < chunk_size. Punkte gibt es für die **Begründung**.
- **Embedding:** **Vektor** (Zeile von Zahlen) mit **Dimensionen** (1536 bei OpenAI, 384 bei MiniLM). Ähnliche Bedeutung →
  ähnliche Vektoren → **semantische Suche** statt **Stichwortsuche**. `.shape` = (**Anzahl Chunks, Dimensionen**).
- **Cosine Similarity:** Winkel zwischen Vektoren (nahe 1 = sehr ähnlich). **L2-Normierung:** jeden Vektor auf Länge 1
  bringen, damit **Skalarprodukt = Cosine** und nur die **Richtung** (Bedeutung) zählt. **Chunks und Frage** normieren.
- **FAISS** = **Vektorindex**. **IndexFlatIP**: **Flat** = exakt, vergleicht mit jedem Vektor; **IP** = **Inner Product**.
  Speichert **nur Zahlen**, liefert **Positionen** → Text über `chunk_records`. Bei Millionen Vektoren **ANN**.
- **Retrieval:** Frage mit **demselben** Modell einbetten → **Query-Vektor** → **top-k** ähnlichste Chunks.
  **Die Suche verweigert nie.**
- **Similarity ≠ Relevanz ≠ Support:** Ähnlich heisst nicht, dass der Chunk die Frage beantwortet (falsches Team,
  falsches Jahr, «Kündigung **nach** der Probezeit»).
- **Grounding-Prompt** = drei Blöcke: **Anweisungen** (**Rolle**, **Aufgabe/Format**, **Grounding**,
  **Verweigerungssatz**) + **Kontext** (Texte der Treffer mit Quelle) + **Frage**. Das LLM bekommt **Texte, keine
  Vektoren**. Verweigerungssatz **wörtlich**, damit die **Verweigerungsquote** zählbar ist.
- **Antwort mit Beleg:** Antwort **und** verwendete Chunks zurückgeben (**Traceability/Provenance**).
- **Verweigern an zwei Stellen:** (1) im **Code vor dem LLM**, wenn der **beste Score < Schwelle** (deterministisch);
  (2) im **Prompt** per Verweigerungssatz (LLM entscheidet). **Vage Frage** → **Rückfrage** oder **Query Rewrite**,
  keine Verweigerung.
- **API-Keys:** in `.env`, laden mit `load_dotenv()` + `os.getenv()`, `.env` in `.gitignore`. `None` = nicht gefunden,
  **401** = ungültig.

## 4 · Tokens und Embeddings (W12 Teil 1)

- **Tokenization:** Text in **Tokens** (Wörter/Wortstücke) zerlegen. **Modelle sehen Tokens, nicht Wörter.** Jedes Modell
  hat seinen eigenen **Tokenizer**.
- **WordPiece** (all-MiniLM-L6-v2, englisch): `##` = Fortsetzungsstück. **SentencePiece** (multilingual MiniLM): `▁` =
  Wortanfang. Deutsche Wörter zerfallen beim englischen Modell in viele Stücke → **mehrsprachiges Modell** für deutsche Fragen.
- Warum Tokens für RAG zählen: **Token-Limits**, **Chunk-Grenzen** (Antwort über zwei Chunks), **gleiches Wort ≠ gleiche
  Tokens**.
- **max_seq_length** (256 bzw. 128): Längere Texte werden **abgeschnitten** (**Truncation**, still). **Zeichen ≠ Tokens**
  (englisch ≈ 4 Zeichen pro Token).
- «Chunking decides which evidence can travel together»: **Datum**, ID, Überschrift und Einschränkungen gehören zum Chunk.
- **One-Hot-Encoding:** ein Vektor mit einer 1 pro Wort → verschiedene Wörter immer **unähnlich** (Cosine 0); **keine
  Ähnlichkeit**. Bedeutung kommt aus dem **Kontext** (bank: Geld vs. Fluss).
- Vektoren mit zwei Zwecken: **im LLM** zur **Next-Token-Prediction**, **im Retriever** zum **Vergleichen**.
- Embeddings erfassen **verwandte Bedeutung** (ungefähr, modellspezifisch), garantieren aber **nicht** **Richtigkeit**,
  **exakte Übereinstimmung**, **Schlussfolgern**, **Neutralität**.
- Ähnlichkeitsmasse: **Cosine** (Winkel, grösser = ähnlicher), **Euklid/L2** (Luftlinie), **Manhattan/L1** (Summe je Achse;
  kleiner = ähnlicher). Normiert: Cosine und L2 gleiche Reihenfolge.
- Embedding-Raum: Verwandtes bildet **Cluster, die sich überlappen**; **nahe ≠ relevant**. **UMAP**-Plots verzerren Abstände.

## 5 · RAG verbessern (W12 Teil 2)

- Qualität auf drei Achsen: **Retrieval-Qualität**, **Antwortqualität**, **Grounding**; sie können sich widersprechen
  (mehr Dokumente → besserer **Recall** → mehr Rauschen).
- Vier Stellschrauben: **Query** (was suchen), **Retrieval** (wie suchen), **Ranking** (welchen Treffern trauen),
  **Prompt** (wie nutzen).
- **Vector Store** (Ähnlichkeit, unstrukturiert) vs. **Datenbank** (exakte Übereinstimmung, strukturiert).
- **ANN:** vorab in Clustern/Graphen organisiert → schneller, nicht exakt (*accuracy for speed*).
- Query: **Query Rewrite/Augmentation** (LLM formuliert um oder erzeugt mehrere Fragen), **Query Expansion** (Frage um
  Antwortentwurf/Begriffe ergänzen), **HyDE** (LLM schreibt hypothetische Antwort, **deren** Vektor wird gesucht),
  **Subquestions/Query Planning** (Teilfragen, Teilantworten zusammenführen).
- Retrieval: **Hybrid Search** (Vektor + **Stichwort**, für exakte Namen/Nummern), **Distance Thresholding** (Schwelle aus
  positiven/negativen Beispielfragen), **Metadaten-/Graph-Filter**.
- Ranking: **Cross-Encoder Reranking** (mehr Kandidaten holen, Frage + Chunk **gemeinsam** bewerten, neu sortieren;
  **Bi-Encoder** = Embedding, getrennt, schnell). Holt nichts zurück, was nicht unter den Kandidaten ist.

## 6 · Knowledge Graph (W12)

- **Knoten** (Initiative, Thema, Datum, Chunk) und **Kanten** (`voted_on`, `addresses`, `has_chunk`), aus **Metadaten**
  → **exakt, nachprüfbar**.
- Problem: **Gleiches Thema, verschiedene Daten** (Bundesrat 2013 Ja, 2015 Nein; beide historisch korrekt).
  **Embeddings kennen keine Zeit.**
- **Zuerst Graph-Filter** (welche Dokumente: Thema, Datum), **dann Vektorsuche** (welche Passage).
- `predecessors` = rückwärts (Thema/Datum → Initiative), `successors` = vorwärts (Initiative → Chunks).
- Datum als Text vergleichbar nur im Format **JJJJ-MM-TT**.
- **Vektor-Retrieval** (Formulierungsvarianten, Passagen) · **Graph-Retrieval** (Beziehungen, Daten, **Mehrschritt-Fragen**)
  · **GraphRAG** (kombiniert; *local* = Entitäten, *global* = Zusammenfassungen von Themengruppen; mehr **Betriebsaufwand**).

## 7 · Evaluation (W11/W12)

- **Drei Ebenen:** **Retrieval-Qualität** (gefunden? fehlt etwas?), **Grounding/Support** (stützen die Passagen die
  Aussagen?), **Nützlichkeit** (hilft es? **Fakten von Werten** getrennt?).
- **Precision** = relevante gefundene ÷ **gefundene** (wie **sauber**). **Recall** = relevante gefundene ÷ **alle
  relevanten** (wie **vollständig**). Grösseres k → Recall ↑, Precision meist ↓.
- **hit@k:** Gold-Chunk unter den Top k? **precision@k:** Anteil Treffer aus der erwarteten Initiative (÷ k). W11
  **Hit Rate/Recall@k** = Anteil Fragen mit Gold-Chunk in den Top k (misst nur die Suche).
- **Referenzdatensatz:** Fragen + relevante Passagen + menschliche Urteile. **Generierte Eval-Fragen** (aus je einem
  Chunk, = **Gold-Chunk**): nur ein Gold-Chunk, übernehmen die Wörter (zu leicht), teils unbeantwortbar.
- **Fairer Vergleich:** gleiche Fragen, gleiche Masse, **nur eine Sache ändern**; wenige Fragen → grosse Schwankung.
- **Ähnlichkeitsmatrix** (Fragen × Chunks): **Verwechslungsgefahr** (zwei hohe Werte) und **Lücken** (ganze Zeile tief).
- **Quellenangabe ≠ Beleg:** Ein **Evidence Log** prüft jede Behauptung gegen ihre Passage.
- **Vier Verdicts:** **Supported**, **Contradicted**, **Unsupported** (folgt nicht daraus, z.B. «**jedes** Ehepaar»),
  **Unresolved/unknowable** (Daten fehlen). **Werturteile** sind keine Tatsachen.
- **Decision Model zur Bewertung:** Behauptung + Passage → **SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE** mit
  **confidence**. **Strukturiertes Urteil, keine Wahrheit** → mit **menschlichen Labels** validieren (Übereinstimmung,
  Kreuztabelle); **Konfidenzschwelle** → **Human-in-the-Loop**. `predicate` = Ja/Nein mit `probability`;
  `choice` = eine aus mehreren mit `confidence`/`probabilities`; `refusal` abfangen.
- **End-to-End:** Referenzdatensatz → System mit Konfigurationen laufen lassen und speichern → Precision/Recall + Support
  prüfen → mit Menschen vergleichen, Fehler untersuchen.
- Antwort prüfen (W11): **Belegzitat** wörtlich im Kontext? **Erfundene Zahlen** (Zahlen der Antwort, die nicht im Kontext
  stehen)? **Verweigerungsquote**.

## 8 · Chat und Nachrichten (W12, auch W10)

- **System-Message** = stabile Regeln (Rolle, Grounding, Verweigerung); **User-Message** = Kontext + Frage;
  **Assistant-Message** = frühere Antworten. OpenAI Responses: `instructions=` (Regeln) + `input=`.
- Die API ist **zustandslos (stateless)**: Ein Gespräch entsteht nur, weil der **ganze Verlauf** mitgeschickt wird.
  Folgefrage: **kein neues Retrieval**; jeder Turn kostet mehr **Input-Tokens**; das **Kontextfenster** kann voll werden.
- **DeepInfra** ist **OpenAI-kompatibel** (gleicher Client, andere `base_url`).
- **Lokale Embeddings** (Hugging Face): Daten bleiben lokal, keine Kosten pro Aufruf, aber Rechenleistung/Wartung.
  **Gehostetes LLM**: grosse Modelle ohne Hardware, aber Daten gehen an Dritte, Kosten pro Token, **Anbieterabhängigkeit**.

## Glossar A–Z (ein Satz pro Begriff)

| Begriff | Bedeutung |
|---|---|
| ANN | Approximate Nearest Neighbour: schnelle, nicht exakte Vektorsuche über vorab gruppierte Vektoren. |
| API-only | Modell nur über einen Dienst nutzbar, Gewichte nicht verfügbar. |
| Augmented | Prompt wird mit den abgerufenen Passagen angereichert. |
| autoregressiv | Text entsteht Token für Token, jedes neue Token hängt an den bisherigen. |
| Benchmark | standardisierter Test; sagt wenig über die eigene Aufgabe und Quellen. |
| Bi-Encoder | Embedding-Modell, das Frage und Text getrennt einbettet (schnell). |
| Chunk | Textabschnitt eines Dokuments mit Quelle (Metadaten). |
| chunk_overlap | Überlappung zwischen Chunks (10–20 %), damit kein Satz zerschnitten wird. |
| Closed/Open Book | plain LLM antwortet aus dem Gedächtnis, RAG schlägt nach. |
| Cosine Similarity | Ähnlichkeit als Winkel zwischen zwei Vektoren (−1 bis 1). |
| Cross-Encoder | Modell, das Frage und Text gemeinsam liest und ihre Relevanz bewertet (Reranking). |
| Decision Model | wählt aus festen Antworten und gibt je Antwort eine kalibrierte Wahrscheinlichkeit. |
| Dimension | eine Zahl/Spalte im Embedding-Vektor (z.B. 384, 1536). |
| Distance Thresholding | Mindest-Similarity/Maximaldistanz, unter der nicht geantwortet wird. |
| Embedding | Vektor, der die Bedeutung eines Textes darstellt. |
| Evidence Log | Tabelle, die jede Behauptung gegen ihre Passage prüft. |
| FAISS | Bibliothek/Vektorindex für schnelle Ähnlichkeitssuche. |
| Fine-tuning | Nachtrainieren der Gewichte, um Verhalten/Stil zu formen. |
| Fully Open | Gewichte, Code und Trainingsdaten-Infos offen (z.B. Apertus). |
| Gold-Chunk / Gold Label | der als richtig bekannte Chunk bzw. das richtige Label (Referenz). |
| GraphRAG | Kombination aus Graphstruktur, Texten und Embeddings. |
| Grounding | Antwort an mitgegebene Quellen binden. |
| Guardrails | Schutzregeln, z.B. welche Anfragen beantwortet werden dürfen. |
| Halluzination | plausible, aber erfundene oder unbelegte Angabe. |
| hit@k | Ist der Gold-Chunk unter den Top k? |
| Human-in-the-Loop | unsichere Fälle prüft ein Mensch. |
| Hybrid Search | Kombination aus Vektor- und Stichwortsuche. |
| HyDE | Suche mit dem Vektor einer hypothetischen Antwort. |
| IndexFlatIP | exakter FAISS-Index mit Skalarprodukt (Inner Product). |
| Knowledge Graph | Netz aus Entitäten (Knoten) und Beziehungen (Kanten). |
| Kontextfenster | maximale Anzahl Tokens pro Aufruf (Eingabe + Ausgabe). |
| L2-Normierung | Vektor durch seine Länge teilen → Länge 1, nur Richtung zählt. |
| max_seq_length | Token-Limit eines Embedding-Modells. |
| Metadaten | Zusatzangaben zum Chunk (Quelle, Datum, Thema), für Filter und Zitate. |
| Next-Token-Prediction | Vorhersage des wahrscheinlichsten nächsten Tokens. |
| One-Hot-Encoding | ein Vektor mit einer einzigen 1 pro Wort; kennt keine Ähnlichkeit. |
| Open-Weight | Gewichte herunterladbar, Code/Daten evtl. geschlossen. |
| Precision | relevante gefundene ÷ alle gefundenen. |
| Provenance / Traceability | Herkunft einer Antwort nachweisen bzw. nachprüfen können. |
| Query Expansion | Suchanfrage um Begriffe oder einen Antwortentwurf ergänzen. |
| Query Rewrite | LLM formuliert die Frage als bessere Suchanfrage um. |
| RAG | System, das vor der Generierung Passagen abruft und mitgibt. |
| Recall | relevante gefundene ÷ alle relevanten. |
| Referenzdatensatz | Fragen mit bekannten relevanten Passagen und menschlichen Urteilen. |
| Reranking | Kandidaten mit einem zweiten Modell neu sortieren. |
| Retrieval | passende Chunks zu einer Frage abrufen. |
| Routing | Anfrage der richtigen Stelle/Kategorie zuweisen. |
| SentencePiece / WordPiece | zwei Tokenizer-Verfahren (▁ = Wortanfang / ## = Fortsetzung). |
| Similarity ≠ Relevanz | ähnlich heisst nicht, dass der Text die Frage beantwortet. |
| stiller Fehler | Code läuft ohne Fehlermeldung, Ergebnis ist falsch. |
| Subquestions | komplexe Frage in Teilfragen zerlegen (Query Planning). |
| System-/User-/Assistant-Message | Regeln / Kontext und Frage / frühere Antworten im Chat. |
| Token, Tokenizer | Text-Einheit, die ein Modell verarbeitet / Werkzeug, das Text in Tokens zerlegt. |
| top-k | die k ähnlichsten Treffer. |
| Truncation | Abschneiden von Text über dem Token-Limit. |
| Vektorindex / Vector Store | Speicher für Vektoren mit Ähnlichkeitssuche. |
| Verdicts | Supported, Contradicted, Unsupported, Unknowable. |
| Verweigerungsquote | Anteil Antworten mit dem wörtlichen Verweigerungssatz. |
| zustandslos (stateless) | API merkt sich nichts; Verlauf muss mitgeschickt werden. |

## Prüfungssätze zum Abschreiben

- **LLM vs. RAG:** «Ein LLM generiert Text aus seinen Trainingsgewichten. RAG ist ein System, das vor der Generierung
  relevante Passagen aus externen Quellen abruft und als Kontext mitgibt; das macht Antworten aktueller, ermöglicht interne
  Daten und Quellenangaben, ohne das Modell neu zu trainieren.»
- **Normierung:** «Chunks und Frage werden L2-normiert, damit das Skalarprodukt im IndexFlatIP der Cosine Similarity
  entspricht und nur die Richtung, nicht die Länge der Vektoren zählt.»
- **Similarity ≠ Antwort:** «Eine hohe Similarity heisst, dass Chunk und Frage semantisch ähnlich sind, nicht, dass der
  Chunk die Frage beantwortet.»
- **Grounding:** «Erst mit der Anweisung, nur den Kontext zu verwenden, und einem wörtlich vorgegebenen Verweigerungssatz
  wird aus einer flüssigen Antwort eine überprüfbare.»
- **Token-Limit:** «Längere Chunks als max_seq_length werden ohne Fehlermeldung abgeschnitten; chunk_size zählt Zeichen,
  das Limit Tokens.»
- **Graph:** «Der Knowledge Graph filtert exakt nach Metadaten wie Thema und Datum, die Vektorsuche wählt darin die beste
  Passage; Embeddings kennen keine Zeit.»
- **Precision/Recall:** «Ein grösseres k erhöht den Recall, bringt aber mehr Ablenker in den Prompt und senkt meist die
  Precision.»
- **Decision Model:** «Ein Decision Model liefert ein strukturiertes Urteil mit Wahrscheinlichkeiten, keine Wahrheit; es
  wird mit menschlichen Labels validiert, unsichere Fälle prüft ein Mensch.»
- **Grenze von RAG:** «Grounding macht Antworten nachvollziehbar, nicht wahr; die Qualität der Quellen bleibt eine
  menschliche Aufgabe.»
