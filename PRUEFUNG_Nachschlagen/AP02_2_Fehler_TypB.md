# AP02 – Fehlerkatalog für Typ-B-Aufgaben (Woche 11 + Woche 12)

**AP02 = W11 (Language Models, RAG mit Vektorsuche) + W12 (Tokens, Embeddings, Knowledge Graph, Evaluation).**
Grundlage: die ZHAW-Übungen `LLM-Intro`, `RAG-with-vector`, `RAG-and-embeddings`, `RAG-graphs-and-eval` und die
eigenen Probeprüfungen P1 (Esports) und P3 (Graph & Eval).

**Im gleichen Ordner:** Theorie `AP02_1_Theorie.md` · alle Code-Muster `AP02_3_Code_Sammlung.ipynb` (K01–K41).
Ausführbar ohne Keys: `03_W11_LLM_RAG/W11_Rezepte.ipynb`, `04_W12_RAG_Eval/W12_Rezepte.ipynb`.

> **Suchen:** Ctrl+F mit dem, was du in der **Ausgabe** siehst (z.B. `über 1`, `-1`, `predecessors`, `user`), oder mit
> dem Funktionsnamen aus dem Code (`normalize`, `search`, `argsort`, `format`).

---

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
