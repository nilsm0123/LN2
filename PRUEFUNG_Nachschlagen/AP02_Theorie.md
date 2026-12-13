# AP02 · Theorie und Textfragen (Woche 11 + 12)

**Für Teil A (Konzeptfragen).** Code, Fehlerkatalog und Code-Aufgaben stehen in `AP02_Code.ipynb`.

| Teil | Inhalt |
|---|---|
| **TEIL 1** | Gelöste Konzeptfragen aus den Prüfungen: eigene Probeprüfungen P1 «Esports» und P3 «Graph & Eval» (keine offizielle vorhanden) |
| **TEIL 2** | Theorie mit Musterantworten |
| **TEIL 3** | Textfragen aus den ZHAW-Übungen mit Antworten |

**Suchen:** Ctrl+F, der erste Treffer ist meist der beste. Begriff unbekannt? Ctrl+F «Glossar A–Z» → Begriff → Frage.
**Antworten:** beurteilen → **Fachbegriff** → mit den Zahlen
der Aufgabe begründen. Nie wörtlich übernehmen, sondern an die Aufgabe anpassen.

**Erlaubt:** eigene Unterlagen. **Verboten:** generative KI (auch Copilot).

---
# TEIL 1 · Gelöste Konzeptfragen AP02

---
# Probeprüfung P1 «Esports», Musterlösung

## Hinweise zu den Daten

Dies ist die Aufgabe aus der ZHAW-Übung **«Simple RAG From PDFs»**, aber als Auswertung: Ein
Turniervorbereitungs-Assistent soll Strategiefragen anhand von fünf Teamberichten beantworten
(`03_W11_LLM_RAG/Original_ZHAW/RAG_with_vector/data`). Die Berichte sind echt, alles andere ist simuliert.

**Im Notebook wird kein Modell und keine API aufgerufen.** Chunks, Embeddings, Treffer und Antworten liegen als
Dateien vor.

| Datei | DataFrame | Inhalt |
|---|---|---|
| `chunks.csv` | `df_chunks` | 36 Chunks mit `chunk_id`, `source`, `chunk_index`, `chunk_text`, `n_chars`. Erzeugt mit `RecursiveCharacterTextSplitter`, `chunk_size=800`, `chunk_overlap=150` |
| `queries.csv` | `df_queries` | 9 Fragen mit `typ` (`answerable`, `gap`, `vague`, `out_of_scope`, `rewritten`) und `gold_chunk_id` (der Chunk, in dem die Antwort steht) |
| `embeddings_chunks.csv` | `df_emb_chunks` | je Chunk ein Vektor, 14 Spalten |
| `embeddings_queries.csv` | `df_emb_queries` | je Frage ein Vektor, gleiche Spalten |
| `retrieval.csv` | `df_retrieval` | Top 5 je Frage mit `rank`, `chunk_id`, `source`, `similarity` |
| `answers.csv` | `df_answers` | je Frage zwei Varianten: `A_no_grounding` (Prompt ohne Quellenbindung) und `B_grounded` (mit Quellenbindung und Verweigerungssatz), je mit `answer` und `evidence` |
| `model_comparison.csv` | `df_models` | Frage `Q4` an vier Anbieter, je `no_source` und `with_source`, mit `correct` (0/1) und `seconds` |
| `decisions.csv` | `df_decisions` | Predicate-Prüfungen eines Decision Models auf dem Gold-Chunk von `Q4` |

**Zu den Embeddings:** Echte Embeddings haben 1536 Dimensionen. Hier sind es 14, gebildet aus Stichwortzählungen
(fünf Teamnamen, neun Themen wie `kommunikation`, `struktur`, `recovery`) plus einem kleinen, aus dem Text
abgeleiteten Zufallsanteil. Alle Vektoren haben die Länge 1, und einzelne Werte können negativ sein; die
Cosine-Similarity liegt darum zwischen -1 und 1. Die Rechnung ist dieselbe wie bei echten Embeddings.

**Verweigerungssatz des Systems:** `I don't know based on the provided context.`

### PROBE P1 A1 (4 Punkte)

Auf die Frage `Q6` «How much prize money did Iron Tide win in 2026?» antwortet Variante `A_no_grounding`:

> Iron Tide won about 250'000 US dollars in prize money in 2026.

In keinem der fünf Berichte steht ein Preisgeld. Die Antwort klingt trotzdem präzise und sicher.

a) Erkläre, warum das Modell eine Zahl nennt, statt zu sagen, dass es die Angabe nicht kennt. Nenne zwei Gründe.
(2 Punkte)

b) Nenne zwei Massnahmen, mit denen das System bei dieser Frage richtig reagiert, und sage je, an welcher Stelle sie
greifen. (2 Punkte)

**Musterantwort / Begründung:**

a) Zwei Gründe (zwei genügen): Das Wissen des Modells steckt in den **Gewichten**, nicht in einer Datenbank; die
fiktiven Teams aus den Berichten kamen im Training gar nicht vor, es gibt also nichts Gelerntes dazu. Das Training
belohnt **plausiblen** Text, nicht wahren: «250'000 US dollars» ist für ein Esports-Team eine plausible Grösse.
Dazu kommt, dass Training und Benchmarks Raten stärker belohnen als «Ich weiss es nicht», und dass beim Sampling
auch eine unwahrscheinliche Fortsetzung gewählt werden kann.

b) Zwei Massnahmen (zwei genügen):
- **Im Prompt:** «Use only the context below» plus der wörtlich vorgegebene Verweigerungssatz. Greift bei der
  Erzeugung der Antwort.
- **Im Code vor dem Prompt:** Prüfen, ob die Treffer überhaupt tragen, und sonst gar nicht generieren.
- **Im Code nach der Antwort:** Belegzitat verlangen und mit `in` prüfen, ob es wörtlich im Kontext steht; Zahlen
  der Antwort gegen die Zahlen im Kontext prüfen. Greift als Kontrolle, bevor die Antwort ausgeliefert wird.

### PROBE P1 A2 (4 Punkte)

Für `Q1` «How did Phantom Signal improve after early losses?» liefert die Suche:

| Rang | chunk_id | source | similarity |
|---|---|---|---|
| 1 | `05_midnight_orbit_valorant_c4` | `esports_overview_05_midnight_orbit_valorant.pdf` | 0.4866 |
| 2 | `01_phantom_signal_valorant_c2` | `esports_overview_01_phantom_signal_valorant.pdf` | 0.4807 |

Der Gold-Chunk ist `01_phantom_signal_valorant_c2`, also der Treffer auf Rang 2.

a) Wie kommt es, dass ein Chunk aus dem Bericht eines **anderen Teams** auf Rang 1 landet? Hat die Suche versagt?
(2 Punkte)

b) Nenne zwei Massnahmen, die verhindern, dass daraus eine falsche Antwort wird. (2 Punkte)

**Musterantwort / Begründung:**

a) Ein Embedding stellt **Bedeutung** dar, nicht Identität. Alle fünf Berichte behandeln dieselben Themen
(Kommunikation, Niederlagen, Prozessumbau) in derselben Sprache, darum sind ihre Chunks einander sehr ähnlich. Der
Teamname ist nur ein kleiner Teil des Vektors und kommt in vielen Chunks gar nicht vor. Der Abstand zwischen Rang 1
und Rang 2 beträgt hier nur
0.0059.

Die Suche hat nicht versagt: Der richtige Chunk **ist** unter den Treffern (Rang 2), bei `top_k = 3` also im
Prompt. Sie ordnet nur nach Ähnlichkeit, und das ist nicht dasselbe wie «beantwortet die Frage».

b) Zwei Massnahmen (zwei genügen): die `source` bzw. `chunk_id` je Chunk in den Kontext schreiben und im Prompt
verlangen, die Quelle zur Aussage zu nennen; die Treffer vor dem Prompt nach Dateiname filtern, wenn die Frage ein
Team nennt (Metadatenfilter); `top_k` erhöhen, damit der richtige Chunk sicher dabei ist; ein wörtliches
Belegzitat verlangen und prüfen, aus welchem Chunk es stammt.

### PROBE P1 A3 (4 Punkte)

Ein Kollege schlägt vor: *«Wir verweigern einfach immer dann, wenn die höchste Ähnlichkeit unter einer Schwelle
liegt. Das spart uns den ganzen Prompt-Aufwand.»* In den Daten sieht es so aus:

| Frage | typ | höchste similarity |
|---|---|---|
| `Q1` | answerable | 0.4866 |
| `Q6` | gap (Preisgeld steht nirgends) | 0.7666 |
| `Q7` | vague («Tell me more.») | 0.5598 |
| `Q8` | out_of_scope (WLAN-Router) | 0.4752 |

a) Funktioniert der Vorschlag mit diesen Daten? Begründe mit den Zahlen. (2 Punkte)

b) Was folgt daraus für den Aufbau des Systems? (2 Punkte)

**Musterantwort / Begründung:**

a) Nein. Die Lücken-Frage `Q6` hat mit 0.7666 eine **höhere** Ähnlichkeit als die beantwortbare Frage `Q1`
mit 0.4866. Jede Schwelle, die `Q6` abweist, weist auch `Q1` ab; jede Schwelle, die `Q1` durchlässt, lässt
auch `Q6` durch. Der Grund: `Q6` fragt nach einem Team, über das es Berichte gibt («Iron Tide»), nur steht die
**gesuchte Angabe** nicht darin. Die Ähnlichkeit misst das Thema, nicht das Vorhandensein der Antwort.

b) Die Verweigerung muss im **Prompt** stehen (nur den Kontext verwenden, sonst wörtlich der vorgegebene Satz) und
nach der Antwort **geprüft** werden (Belegzitat mit `in` prüfen, Zahlen der Antwort gegen den Kontext prüfen). Eine
Schwelle ist höchstens eine zusätzliche Absicherung für offensichtlich themenfremde Fragen wie `Q8`
(0.4752); sie ersetzt das Grounding nicht und muss an eigenen Fragen bestimmt werden.

---
# Probeprüfung P3 «Graph & Eval», Musterlösung

## Hinweise zu den Daten

Ein Abstimmungsassistent beantwortet Fragen zu zehn Volksinitiativen aus den offiziellen Abstimmungsbüchlein
2016, 2024 und 2026 (ZHAW-Übung **«Knowledge Graph and Evaluation»**). Texte und Metadaten sind echt, alles andere
ist simuliert. **Im Notebook wird kein Modell und keine API aufgerufen.**

| Datei | Variable | Inhalt |
|---|---|---|
| `initiatives.json` | `initiatives` | zehn Initiativen mit `id`, `title`, `date` (`JJJJ-MM-TT`), `topics`, `booklet`, `pages` |
| `chunks.csv` | `df_chunks`, `chunks` | 210 Chunks (`chunk_size=1000`, `chunk_overlap=150`), ID `Initiative-pSeite-Nummer` |
| `embeddings_chunks.csv` | `chunk_vectors` | je Chunk ein **normierter** Vektor (18 simulierte Dimensionen statt 3072) |
| `queries.csv` | `df_queries` | Fragen mit `typ` (`eval`, `graph`, `negativ`), `rewrite`, `gold_chunk_id`, `initiative` |
| `tokens.csv` | `df_tokens` | drei Texte, tokenisiert nach dem Muster zweier Tokenizer |
| `ab_decisions.csv` | `df_decisions` | geprüfte Antworten mit `human_label` und Urteil des Decision Models |

Vorgegeben im Setup: `embed_question(text)`, `vector_search(question, allowed_chunk_ids=None, k=5)`,
`show_hits(hits)`, der fertige `graph` (Kanten zeigen **von der Initiative weg**: `voted_on` → Datum,
`addresses` → Thema, `has_chunk` → Chunk) und `client`, eine Attrappe mit der Schnittstelle von
`client.chat.completions.create(model=..., messages=..., max_tokens=...)`.

Die Eval-Fragen (`typ == "eval"`) wurden aus **je einem Chunk** erzeugt; dieser ist der erwartete Treffer
(`gold_chunk_id`).

### PROBE P3 A1 (4 Punkte)

Das Team will die Chunks mit einem Hugging-Face-Modell lokal einbetten. Zur Wahl stehen
`all-MiniLM-L6-v2` (englisch, `max_seq_length` 256) und `paraphrase-multilingual-MiniLM-L12-v2` (mehrsprachig,
`max_seq_length` 128). So zerlegen die Tokenizer drei Begriffe:

| Text | all-MiniLM-L6-v2 | paraphrase-multilingual-MiniLM-L12-v2 |
|---|---|---|
| Prämienverbilligung | `[CLS] pr ##am ##ien ##ver ##bill ##ig ##ung [SEP]` | `<s> ▁Prämien verbilligung </s>` |
| Krankenkassenprämien | `[CLS] krank ##en ##kas ##sen ##pr ##am ##ien [SEP]` | `<s> ▁Kranken kassen prämien </s>` |
| health insurance premiums | `[CLS] health insurance premiums [SEP]` | `<s> ▁health ▁insurance ▁premium s </s>` |

Die Chunks sind bis 1000 Zeichen lang; mit dem mehrsprachigen Tokenizer haben sie geschätzt im Median
**216 Tokens**, und **75 %** liegen über 128.

a) Welches Modell empfiehlst du für diese Daten? Begründe mit der Tokenizer-Ausgabe. (2 Punkte)

b) Welches Problem entsteht mit der gewählten Chunk-Grösse, und was schlägst du vor? (2 Punkte)

**Musterantwort / Begründung:**

a) Das **mehrsprachige** Modell. Die Büchlein und Fragen sind deutsch. Der englische **WordPiece**-Tokenizer zerlegt
deutsche Wörter in viele bedeutungsarme **Wortstücke** (`##`), z.B. «Prämienverbilligung» in 7 Stücke; der
**SentencePiece**-Tokenizer des mehrsprachigen Modells hält die Wortbestandteile («Prämien», «verbilligung»)
zusammen. Zerstückelte Wörter verlieren Bedeutung und verschlechtern das Retrieval.

b) Fast alle Chunks überschreiten das **Token-Limit** (`max_seq_length` 128). Was darüber liegt, wird beim Einbetten
**ohne Fehlermeldung abgeschnitten** (*truncation*) und ist nicht mehr auffindbar (**stiller Fehler**). Vorschlag:
`chunk_size` verkleinern (bei ca. 4–5 Zeichen pro Token etwa 400–500 Zeichen, Overlap 10–20 %) und die Tokens pro
Chunk mit dem Tokenizer prüfen; oder ein Modell mit grösserem Limit wählen.

### PROBE P3 A2 (4 Punkte)

Die Eval-Frage `P6` wurde aus dem Chunk `C2026-p9-0` (Ehepaarbesteuerung 2026) erzeugt. Sie lautet:

> Warum empfehlen Bundesrat und Parlament ein Nein?

Die Vektorsuche liefert:

| Rang | chunk_id | Initiative | score |
|---|---|---|---|
| 1 | `F2026-p33-0` | F2026 | 0.774 |
| 2 | `R2024-p29-1` | R2024 | 0.714 |
| 3 | `C2026-p9-1` | C2026 | 0.671 |
| 4 | `R2024-p7-1` | R2024 | 0.638 |
| 5 | `U2024-p39-0` | U2024 | 0.636 |

a) Warum findet die Suche den Gold-Chunk nicht? Liegt der Fehler bei der Suche? (2 Punkte)

b) Nenne zwei Massnahmen aus Woche 12, die hier helfen, und sage je, an welcher Stelle der Pipeline sie greifen.
(2 Punkte)

**Musterantwort / Begründung:**

a) Die Frage nennt **keine Initiative**; «Bundesrat und Parlament empfehlen ein Nein» steht in fast jedem Büchlein.
Die Suche findet darum Chunks, die **ähnlich** formuliert sind (Empfehlungen anderer Initiativen), aber nicht
**relevant** (*similarity is not relevance*). Die Suche arbeitet korrekt; das Problem ist die **generierte
Eval-Frage** (ohne den Text nicht beantwortbar). Daran zeigen sich zwei Grenzen generierter Fragen: Sie können zu
allgemein sein, und es zählt nur **ein** Gold-Chunk; auf Rang 3 steht mit `C2026-p9-1` sogar die Fortsetzung
derselben Seite, die als Fehltreffer gilt.

b) Zwei genügen:
- **Query Rewrite** (Query): Ein LLM ergänzt Titel/Thema und Jahr der Initiative.
- **Graph- bzw. Metadatenfilter** (Retrieval): Thema `steuern` und Datum 2026 auswählen, dann nur darin suchen.
- **Rückfrage** an die Nutzerin («Welche Initiative meinen Sie?»), bzw. bessere Fragen beim Erzeugen verlangen
  (Prompt: «Nenne die Initiative»).
- **Reranking** (Ranking) hilft nur, wenn der Gold-Chunk unter den Kandidaten ist; hier nicht die erste Wahl.

### PROBE P3 A3 (4 Punkte)

Für eine Frage sind **6** relevante Passagen bekannt. Zwei Konfigurationen werden verglichen:

| Konfiguration | zurückgegeben | davon relevant |
|---|---:|---:|
| A: top-4 | 4 | 3 |
| B: top-10 | 10 | 5 |

a) Berechne Precision und Recall für A und B. Welche Konfiguration gibst du dem LLM, und warum? (2 Punkte)

b) Die Antwort des Systems enthält zwei Behauptungen. Ordne je ein Verdict zu (Supported, Contradicted, Unsupported,
Unresolved/unknowable) und begründe kurz. (2 Punkte)

1. «Mit der 13. AHV-Rente sind alle Pensionierten finanziell abgesichert.» – zitierte Passage `A2024-p9-0` nennt
   minimale und maximale AHV-Rente und Ergänzungsleistungen.
2. «Meine Grossmutter bekommt mit der 13. Rente genau 204 Franken mehr pro Monat.» – keine Passage.

**Musterantwort / Begründung:**

a) A: Precision = 3/4 = **0.75**, Recall = 3/6 = **0.50**. B: Precision = 5/10 = **0.50**, Recall = 5/6 ≈ **0.83**.
Ein grösseres k findet mehr Belege (**Recall** steigt), bringt aber mehr Ablenker in den Prompt (**Precision**
sinkt; *more documents → better recall → more noise → worse answer*). Für einen Prompt mit begrenztem Kontext eher
A (sauberer), wenn die Frage mit wenigen Belegen beantwortbar ist; B, wenn vollständige Belege wichtig sind,
idealerweise mit **Reranking**, damit die besten zuerst kommen. Punkte für eine begründete Abwägung.

b) 1. **Unsupported**: Die Passage nennt Rentenbeträge, sagt aber nicht, dass die 13. Rente **alle** absichert. 2.
**Unresolved / unknowable**: Dafür fehlen persönliche Daten (Rente der Grossmutter); nicht aus den Quellen
beurteilbar.

---
# TEIL 2 · Theorie AP02

# AP02 – Theorie mit Fachbegriffen und wahrscheinlichen Prüfungsfragen (Woche 11 + Woche 12)

**AP02 = W11 (Language Models, RAG mit Vektorsuche) + W12 (Tokens, Embeddings, Knowledge Graph, Evaluation).**
Keine offizielle Probeprüfung; die Fragen orientieren sich an den Aufgaben (TODOs) der vier ZHAW-Übungen.

**Siehe auch:** Fehlerkatalog `AP02_Code.ipynb` (Fehlerkatalog) · Code lauffähig
`AP02_Code.ipynb` (W01–W17, V01–V25) · Original-Code mit API `AP02_Code.ipynb` (K01–K41).

**Inhalt:** Antwortmuster · 1 LLMs · 2 RAG-Grundlagen · 3 Pipeline technisch · 4 Tokens/Embeddings · 5 RAG verbessern ·
6 Knowledge Graph · 7 Evaluation · 8 Chat · Glossar A–Z · Prüfungssätze · **P · Wahrscheinliche Prüfungsfragen (P1–P22)**

---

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
  **Entailment** (stützt der Text die Aussage?). Dazu **schnell** (kein Token-für-Token) und **Zero-Shot**: neue Labels
  ohne Nachtraining.
- **Prompt Engineering** ist zurzeit der bequemste Weg, ein LLM zu nutzen: viele Aufgaben ohne Training, **Grounding**
  durch mitgegebene Quellen (`<source>…</source>`), auch per **API** im Code. Bausteine wie bei W10: Rolle, Aufgabe,
  Grenzen («nur aus der Quelle», «keine Empfehlung», max. 3 Sätze), Quelle in Delimitern.
- **Benchmarks / Leaderboards** (z.B. Artificial Analysis, LMArena/Chatbot Arena, Coding-Ranglisten) sagen nicht, ob ein
  Modell **unsere** Quellen kennt oder Unwissen zugibt → ein hoher Rang heisst nicht die beste Antwort für **unsere**
  Frage; an der eigenen Aufgabe testen.
- Offenheit: **API-only** (nur Zugriff, Anbieter kontrolliert Versionen) · **Open-Weight** (Gewichte herunterladbar,
  Trainingsdaten/Code evtl. geschlossen, **Lizenz** gilt) · **Fully Open** (Gewichte + Code + Trainingsdaten-Infos,
  z.B. **Apertus**). **Zugangsweg und Offenheit** sind zwei Dimensionen. **Offen ≠ unabhängig** (Hardware, Rechenleistung,
  Finanzierung bleiben nötig; Apertus wurde auf dem Supercomputer Alps mit **NVIDIA**-Hardware trainiert). Offenheit
  **verringert Lock-in**, beseitigt aber nicht jede Abhängigkeit.
- **Wer bestimmt die Werte eines Modells?** Die **Apertus-Charta** legt sie offen: **Belege vor Eloquenz** (Fakten von
  Meinungen trennen, Quellen, Daten, Unsicherheit nennen), **respektvoller Dissens** (nicht vorschnell Partei ergreifen),
  **demokratische Deliberation** (Debatte unterstützen, nicht ersetzen), **menschliche Selbstbestimmung** (der Mensch behält
  die Kontrolle). Eine öffentliche Charta macht Wertentscheide **überprüfbar, nicht automatisch erfüllt**.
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
  (Stil, Format), ist teuer und löst Aktualität und private Daten **nicht**; feinjustierte Modelle können zudem **private
  Trainingsdaten preisgeben**.
- **Nutzen von RAG:** aktuellere Antworten, freigegebene und interne Quellen, weniger Wartung als häufiges Fine-tuning,
  Quellenangaben, **weniger** Halluzinationen, **wenn** Retrieval und Grounding funktionieren. (Lewis et al., 2020, Facebook AI.)
- **Suche für Menschen ≠ Retrieval für Generierung:** Der Mensch sortiert selbst aus; bei RAG landet **jeder** Treffer
  im Prompt.
- Drei Fragen pro Anfrage: welche **Quelle**, welcher **Chunk**, **wie viel** Evidenz (top-k)?
- **Offline:** einlesen, **Chunking**, **einbetten und indexieren**, Updates und **Zugriffsrechte**. **Online:** Frage
  interpretieren, **abrufen**, **Grounding-Prompt**, **generieren**, **Belege** liefern, **verweigern** bei dünner Evidenz.
- Fünf Schritte: **Chunking → Embedding/Index → Retrieval → Grounding-Prompt → Antwort mit Quellen**.
- Werkzeuge in drei Gruppen: **Orchestrierungs-Frameworks** (LangChain, LlamaIndex, Pydantic AI, Haystack),
  **Retrieval-Infrastruktur / Vektordatenbanken** (FAISS, Chroma, Weaviate), **Modell-/API-Anbieter** (Google, Anthropic,
  OpenAI, offene Modelle über Hugging Face). Sie ändern sich schnell, Frameworks verstecken **Defaults**;
  **Design-Entscheide** zählen mehr: Quellenqualität,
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

- **Semantik:** Wörter ≠ Bedeutung. Dasselbe Wort hat je nach **Kontext** verschiedene Bedeutungen («Time flies like an
  arrow; fruit flies like a banana», «bank»), und verschiedene Wörter können dasselbe meinen («Heiratsstrafe» vs.
  «ungleiche Besteuerung von Ehepaaren»). Darum scheitert **Stichwortsuche**, und man braucht eine **numerische
  Darstellung der Bedeutung** (Embeddings).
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
- **Cosine von Hand (Folie):** `cos = (a·b) / (|a| · |b|)`. Frage [50, 10], Antwort [48, 12]: (2400 + 120) / (50.99 × 49.48)
  ≈ **0.999**; falsche Antwort [12, 48]: (600 + 480) / (50.99 × 49.48) ≈ **0.43** → die erste ist ähnlicher.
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
  relevanten** (wie **vollständig**). Grösseres k → Recall steigt oder bleibt, Precision sinkt oft, aber nicht immer.
  **Folienbeispiel (5 relevante):** Top-3 mit 2 Treffern: P = 2/3 ≈ 67 %, R = 2/5 = 40 %. Top-6 mit 4 Treffern:
  P = 4/6 ≈ **67 %** (gleich!), R = 4/5 = **80 %**, dafür mehr Ablenker im Prompt.
- **hit@k:** Gold-Chunk unter den Top k? **precision@k:** Anteil Treffer aus der erwarteten Initiative (÷ k). W11
  **Hit Rate/Recall@k** = Anteil Fragen mit Gold-Chunk in den Top k (misst nur die Suche).
- **Referenzdatensatz:** Fragen + relevante Passagen + menschliche Urteile. **Generierte Eval-Fragen** (aus je einem
  Chunk, = **Gold-Chunk**): nur ein Gold-Chunk, übernehmen die Wörter (zu leicht), teils unbeantwortbar.
- **Fairer Vergleich:** gleiche Fragen, gleiche Masse, **nur eine Sache ändern**; wenige Fragen → grosse Schwankung.
- **Ähnlichkeitsmatrix** (Fragen × Chunks): **Verwechslungsgefahr** (zwei hohe Werte) und **Lücken** (ganze Zeile tief).
- **Vier getrennte Prüfungen:** Quelle **existiert** im Korpus → Passage wurde **abgerufen** → Antwort **verweist** darauf →
  Passage **stützt** die Behauptung. Keine Stufe beweist die nächste.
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
| Benchmark / Leaderboard | standardisierter Test bzw. Rangliste (z.B. LMArena); sagt wenig über die eigene Aufgabe und Quellen. |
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
| Orchestrierungs-Framework | Bibliothek für RAG-/Agenten-Abläufe (LangChain, LlamaIndex, Haystack); versteckt oft Defaults. |
| One-Hot-Encoding | ein Vektor mit einer einzigen 1 pro Wort; kennt keine Ähnlichkeit. |
| Open-Weight | Gewichte herunterladbar, Code/Daten evtl. geschlossen. |
| Precision | relevante gefundene ÷ alle gefundenen. |
| Prompt Engineering | Aufgabe, Kontext und Grenzen so formulieren, dass das LLM das Gewünschte liefert; ohne Training. |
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
| Semantik | Bedeutung von Wörtern/Sätzen; hängt vom Kontext ab, nicht vom Wortlaut. |
| Similarity ≠ Relevanz | ähnlich heisst nicht, dass der Text die Frage beantwortet. |
| stiller Fehler | Code läuft ohne Fehlermeldung, Ergebnis ist falsch. |
| Subquestions | komplexe Frage in Teilfragen zerlegen (Query Planning). |
| System-/User-/Assistant-Message | Regeln / Kontext und Frage / frühere Antworten im Chat. |
| Token, Tokenizer | Text-Einheit, die ein Modell verarbeitet / Werkzeug, das Text in Tokens zerlegt. |
| top-k | die k ähnlichsten Treffer. |
| Truncation | Abschneiden von Text über dem Token-Limit. |
| Vektorindex / Vector Store | Speicher für Vektoren mit Ähnlichkeitssuche (FAISS, Chroma, Weaviate); sucht nach Ähnlichkeit statt exakter Übereinstimmung wie eine klassische Datenbank. |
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

---

# P · Wahrscheinliche Prüfungsfragen AP02 (mit Musterantworten)

Bewusst **HR-Szenarien** (Personalreglement der Comet AG), nicht die Daten der Probeprüfungen.

**P1. Die HR-Leitung fragt: «Warum nicht einfach ChatGPT nach unseren Ferienregeln fragen?»**
Das LLM kennt das **interne Reglement nicht** (**Wissensgrenze**: Wissen nur aus den **Gewichten**, **Training Cutoff**,
keine internen Daten) und erfindet plausibel klingende Zahlen (**Halluzination**). **RAG** holt die passenden Stellen
aus dem Reglement (**Retrieval**) und lässt das Modell **nur auf dieser Grundlage** antworten (**Grounding**), mit
**Quellen**.

**P2. Nennen Sie die Schritte einer RAG-Pipeline.**
**Indexieren (einmal):** Dokumente laden → **Chunking** (mit Overlap) → **Embeddings** → **L2-normieren** → in den
**Vektorindex (FAISS)**, Quellen (Datei, Seite) pro Chunk speichern. **Pro Frage:** Frage einbetten und normieren →
**Top-k** ähnlichste Chunks → evtl. **Schwelle** → **Prompt** mit Kontext + Grounding-Satz → LLM → **Antwort mit Quellen**.

**P3. Warum werden Embeddings L2-normiert, wenn man `IndexFlatIP` verwendet?**
`IndexFlatIP` rechnet das **Skalarprodukt**. Nach **L2-Normierung** (Länge 1) ist das Skalarprodukt gleich der
**Cosine Similarity** (Werte −1 bis 1). Ohne Normierung bevorzugen **lange Vektoren** die Rangfolge, Werte können **über
1** liegen – ein **stiller Fehler**.

**P4. Wozu dient der Overlap beim Chunking, und was passiert bei zu grossen Chunks?**
**Overlap**: Ein Satz an der Grenze geht nicht verloren (steht in beiden Chunks). **Zu grosse Chunks**: über dem
**max_seq_length** des Embedding-Modells wird **abgeschnitten (Truncation)** – der Rest fliesst nicht ins Embedding ein
(still); zudem verwässert viel Text das Embedding. **Zu kleine**: Kontext fehlt.

**P5. Die Pipeline beantwortet «Wie hoch ist der Bonus des CEO?», obwohl das nirgends steht. Was fehlt, wo setzt man an?**
**Verweigerung** fehlt. Zwei Stellen: (1) im **Code** eine **Schwelle** für die Similarity (unter z.B. 0.5 → gar nicht
erst das LLM fragen), (2) im **Prompt** ein **Grounding-Satz** mit wörtlichem Verweigerungssatz («Wenn die Antwort nicht
im Kontext steht, antworte: …»). Ohne beides **halluziniert** das Modell.

**P6. Was ist ein Embedding, und was misst die Cosine Similarity?**
Ein **Vektor fester Länge** (z.B. 384 Zahlen), der die **Bedeutung** eines Textes darstellt; ähnliche Bedeutung → nahe
Vektoren. **Cosine Similarity** = Winkel zwischen zwei Vektoren: 1 = gleiche Richtung, 0 = unabhängig.
*Beispiel:* «Ferienanspruch» und «Urlaubstage» liegen nahe, obwohl kein Wort gleich ist (**semantische Suche**).

**P7. Was ist ein Token, und warum zerlegt ein Tokenizer «Weiterbildungsvereinbarung»?**
Kleinste Einheit, die das Modell verarbeitet. Das **Vokabular ist fest**; seltene, lange Wörter werden in **Wortteile**
zerlegt (**WordPiece** `##`, **SentencePiece** `▁`). Folge: mehr Tokens → **Kosten**, **Kontextfenster**,
**max_seq_length**.

**P8. Warum ist die Antwort des LLM ohne Quellenangabe für HR problematisch?**
Sie ist **nicht nachprüfbar**: Man kann nicht kontrollieren, ob sie **belegt** ist (**Grounding**) oder halluziniert.
Mit Quelle (Dokument, Seite, Chunk-ID) kann eine Person nachlesen – **Nachvollziehbarkeit** und **Vertrauen**.

**P9. Unterschied Vektorsuche und Knowledge Graph? Wann braucht man den Graphen?**
**Vektorsuche** findet **ähnlich formulierte** Textstellen. Ein **Knowledge Graph** speichert **Entitäten und
Beziehungen** (Knoten, Kanten) – z.B. *Mitarbeiter → arbeitet_in → Abteilung*, *Regel → gültig_ab → Datum*. Nötig bei
Fragen über **Beziehungen, Filter oder mehrere Schritte** («Welche Regeln galten 2025 für die Abteilung X?»), die
Ähnlichkeit allein nicht löst. Kombination: Graph **filtert Kandidaten**, Vektorsuche **rankt**.

**P10. `G.successors(...)` statt `G.predecessors(...)` – was passiert?**
Die **Richtung der Kanten** wird falsch gelesen: Man erhält die Nachfolger statt der Knoten, die **auf** das Ziel zeigen →
**leere Kandidatenliste** oder falsche Chunks, **ohne Fehlermeldung** (still).

**P11. Datum als «31.03.2025» statt «2025-03-31» gespeichert. Warum ein Problem beim Filter?**
Strings werden **Zeichen für Zeichen** verglichen; nur **JJJJ-MM-TT** sortiert chronologisch richtig. «31.03.2025» >
«01.12.2025» als Text → **falscher Zeitfilter** (still).

**P12. hit@k, precision@k und recall@k erklären. Beispiel: k = 5, ein relevanter Chunk auf Rang 3.**
**hit@k**: Ist **mindestens ein** relevanter Chunk unter den Top-k? → **1**. **precision@k**: Anteil relevanter Chunks
**unter den k** → 1/5 = **0.2**. **recall@k**: Anteil **aller relevanten**, die gefunden wurden → 1/1 = **1.0**. Precision
teilt durch **k**, Recall durch die **Anzahl relevanter**.

**P13. hit@5 ist 0.95, die Antworten sind trotzdem oft falsch. Wie kann das sein?**
**Retrieval und Generation getrennt bewerten**: Guter **Retrieval** heisst nicht, dass das Modell den Kontext richtig
nutzt (Halluzination, falsches Zitat, Verweigerung trotz Beleg). Zusätzlich die **Antwortqualität** messen (Urteil pro
Antwort, z.B. **supported / partially / not supported / refused**). Oder hit wurde falsch gemessen (Initiative statt
Chunk → zu optimistisch).

**P14. Was ist ein Evidence Log und wozu dient er?**
Eine **Tabelle mit einer Zeile pro Behauptung**: Behauptung, **Passagen-ID**, **Urteil** (supported, not supported, Werturteil),
**Einschränkung** (z.B. «Stand 17.11.2015»). Eine Quellenangabe nennt nur eine Quelle; der Evidence Log prüft, ob sie die
Behauptung wirklich **stützt**.

**P15. Das Decision Model antwortet «supported» mit Wahrscheinlichkeit 0.52. Wie gehen Sie vor?**
Das **Decision Model** wählt aus festen Optionen und liefert **Wahrscheinlichkeiten**. 0.52 ist **unsicher** → **Schwelle**
setzen (z.B. erst ab 0.8 automatisch akzeptieren), darunter **Prüfung durch eine Person**. Zu tiefe Schwelle →
**False Positives** (falsch «supported»).

**P16. Warum muss die eigene Antwort als `assistant` im Verlauf stehen?**
Die API ist **zustandslos**: Der ganze **Verlauf** wird jedes Mal mitgeschickt. Rollen: **system** (Regeln), **user**
(Fragen), **assistant** (eigene Antworten). Steht die Antwort als `user` da, glaubt das Modell, der Benutzer habe das
gesagt → Folgefragen werden falsch verstanden.

**P17. Was ist Query Rewriting, was HyDE?**
**Query Rewriting**: Die Frage wird vor der Suche umformuliert (z.B. Folgefrage «und für Teilzeit?» zu einer
vollständigen Frage). **HyDE** (Hypothetical Document Embeddings): Das LLM schreibt eine **hypothetische Antwort**, deren
**Embedding** zur Suche dient, weil sie ähnlicher wie die Dokumente klingt als die kurze Frage.

**P18. Was bringen Hybrid Search und Reranking?**
**Hybrid Search** kombiniert **Stichwortsuche** (BM25, exakte Begriffe wie «Art. 12», Personalnummern) mit
**Vektorsuche** (Bedeutung). **Reranking**: Ein genaueres Modell (**Cross-Encoder**) ordnet die Top-k **neu**; langsamer,
darum nur auf wenigen Kandidaten.

**P19. `IndexFlatIP` vs. ANN-Index?**
**Flat** = **exakte Suche**: vergleicht mit **allen** Vektoren – genau, aber langsam bei Millionen Chunks. **ANN**
(Approximate Nearest Neighbour, z.B. HNSW, IVF) sucht **näherungsweise** – viel schneller, kann aber Treffer verpassen.
Für ein Reglement mit einigen hundert Chunks reicht Flat.

**P20. FAISS gibt den Index `-1` zurück. Bedeutung?**
Es gibt **weniger Vektoren als k** (`k > ntotal`): FAISS füllt mit **-1** auf. In Python zeigt `chunks[-1]` auf den
**letzten Chunk** → derselbe Chunk erscheint mehrfach (still). Abfangen: `if i == -1: continue`.

**P21. Warum Gold-Fragen mit bekannter Antwort, bevor das System produktiv geht?**
Ohne **Referenz** (Gold-Frage + relevanter Chunk + erwartete Antwort) lässt sich nicht messen, ob Änderungen (Chunk-Grösse,
k, Prompt) die Pipeline **verbessern**. Gold-Set wie ein **Test Set**: nicht zum Tunen von Beispielen im Prompt
verwenden (**Data Leakage**).

**P22. Fully Open (Apertus) vs. API-Modell für Personalfragen?**
**Fully Open**: Gewichte, Code, Infos zu Trainingsdaten offen; lokal betreibbar → **Daten bleiben im Haus** (DSG),
**Nachvollziehbarkeit**. **API-Modell**: meist stärker und bequemer, aber Daten gehen an den Anbieter, Versionen
wechseln. **Offen ≠ unabhängig** (Hardware, Betrieb). Entscheid an der **eigenen Aufgabe** testen.

---
# TEIL 3 · Textfragen aus den ZHAW-Übungen

---
# ZHAW · llm_intro

## Pause and compare

Write a short note in each column. Mention differences between English and German
where you notice them.

| Provider | Without text | With text | Missing information |
| --- | --- | --- | --- |
| Google Gemini | | | |
| OpenAI | | | |
| DeepInfra | | | |
| Anthropic | | | |

Discuss these questions:

- What changed when you supplied the text?
- Did changing the language change any facts?
- Did the models admit when information was missing?
- Which answers would you check before sharing them with someone else?

---
# ZHAW · ml2_exercise2

## Final reflection

Answer briefly, using at most eight lines in total.

1. What worked best in your pipeline?
2. What was the biggest failure mode?
3. Which design choice mattered most?
4. What is one limitation when using incomplete or biased reports?

**Musterantwort (Schlussreflexion).**

1. **Was hat am besten funktioniert?** Die Kombination aus Chunks von rund 800 Zeichen und
   einem Grounding-Prompt mit vorgegebenem Verweigerungssatz. Bei klar formulierten Fragen
   zu einem genannten Team waren die abgerufenen Passagen passend und die Antworten durch
   den Text gedeckt.
2. **Der grösste Fehlerfall:** Treffer aus dem falschen Bericht. Weil die Suche nach
   Bedeutung geht, liefert sie bei «communication protocols» auch Passagen des Teams mit
   demselben Thema. Ein hoher Ähnlichkeitswert bedeutet nicht, dass die Passage die Frage
   beantwortet.
3. **Die wichtigste Entscheidung:** das Grounding, also die Anweisung, nur den Kontext zu
   verwenden, und der wörtliche Verweigerungssatz. Erst damit wird aus einer flüssigen
   Antwort eine überprüfbare. Gleich dahinter die Chunk-Grösse, weil sie bestimmt, ob eine
   gefundene Passage genug Zusammenhang enthält.
4. **Grenze bei lückenhaften oder einseitigen Berichten:** RAG antwortet aus den
   bereitgestellten Quellen. Fehlt ein Thema, kann die Antwort nur verweigern; sind die
   Berichte einseitig geschrieben, gibt das System diese Einseitigkeit flüssig und mit
   Quellenangabe wieder und wirkt dadurch belegt. Grounding macht Antworten
   nachvollziehbar, nicht wahr: Die Qualität der Quellen bleibt eine inhaltliche Frage, die
   nur Menschen beurteilen können.

---
# ZHAW · RAG-and-embeddings

**Observations (TODO 4):** For each probe, is the top chunk actually relevant? Compare the similarity scores of relevant and irrelevant results. Does a lower score reliably mean "not relevant"?

**Musterbeobachtung** (die Zahlen hängen vom Lauf ab, das Muster ist typisch):

- `direct` liefert den richtigen Bericht mit der **höchsten** Similarity.
- `paraphrase` und `german` finden oft den richtigen Bericht, aber mit tieferen Werten; das
  englische Modell scheitert bei `german` deutlich häufiger.
- `out_of_scope` liefert **trotzdem drei Treffer**, meist aus dem Bericht des genannten
  Teams, weil der Teamname ähnlich macht. Die Similarity ist nicht immer tiefer als bei
  einer echten, aber umschriebenen Frage.

**Folgerung:** Eine tiefere Similarity heisst **nicht zuverlässig** «nicht relevant».
Ähnlich ist nicht dasselbe wie relevant (**Similarity is not relevance**). Eine feste
Schwelle muss an Beispielfragen bestimmt werden (*Distance Thresholding*, W12 Teil 2), und
die Antwort braucht trotzdem den Grounding-Prompt mit Verweigerungssatz.

**Interpretation (TODO 5, 2 sentences):** What does the plot show for the failed probe, and what does it not show?

**Musterinterpretation:** Bei der gescheiterten Probe landet die Frage (rotes X) mitten in
den Chunks des genannten Teams, weil Teamname und Esports-Vokabular den Vektor dorthin
ziehen; die grün markierten Treffer sind nahe, beantworten die Frage aber nicht. Der Plot
zeigt **nicht**, ob ein Chunk die Antwort enthält, und die Abstände in 2D sind verzerrt:
UMAP drückt 384 Dimensionen auf 2, nahe im Bild ist nicht dasselbe wie relevant.

## Final Reflection (max 8 lines)

1. What did the tokenizer comparison show, and how could it affect retrieval?
2. Which probe retrieved chunks that were similar but not relevant? How did you notice?
3. Why must the chunks be saved together with the FAISS index?
4. The embeddings ran locally, the LLM is hosted by DeepInfra. Name one advantage and one risk of each choice.

**Musterreflexion**

1. **Tokenizer:** Die Modelle sehen Tokens, nicht Wörter. Das englische Modell zerlegt
   deutsche Wörter in viele `##`-Stücke, das mehrsprachige hält sie eher ganz; schlecht
   zerlegte Wörter verlieren Bedeutung, deutsche Fragen werden schlechter gefunden. Dazu
   kommt das Token-Limit: Längere Chunks werden abgeschnitten.
2. **Ähnlich, aber nicht relevant:** typisch die `out_of_scope`-Probe: Treffer aus dem
   Bericht des genannten Teams mit ordentlicher Similarity, aber ohne Preisgeld. Bemerkt
   durch **Lesen der Treffertexte**, nicht durch die Zahl.
3. **Speichern:** FAISS speichert nur Vektoren und gibt nur **Positionen** zurück. Ohne die
   gespeicherten `chunk_records` in **derselben Reihenfolge** lässt sich ein Treffer nicht
   mehr seinem Text und seiner Quelle zuordnen. Kontrolle: `ntotal == len(chunk_records)`.
4. **Lokal vs. gehostet:** Lokale Embeddings: + Daten verlassen den Rechner nicht, keine
   Kosten pro Aufruf; − Rechenleistung, Download, Wartung. Gehostetes LLM (DeepInfra):
   + grosses Modell ohne eigene Hardware; − Daten gehen an einen Dritten (Datenschutz),
   Kosten pro Token, Abhängigkeit vom Anbieter (Verfügbarkeit, Modellversion).

---
# ZHAW · RAG-graphs-and-eval

**Your observation (TODO 1):** What changed in the hits when the graph selected the chunks? Does the answer from the plain search mix up 2016 and 2026?

**Musterbeobachtung.** Mit dem Graphen stammen alle Treffer aus den gewünschten
Initiativen: bei 1a nur Gesundheit, bei 1b nur `H2016`. Ohne Graph mischt die Antwort die
Jahre: Sie zitiert womöglich Aussagen aus dem Büchlein **2026** (z.B. dass die
Individualbesteuerung am 8. März 2026 angenommen wurde) als Haltung des Bundesrats
**2016**. Beide Aussagen sind für sich richtig, nur für verschiedene Zeitpunkte (Folie
«Knowledge graphs: tracking positions over time»: *Same topic. Different dates.*).
Titel und Datum je Quelle im Kontext helfen dem Modell zusätzlich, die Initiativen
auseinanderzuhalten.

**Your observation (TODO 4):** Did the rewrite help? Look at the questions where `hit` changed.

**Musterbeobachtung.** Der Rewrite hilft meist bei **precision@5** (mehr Treffer aus der
richtigen Initiative, weil Titel und Fachbegriffe in der Anfrage stehen), aber nicht
zwingend bei **hit@5**: Der Gold-Chunk ist **ein bestimmter** Abschnitt, und die
umgeschriebene Anfrage kann zu einem anderen Abschnitt derselben Initiative führen. Bei
acht Fragen ändert eine einzige Frage den Mittelwert um 0.125; Unterschiede sind darum mit
Vorsicht zu deuten. Ein Rewrite kann auch schaden, wenn das Modell Begriffe ergänzt, die
nicht in der Frage stehen (falsches Jahr, falsche Initiative).

## Final Reflection (max 8 lines)

1. When does the graph help, and when would plain vector search be enough?
2. Which generated questions failed? Did the rewrite help?
3. What is one limitation of questions generated from single chunks?
4. Decision model or a text answer from an LLM for checking answers: name one advantage and one limitation of the decision model.

**Musterreflexion**

1. **Graph:** hilft, wenn die Frage harte Bedingungen enthält, die in Metadaten stehen:
   Thema, Datum, Initiative, mehrere Schritte («Initiativen vom selben Abstimmungstag»).
   Reine Vektorsuche genügt, wenn die Frage ein eindeutiges Thema hat und die Wortwahl
   variiert.
2. **Gescheiterte Fragen:** typisch allgemeine Fragen ohne Initiative («Was kritisiert das
   Parlament?») oder Fragen zu Abschnitten, die in mehreren Büchlein fast gleich stehen. Der
   Rewrite hilft vor allem der precision@5; hit@5 kann gleich bleiben oder sinken.
3. **Grenze generierter Fragen:** Jede Frage hat genau **einen** Gold-Chunk, obwohl die
   Antwort oft auch in anderen Chunks steht (Overlap, Zusammenfassung «In Kürze»). Ein
   anderer, richtiger Treffer zählt dann als Fehler. Zudem übernimmt das Modell die Wörter
   des Chunks; solche Fragen sind leichter als echte Fragen von Nutzerinnen.
4. **Decision Model:** + feste Antwortmenge mit Wahrscheinlichkeiten, maschinell
   auswertbar, Schwellen möglich (z.B. Konfidenz < 0.8 → Person prüft). − kein Beweis, kann
   sich irren und braucht einen Abgleich mit menschlichen Labels; beurteilt nur, was im
   gegebenen Kontext steht.
