"""Erzeugt die Lösungs-Notebooks zu den beiden Original-Übungen von Woche 12.

Die Original-Notebooks bleiben unverändert; die Lösungen entstehen daraus, indem die
TODO-Zellen ersetzt und Erklärungen eingefügt werden.

    Original_ZHAW/RAG_and_embeddings/RAG-and-embeddings_Loesung.ipynb
    Original_ZHAW/RAG_graphs_and_eval/RAG-graphs-and-eval_Loesung.ipynb

Hinweis: Diese Notebooks laden Hugging-Face-Modelle bzw. rufen APIs auf und lassen sich
hier nicht ausführen. Der Lösungscode folgt den Anleitungen in den Markdown-Zellen der
Originale. Die Aussagen zu den Treffern der Graph-Suche wurden offline mit den PDFs
nachgeprüft (gleiche Chunks wie im Original, siehe tools/generate_w12_data.py).

Aufruf: python tools/build_w12_originale_loesungen.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_markdown_cell

BASIS = Path(__file__).resolve().parents[1] / "04_W12_RAG_Eval" / "Original_ZHAW"

HINWEIS = """> **Lösungsfassung.** Die `TODO`-Zellen sind ausgefüllt, mit einer Erklärung
> darunter. Zuerst selbst versuchen: Die Anleitung über jeder Zelle beschreibt den Code
> Schritt für Schritt.
>
> **Dieses Notebook ist nicht ausgeführt**, weil es Modelle herunterlädt bzw. API-Keys
> braucht. Der Code folgt den Anleitungen im Notebook; Treffer und Antworten hängen vom
> Modell ab. Für die Prüfung zählt, dass du das Muster lesen und erklären kannst: Im LNW II
> wird im Notebook kein Modell aufgerufen (siehe `../../Uebungen_offline/`).
"""

# ============================================================ RAG and embeddings
E = {}

E["# TODO 1\n# Set CHUNK_SIZE"] = ('''
# TODO 1
CHUNK_SIZE = 500
CHUNK_OVERLAP = 75

# Rationale: Die Modelle zählen in Tokens, nicht in Zeichen. Das mehrsprachige Modell
# liest höchstens 128 Tokens pro Text (max_seq_length, siehe Schritt 3); englischer Text
# hat grob 4 Zeichen pro Token, 500 Zeichen sind also rund 110-125 Tokens und werden
# nicht abgeschnitten. 75 Zeichen Overlap (15 %) halten einen Satz an der Grenze zusammen.
''', """
**Erklärung.** In Übung 2 (W11) war `800 / 150` eine gute Wahl, weil das OpenAI-Modell
bis zu 8191 Tokens liest. Neu in W12: **Jedes Embedding-Modell hat ein Token-Limit**
(`max_seq_length`). Was darüber hinausgeht, wird beim Einbetten **stillschweigend
abgeschnitten** (*truncation*): Der Rest des Chunks fliesst nicht in den Vektor ein und ist
damit nicht auffindbar, obwohl er im Chunk steht.

| Modell | `max_seq_length` | 800 Zeichen ≈ | Folge |
|---|---:|---:|---|
| `all-MiniLM-L6-v2` | 256 | 170–200 Tokens | passt |
| `paraphrase-multilingual-MiniLM-L12-v2` | 128 | 170–200 Tokens | **Ende wird abgeschnitten** |

Darum ist `chunk_size` hier kleiner. Es gibt keinen einzig richtigen Wert; Punkte gibt es
für die Begründung mit **Token-Limit**, **Kontext pro Chunk** und **Overlap**.
""")

E["**Look at the output:**"] = (None, """
**Was die Ausgabe zeigt** (Folie «Text → Tokens»):

- `all-MiniLM-L6-v2` nutzt einen **WordPiece**-Tokenizer (englisch, kleingeschrieben). Ein
  Wortteil, der an ein vorheriges Stück anschliesst, beginnt mit `##`. Englische Wörter
  bleiben meist ganz, deutsche Wörter zerfallen in viele kleine Stücke
  (`Vertrauen` → `ve`, `##rt`, `##ra`, `##uen` oder ähnlich).
- `paraphrase-multilingual-MiniLM-L12-v2` nutzt einen **SentencePiece**-Tokenizer aus einem
  mehrsprachigen Vokabular. Ein Stück, das ein neues Wort **beginnt**, startet mit `▁`.
  Deutsche Wörter bleiben häufiger ganz.
- Beide fügen Sondertokens an: `[CLS] … [SEP]` bzw. `<s> … </s>`.

**Folge für das Retrieval:** Zerfällt ein Wort in bedeutungslose Stücke, kann das Modell
seine Bedeutung schlechter erfassen. Für **deutsche Fragen** an englische Berichte ist das
englische Modell darum im Nachteil.
""")

E["# TODO 2\n# Choose one model"] = ('''
# TODO 2
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embedding_model = models[EMBEDDING_MODEL_NAME]

# Justification: Das englische Modell zerlegt die deutsche Frage in viele ##-Wortstücke,
# das mehrsprachige hält deutsche Wörter meist ganz; da auch deutsche Fragen kommen, ist das
# mehrsprachige Modell besser (Chunks darum klein genug für sein Limit von 128 Tokens).

print("Using embedding model:", EMBEDDING_MODEL_NAME)
''', """
**Erklärung.** Beide Modelle liefern Vektoren mit 384 Dimensionen, aber aus
unterschiedlichen Tokens. Die Wahl muss mit der **Tokenizer-Ausgabe** begründet werden:
deutsche Frage → viele `##`-Stücke beim englischen Modell → schlechtere Bedeutung → das
mehrsprachige Modell. Wer das englische Modell wählt, kann es ebenfalls begründen
(Berichte englisch, längeres Token-Limit von 256), muss dann aber die Schwäche bei der
deutschen Probe in TODO 4 erwarten.

**Wichtig:** Chunks und Fragen müssen mit **demselben** Modell eingebettet werden. Wird das
Modell gewechselt, muss der ganze Index neu gebaut werden.
""")

E["# TODO 3\n# This function contains bugs"] = ('''
# TODO 3 (korrigiert)

def retrieve_texts(query, k, index, chunks, embedder):
    # Fehler 1+2: Die Frage als Liste übergeben (Shape (1, d) statt (d,)) und gleich
    # vorbereiten wie die Chunks: normiert und als float32.
    query_vector = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    # Fehler 4: Nie mehr Treffer verlangen, als der Index Vektoren hat.
    k = min(k, index.ntotal)
    scores, indices = index.search(query_vector, k)

    results = []
    # Fehler 3: scores und indices sind Tabellen mit einer Zeile pro Frage -> [0].
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:           # FAISS füllt fehlende Treffer mit -1
            continue
        item = chunks[int(idx)]
        results.append(
            {
                "index": int(idx),
                "source": item["source"],
                "chunk_id": item["chunk_id"],
                "similarity": float(score),
                "chunk_text": item["chunk_text"],
            }
        )
    return results
''', """
**Die vier Fehler** (je mit der Prüffrage aus der Anleitung):

| Prüffrage | Fehler im Original | Korrektur | Ohne Korrektur |
|---|---|---|---|
| Welche Shape erwartet `index.search`? | `encode(query)` liefert einen Vektor `(384,)` | `encode([query])` → `(1, 384)` | Absturz (`AssertionError`/`ValueError`) |
| Gleich vorbereitet wie die Chunks? | ohne `normalize_embeddings=True` | normieren, `float32` | **stiller Fehler**: Skalarprodukt ≠ Cosine, Werte > 1 möglich |
| Was enthalten `scores`/`indices`? | Tabellen der Form `(1, k)`, die Schleife läuft über **Zeilen** | `zip(scores[0], indices[0])` | `chunks[idx]` mit einem Array → Absturz |
| Mehr Treffer als Vektoren? | FAISS füllt mit `-1` auf | `k = min(k, index.ntotal)` und/oder `if idx == -1: continue` | **stiller Fehler**: `chunks[-1]` ist der letzte Chunk, er erscheint mehrfach |

Dazu `int(idx)` und `float(score)`: FAISS liefert NumPy-Typen; als Python-Zahlen lassen
sie sich sauber ausgeben und speichern.
""")

E["# TODO 4\n# Write one query per probe type"] = ('''
# TODO 4
probe_queries = {
    "direct": "How did Neon Assembly use communication protocols?",
    "paraphrase": "How did one squad stop players from talking over each other in tense rounds?",
    "german": "Wie hat Midnight Orbit die Kommunikation nach dem Trainerwechsel stabilisiert?",
    "out_of_scope": "How much prize money did Phantom Signal win in 2026?",
}

TOP_K = 3

for probe_type, query in probe_queries.items():
    print("=" * 80)
    print(f"{probe_type}: {query}")
    for item in retrieve_texts(query, TOP_K, faiss_index, chunk_records, embedding_model):
        print(f"- {item['chunk_id']} | similarity={item['similarity']:.3f}")
        print(f"  {item['chunk_text'][:150]}...")
''', """
**So sind die Proben gebaut:**

- `direct`: Teamname und Fachwort («communication protocols») stehen wörtlich im Bericht.
- `paraphrase`: kein Teamname, kein Fachwort; nur die Bedeutung («talking over each other»
  statt «communication»).
- `german`: dieselbe Art Frage auf Deutsch. Zeigt, ob das Modell sprachübergreifend sucht.
- `out_of_scope`: klingt nach Esports (Teamname!), aber die Angabe steht in keinem Bericht.
""")

E["**Observations (TODO 4):**"] = (None, """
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
""")

E["# TODO 5\n# Plot one probe"] = ('''
# TODO 5
plot_retrieval(probe_queries["direct"], TOP_K)
plot_retrieval(probe_queries["out_of_scope"], TOP_K)
''', None)

E["**Interpretation (TODO 5"] = (None, """
**Musterinterpretation:** Bei der gescheiterten Probe landet die Frage (rotes X) mitten in
den Chunks des genannten Teams, weil Teamname und Esports-Vokabular den Vektor dorthin
ziehen; die grün markierten Treffer sind nahe, beantworten die Frage aber nicht. Der Plot
zeigt **nicht**, ob ein Chunk die Antwort enthält, und die Abstände in 2D sind verzerrt:
UMAP drückt 384 Dimensionen auf 2, nahe im Bild ist nicht dasselbe wie relevant.
""")

E["# TODO 6a"] = ('''
# TODO 6a (korrigiert)
test_response = deepinfra_client.chat.completions.create(
    model=DEEPINFRA_MODEL,
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],   # messages (Mehrzahl)
    max_tokens=200,                                                               # max_tokens (Mehrzahl)
)
print(test_response.choices[0].message.content)   # choices ist eine Liste -> [0]
''', """
**Drei Fehler:** `message=` → `messages=`, `max_token=` → `max_tokens=` (falsche
Parameternamen geben einen `TypeError`), und `choices` ist eine **Liste** von
Antwortvarianten, darum `choices[0].message.content`. DeepInfra ist **OpenAI-kompatibel**:
gleicher Client, nur andere `base_url` und anderer Key.
""")

E["# TODO 6b"] = ('''
SYSTEM_PROMPT = """You are a careful esports analyst.
Answer only from the context in the user message.
If the context is insufficient, say: "I don't know based on the provided context."
Keep the answer concise and name the team reports you used."""


def answer_question(question, k=3):
    retrieved = retrieve_texts(question, k, faiss_index, chunk_records, embedding_model)
    context = "\\n\\n".join(f"[{item['chunk_id']}]\\n{item['chunk_text']}" for item in retrieved)

    # TODO 6b
    # 1) System-Nachricht mit den Regeln, User-Nachricht mit Kontext und Frage.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\\n{context}\\n\\nQuestion: {question}"},
    ]
    # 2) Modell mit der ganzen Liste aufrufen.
    response = deepinfra_client.chat.completions.create(
        model=DEEPINFRA_MODEL,
        messages=messages,
        max_tokens=400,
    )
    # 3) Antworttext lesen.
    answer = response.choices[0].message.content

    return answer, messages, retrieved
''', """
**Erklärung.** In W11 stand alles in **einem** Prompt (`PROMPT_TEMPLATE.format(...)`).
Hier wird getrennt:

| Rolle | Inhalt | Vergleich W11 |
|---|---|---|
| `system` | stabile Regeln: Rolle, Grounding, Verweigerungssatz | oberer Teil des Prompt-Templates; bei OpenAI `instructions=` |
| `user` | was sich pro Frage ändert: Kontext + Frage | `{context}` und `{question}` |
| `assistant` | frühere Antworten des Modells (erst in 6c) | – |

`messages` wird **zurückgegeben**, damit 6c das Gespräch fortsetzen kann; `retrieved`, damit
die Antwort **nachprüfbar** bleibt (Traceability).
""")

E["# TODO 6c"] = ('''
follow_up_question = "What exactly did the team agree to do when he called utility?"

# TODO 6c
# 1) Bisherige Antwort als assistant-Nachricht anhängen.
messages.append({"role": "assistant", "content": answer})
# 2) Folgefrage als neue user-Nachricht anhängen.
messages.append({"role": "user", "content": follow_up_question})
# 3) Modell mit dem ganzen Verlauf aufrufen.
follow_up_response = deepinfra_client.chat.completions.create(
    model=DEEPINFRA_MODEL,
    messages=messages,
    max_tokens=400,
)
follow_up_answer = follow_up_response.choices[0].message.content

# 4) Auf 400 Zeichen kürzen, "..." nur wenn wirklich gekürzt wurde.
if len(follow_up_answer) > 400:
    final_answer = follow_up_answer[:400] + "..."
else:
    final_answer = follow_up_answer

print("Messages in the conversation:", len(messages))
print([message["role"] for message in messages])
print("\\nFollow-up answer:\\n", final_answer)
''', """
**Erklärung.** Die API ist **zustandslos** (*stateless*): Sie erinnert sich an nichts.
Ein Gespräch entsteht nur, weil wir bei jedem Aufruf den **ganzen Verlauf** mitschicken.
Erwartete Ausgabe: 4 Nachrichten, Rollen `['system', 'user', 'assistant', 'user']`.

- Die Folgefrage («when **he** called utility») ist nur mit dem Verlauf verständlich: «he»
  ist Finch aus der ersten Frage. Das ist dasselbe Problem wie die vage Frage in W11.
- **Kein neues Retrieval:** Die Folgefrage nutzt den Kontext aus der ersten
  User-Nachricht. Steht die Antwort dort nicht, muss das Modell verweigern.
- **Kosten:** Jeder weitere Turn schickt alle früheren Nachrichten erneut mit, die Zahl der
  Input-Tokens wächst also mit jeder Runde.
- Häufige Fehler: Antwort nicht angehängt (Modell kennt seine eigene Antwort nicht), Rolle
  `user` statt `assistant`, `messages = [...]` neu erstellt statt `append`.
""")

E["## Final Reflection"] = (None, """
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
""")

# ============================================================ Graphs and evaluation
G = {}

G["Look at the initiative IDs"] = (None, """
**Lösung zur Frage.** Nein. Die reine Vektorsuche bevorzugt Chunks mit **Nationalrat,
Ständerat und Stimmenzahlen**, also die Abstimmungsseiten der Initiativen von **2016**
(`H2016`, `D2016`, `S2016`). Keine davon betrifft die Gesundheit. Die Frage ist ähnlich zum
**Wortlaut** dieser Chunks, nicht zum gefragten **Thema** (*similarity is not relevance*).
""")

G["# TODO 1a"] = ('''
# TODO 1a
# 1) Chunk-IDs aller Initiativen zum Thema "gesundheit" (exakter Graph-Filter).
allowed_ids = graph_candidates("gesundheit")
# 2) Dieselbe Frage, aber nur innerhalb dieser Chunks suchen.
graph_hits = vector_search(question, allowed_chunk_ids=allowed_ids, k=6)

print("Allowed chunks:", len(allowed_ids))
show_hits(graph_hits)
''', """
**Erklärung.** `graph_candidates("gesundheit")` folgt den Kanten rückwärts vom Themenknoten
zu den Initiativen (`P2024`, `K2024`, `U2024`, `F2026`) und von dort vorwärts zu ihren
Chunks. Das ist ein **exakter Filter auf Metadaten**, kein Embedding. Danach sucht die
Vektorsuche nur noch **innerhalb** dieser Chunks. Erwartet: nur noch Gesundheits-Initiativen,
oben die kurzen Chunks mit «Abstimmung im Nationalrat … Abstimmung im Ständerat».

Reihenfolge merken: **zuerst Graph (welche Dokumente kommen in Frage?), dann Vektor (welche
Passage passt am besten?)**.
""")

G["# TODO 1b"] = ('''
question_2016 = "Was sagte der Bundesrat 2016 zur Besteuerung von Ehepaaren?"

plain_hits_2016 = vector_search(question_2016, k=6)
print("Plain search:")
show_hits(plain_hits_2016)

# TODO 1b
# Thema "steuern" UND Abstimmung im Jahr 2016 (Datum als Text JJJJ-MM-TT vergleichbar).
allowed_ids_2016 = graph_candidates("steuern", "2016-01-01", "2016-12-31")
graph_hits_2016 = vector_search(question_2016, allowed_chunk_ids=allowed_ids_2016, k=6)

print()
print("Graph search:")
show_hits(graph_hits_2016)
''', """
**Erklärung.** Das Thema `steuern` haben zwei Initiativen: `H2016` («Heiratsstrafe», 2016)
und `C2026` (faire Bundessteuern für Ehepaare, 2026). Inhaltlich sind sie fast gleich,
darum liefert die reine Vektorsuche Chunks **beider** Jahre. Embeddings kennen keine Zeit:
«2016» in der Frage ist nur ein Token unter vielen. Der Datumsfilter im Graphen lässt nur
`H2016` übrig.

Dass der Vergleich `date_from <= vote_date <= date_to` mit **Text** funktioniert, liegt am
Format `JJJJ-MM-TT`: Text wird Zeichen für Zeichen verglichen, und bei diesem Format ist die
alphabetische Reihenfolge gleich der zeitlichen. Bei `28.02.2016` ginge das **nicht**.
""")

G["**Your observation (TODO 1):**"] = (None, """
**Musterbeobachtung.** Mit dem Graphen stammen alle Treffer aus den gewünschten
Initiativen: bei 1a nur Gesundheit, bei 1b nur `H2016`. Ohne Graph mischt die Antwort die
Jahre: Sie zitiert womöglich Aussagen aus dem Büchlein **2026** (z.B. dass die
Individualbesteuerung am 8. März 2026 angenommen wurde) als Haltung des Bundesrats
**2016**. Beide Aussagen sind für sich richtig, nur für verschiedene Zeitpunkte (Folie
«Knowledge graphs: tracking positions over time»: *Same topic. Different dates.*).
Titel und Datum je Quelle im Kontext helfen dem Modell zusätzlich, die Initiativen
auseinanderzuhalten.
""")

G["# TODO 2\n# Write a prompt template"] = ('''
# TODO 2
QUESTION_PROMPT = """Schreibe genau EINE kurze Frage auf Deutsch, die der folgende Text beantwortet.
Die Person, die die Frage liest, sieht den Text nicht. Nenne darum in der Frage den Namen
oder das Thema der Initiative (und das Jahr, wenn es im Text steht).
Gib nur die Frage zurück, ohne Einleitung, ohne Antwort und ohne Anführungszeichen.

Text:
{text}
"""

random.seed(7)
sample_chunks = random.sample(chunks, 8)

eval_rows = []
for chunk in sample_chunks:
    generated_question = ask_openai(QUESTION_PROMPT.format(text=chunk["text"]))
    eval_rows.append(
        {"question": generated_question, "chunk_id": chunk["chunk_id"], "initiative": chunk["initiative"]}
    )

pd.DataFrame(eval_rows)
''', """
**Erklärung.** Für die Bewertung des Retrievals braucht es Fragen, bei denen man weiss, wo
die Antwort steht (**Referenzdatensatz**). Hier entsteht er automatisch: Die Frage wird aus
einem Chunk erzeugt, also ist **dieser Chunk der erwartete Treffer** (Gold-Chunk).

- **«EINE»** und **«nur die Frage»**: Sonst schreibt das Modell eine Liste oder eine
  Einleitung, und die Suche bekommt Ballast.
- **Initiative nennen:** Fragen wie «Was kritisiert das Parlament?» passen auf fast jedes
  Büchlein und sind ohne den Text nicht beantwortbar.
- `random.seed(7)` macht die Stichprobe **reproduzierbar**: dieselben acht Chunks bei jedem
  Lauf.
- `{text}` muss bleiben, `.format(text=...)` füllt es.
""")

G["# TODO 3\n    # hit"] = ('''
K = 5

results = []
for row in eval_rows:
    hits = vector_search(row["question"], k=K)
    retrieved_chunk_ids = [hit["chunk_id"] for hit in hits]
    retrieved_initiatives = [hit["initiative"] for hit in hits]

    # TODO 3
    # hit@k: Ist der Gold-Chunk unter den k Treffern?
    hit = row["chunk_id"] in retrieved_chunk_ids
    # precision@k: Anteil der k Treffer aus der erwarteten Initiative.
    precision = retrieved_initiatives.count(row["initiative"]) / K

    results.append({"question": row["question"], "hit": hit, "precision": precision})

results_table = pd.DataFrame(results)
print("hit@5:", results_table["hit"].mean())
print("precision@5:", results_table["precision"].mean())
results_table
''', """
**Erklärung.**

| Mass | Frage | Rechnung | Wertebereich |
|---|---|---|---|
| **hit@k** | Ist der **eine** erwartete Chunk unter den Top k? | `gold in liste` | `True`/`False` je Frage, Mittelwert = Anteil Fragen mit Treffer |
| **precision@k** | Wie **sauber** ist die Trefferliste? | relevante Treffer ÷ **k** | 0 bis 1 |
| **recall@k** (Folien) | Wie viel der **bekannten** Belege wurde gefunden? | relevante Treffer ÷ **alle relevanten** | 0 bis 1 |

- `results_table["hit"].mean()` funktioniert, weil `True` als 1 und `False` als 0 zählt.
- «Relevant» heisst hier: **aus der erwarteten Initiative**. Das ist eine grobe Annahme: Ein
  Chunk derselben Initiative muss die Frage nicht beantworten.
- Typischer Fehler: durch `len(hits)` statt `K` teilen (gleich, solange immer k Treffer
  kommen) oder durch die Anzahl relevanter Chunks (das wäre Recall).
""")

G["# TODO 4a"] = ('''
# TODO 4a
REWRITE_PROMPT = """Formuliere die folgende Frage in eine kurze deutsche Suchanfrage für ein
Archiv mit Abstimmungsbüchlein um. Nenne den Titel oder das Thema der Initiative, das
Abstimmungsjahr, wenn es bekannt ist, und die wichtigsten Fachbegriffe.
Gib nur die Suchanfrage zurück, ohne Erklärung.

Frage: {question}
"""

print("Original:", eval_rows[0]["question"])
print("Rewrite: ", ask_openai(REWRITE_PROMPT.format(question=eval_rows[0]["question"])))
''', """
**Erklärung.** **Query Rewriting** (Folie «Query Augmentation / Rewrite»): Ein LLM
formuliert die Frage so um, wie sie in den Dokumenten stehen würde, mit Fachbegriffen und
Namen. «Nur die Suchanfrage» ist wichtig, sonst wird die Erklärung des Modells mit
eingebettet. Im Unterschied zu W11 (`rewrite_query_if_vague` mit fester Liste) entscheidet
hier ein Modell, und **jede** Frage wird umgeschrieben.
""")

G["# TODO 4b"] = ('''
# TODO 4b
rewrite_results = []
for row in eval_rows:
    rewritten = ask_openai(REWRITE_PROMPT.format(question=row["question"]))
    hits = vector_search(rewritten, k=K)
    retrieved_chunk_ids = [hit["chunk_id"] for hit in hits]
    retrieved_initiatives = [hit["initiative"] for hit in hits]

    hit = row["chunk_id"] in retrieved_chunk_ids
    precision = retrieved_initiatives.count(row["initiative"]) / K

    rewrite_results.append({"rewritten": rewritten, "hit": hit, "precision": precision})

rewrite_table = pd.DataFrame(rewrite_results)
print("Original: hit@5 =", results_table["hit"].mean(), "| precision@5 =", results_table["precision"].mean())
print("Rewrite:  hit@5 =", rewrite_table["hit"].mean(), "| precision@5 =", rewrite_table["precision"].mean())
rewrite_table
''', """
**Erklärung.** Gleiche Schleife, gleiche Masse, gleicher Gold-Chunk; nur die **Suchanfrage**
ist anders. So ist der Vergleich fair: Es ändert sich genau eine Stelle.
""")

G["**Your observation (TODO 4):**"] = (None, """
**Musterbeobachtung.** Der Rewrite hilft meist bei **precision@5** (mehr Treffer aus der
richtigen Initiative, weil Titel und Fachbegriffe in der Anfrage stehen), aber nicht
zwingend bei **hit@5**: Der Gold-Chunk ist **ein bestimmter** Abschnitt, und die
umgeschriebene Anfrage kann zu einem anderen Abschnitt derselben Initiative führen. Bei
acht Fragen ändert eine einzige Frage den Mittelwert um 0.125; Unterschiede sind darum mit
Vorsicht zu deuten. Ein Rewrite kann auch schaden, wenn das Modell Begriffe ergänzt, die
nicht in der Frage stehen (falsches Jahr, falsche Initiative).
""")

G["# TODO 5a"] = ('''
# TODO 5a
# 1. NR lehnte mit 107 zu 85 ab: steht genau so im Kontext.
# 2. Kontext: "Bundesrat und Parlament empfehlen, die Initiative abzulehnen." -> Gegenteil.
# 3. Volksabstimmung und Datum stehen nicht im Kontext.
my_labels = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]
''', """
**Erklärung.** Entscheidend ist **nur der Kontext**, nicht das eigene Wissen. Antwort 3 ist
historisch richtig (das Volk lehnte am 28.02.2016 knapp ab), aber der Chunk `H2016-p4-0`
sagt nichts darüber. Darum **INSUFFICIENT_EVIDENCE**, nicht SUPPORTED: Geprüft wird, ob die
Quelle die Aussage **stützt**, nicht, ob sie stimmt.

| Label | Bedeutung | Folien-Verdict |
|---|---|---|
| SUPPORTED | Der Kontext sagt das. | Supported |
| CONTRADICTED | Der Kontext sagt etwas anderes. | Contradicted |
| INSUFFICIENT_EVIDENCE | Der Kontext sagt nicht, ob es stimmt. | Unsupported / Unknowable |
""")

G["# TODO 5b\ndef"] = ('''
# TODO 5b
def ask_openai_decisions(text):
    response = requests.post(
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": f"Bearer {openai_api_key}"},
        timeout=60,
        json={
            "model": "gpt-6-luna",
            "input": text,
            "questions": [grounding_question],   # Liste, auch bei nur einer Frage
        },
    )
    response.raise_for_status()
    return response.json()["answers"][0]      # nur eine Frage -> erste Antwort


for answer, my_label in zip(answers_to_check, my_labels):
    result = ask_openai_decisions(f"Context:\\n{context}\\n\\nAnswer:\\n{answer}")
    print(answer)
    if result.get("type") == "refusal":
        print("  my label:", my_label, "| model: refusal (keine Wahl)")
        continue
    print("  my label:", my_label, "| model:", result["choice"], "| confidence:", round(result["confidence"], 2))
    print("  probabilities:", result["probabilities"])
''', """
**Erklärung.** Gleiches Muster wie `ask_openai_decisions` im LLM-Intro, mit zwei
Unterschieden: Die Fragen-Liste enthält **eine** `choice`-Frage statt zwei `predicate`-Fragen,
und darum wird nur die **erste** Antwort zurückgegeben.

| | `predicate` (W11) | `choice` (W12) |
|---|---|---|
| Frage | Ja/Nein | eine von mehreren festen Antworten |
| Rückgabe | `probability` (für «Ja») | `choice`, `confidence`, `probabilities` je Antwort |
| Beispiel | «Nennt der Text den Ja-Anteil?» | SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE |

Die `probabilities` summieren sich zu 1, `confidence` ist die Wahrscheinlichkeit der
gewählten Antwort. Beim Typ `refusal` gibt es **keine** Wahl; der Code fängt das ab.

**Vergleich mit den eigenen Labels** (Folie «Decision Models for RAG Evaluation»): Das
Modell liefert ein **strukturiertes Urteil, keine Wahrheit**. Bei Abweichungen den
Quelltext lesen und entscheiden, wer recht hat.
""")

G["## Final Reflection"] = (None, """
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
""")


def patch(pfad, ziel, ersetzungen, titel_zusatz):
    nb = nbformat.read(pfad, as_version=4)
    neu = []
    getroffen = set()
    for z in nb.cells:
        s = "".join(z.source)
        passend = [k for k in ersetzungen if k in s]
        treffer = max(passend, key=len) if passend else None
        if treffer is None:
            neu.append(z)
        else:
            getroffen.add(treffer)
            code, erklaerung = ersetzungen[treffer]
            if code is not None:
                z.source = code.strip()
                z.outputs, z.execution_count = [], None
            neu.append(z)
            if erklaerung:
                neu.append(new_markdown_cell(erklaerung.strip()))
        if z is nb.cells[0]:
            neu.append(new_markdown_cell(HINWEIS.strip() + titel_zusatz))
    fehlt = set(ersetzungen) - getroffen
    if fehlt:
        raise SystemExit(f"Nicht gefunden in {pfad.name}: {fehlt}")
    nb.cells = neu
    nbformat.write(nb, ziel)
    print(f"{len(ersetzungen)} Ersetzungen -> {ziel.relative_to(BASIS.parents[1])}")


patch(BASIS / "RAG_and_embeddings" / "RAG-and-embeddings.ipynb",
      BASIS / "RAG_and_embeddings" / "RAG-and-embeddings_Loesung.ipynb", E,
      "\n>\n> Gelöst: TODO 1–6 (inkl. 6a–6c), Beobachtungen und Schlussreflexion.")
patch(BASIS / "RAG_graphs_and_eval" / "RAG-graphs-and-eval.ipynb",
      BASIS / "RAG_graphs_and_eval" / "RAG-graphs-and-eval_Loesung.ipynb", G,
      "\n>\n> Gelöst: TODO 1–5 (inkl. a/b), Beobachtungen und Schlussreflexion.")
