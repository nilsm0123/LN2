"""Baut 04_W12_RAG_Eval/W12_Rezepte.ipynb: Code-Rezepte zu Woche 12 (nur was gegenüber W11 neu ist).

Jedes Rezept ist für sich lauffähig (nur das Setup ausführen) und hat Stichwörter für die
Suche mit Ctrl+F. Aufruf: python tools/build_w12_rezepte.py
"""
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

sys.path.insert(0, str(Path(__file__).parent))
from w12_inhalt import SETUP as SETUP_UEB  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "04_W12_RAG_Eval"
KERNEL = os.environ.get("LN2_KERNEL", "python3")

ALT = '''DATA = Path.cwd() / "data"
if not (DATA / "es_chunks.csv").exists():
    DATA = Path.cwd() / "04_W12_RAG_Eval" / "Uebungen_offline" / "data"'''
NEU = '''DATA = Path.cwd() / "Uebungen_offline" / "data"
if not (DATA / "es_chunks.csv").exists():
    DATA = Path.cwd() / "04_W12_RAG_Eval" / "Uebungen_offline" / "data"'''
assert ALT in SETUP_UEB
SETUP = SETUP_UEB.replace(ALT, NEU)

R = []


def rezept(titel, stichw, aufgabe, code, hinweis="", lesen=False):
    R.append((titel, stichw, aufgabe, code.strip(), hinweis.strip(), lesen))


# ================================================================ A Tokens
rezept("Tokens zählen und Tokenizer vergleichen",
       "Token, Tokenizer, tokenizer, input_ids, convert_ids_to_tokens, WordPiece, SentencePiece, ##, ▁, Wortstück",
       "«Vergleichen Sie die Tokenisierung der beiden Modelle. Welches Modell wählen Sie?» (Original TODO 2)", '''
# Daten: eine Zeile pro Text und Modell, Tokens mit | getrennt.
tabelle = df_es_tokens.pivot_table(index="text_id", columns="model", values="n_tokens")
print(tabelle)

# Wortstücke zählen: WordPiece "##" = Fortsetzung, SentencePiece "▁" = Wortanfang.
def fortsetzungen(tokens, model):
    t = tokens.split("|")
    if "MiniLM-L6" in model:
        return sum(x.startswith("##") for x in t)
    return sum(not x.startswith("▁") and x.isalnum() for x in t)

print(df_es_tokens.assign(fortsetzungen=[fortsetzungen(t, m) for t, m in
                                         zip(df_es_tokens["tokens"], df_es_tokens["model"])])
      [["text_id", "model", "n_tokens", "fortsetzungen"]].to_string(index=False))

# So im Original (mit echtem Modell, nur lesen):
#   token_ids = model.tokenizer(text)["input_ids"]
#   tokens = model.tokenizer.convert_ids_to_tokens(token_ids)
#   print(len(tokens), tokens[:25])
''', """
**Merksätze:** Modelle sehen **Tokens**, nicht Wörter; jedes Modell hat seinen **eigenen Tokenizer**. `[CLS]`/`[SEP]`
bzw. `<s>`/`</s>` sind Sondertokens. Viele Wortstücke = Bedeutung schwerer zu erfassen. Deutsche Fragen an ein rein
englisches Modell → viele `##`-Stücke → mehrsprachiges Modell wählen.
""")

rezept("Token-Limit prüfen (Truncation)",
       "max_seq_length, Token-Limit, truncation, abgeschnitten, chunk_size, Zeichen vs Tokens",
       "«Begründen Sie CHUNK_SIZE mit dem Token-Limit des Modells.» (Original TODO 1)", '''
LIMIT = 128                       # max_seq_length des mehrsprachigen Modells (ES_MODELS)
n_tok = df_es_chunks["chunk_text"].apply(lambda t: tokens_schaetzen(t, "multilingual"))
print("Chunks:", len(n_tok), "| max:", n_tok.max(), "| über Limit:", (n_tok > LIMIT).sum(),
      "| Anteil:", round((n_tok > LIMIT).mean(), 2))

# Im Original (echtes Modell):
#   print(model.max_seq_length)                                   # 256 bzw. 128
#   n = [len(model.tokenizer(t)["input_ids"]) for t in chunk_texts]
''', """
`chunk_size` zählt **Zeichen**, das Modell **Tokens** (englisch grob 4 Zeichen pro Token). Was über
`max_seq_length` liegt, wird **ohne Fehlermeldung abgeschnitten** und ist nicht mehr auffindbar (**stiller
Fehler**). all-MiniLM-L6-v2: 256, paraphrase-multilingual-MiniLM-L12-v2: 128, beide 384 Dimensionen.
""")

rezept("One-Hot vs. Embedding",
       "One-Hot, one_hot, keine Ähnlichkeit, Stichwortsuche, Bedeutung aus Kontext, semantisch",
       "«Warum findet One-Hot ‹Ehe› und ‹Heirat› nicht als ähnlich?»", '''
vokabular = ["ehe", "familie", "heirat", "rente", "steuer"]

def one_hot(wort, vokabular):
    return np.array([1.0 if w == wort else 0.0 for w in vokabular])

a, b = one_hot("ehe", vokabular), one_hot("heirat", vokabular)
print(a, b, "Cosine:", a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
''', """
One-Hot: jedes Wort eine eigene Achse → verschiedene Wörter immer **senkrecht** (Cosine 0), **keine Ähnlichkeit**.
Embeddings lernen Bedeutung aus dem **Kontext** («bank» am Fluss vs. Geldinstitut) und geben ähnlichen Bedeutungen
ähnliche Vektoren.
""")

rezept("Ähnlichkeitsmasse: Cosine, Euklid (L2), Manhattan (L1)",
       "Cosine Similarity, euklidische Distanz, L2, Manhattan, L1, Winkel, Distanz, normieren, linalg.norm",
       "«Berechnen Sie die Ähnlichkeit von Query [50, 10] zu [48, 12] und [12, 48].»", '''
query, answer, wrong = np.array([50, 10]), np.array([48, 12]), np.array([12, 48])

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))   # Winkel: grösser = ähnlicher

def l2(a, b):
    return np.linalg.norm(a - b)                              # Luftlinie: kleiner = ähnlicher

def l1(a, b):
    return np.abs(a - b).sum()                                # Summe je Achse: kleiner = ähnlicher

for name, v in [("answer", answer), ("wrong", wrong)]:
    print(name, round(cosine(query, v), 4), round(l2(query, v), 2), l1(query, v))

# Normiert: Skalarprodukt = Cosine, und L2² = 2 - 2·cos (gleiche Reihenfolge)
qn, an = query / np.linalg.norm(query), answer / np.linalg.norm(answer)
print("normiert:", round(qn @ an, 4), round(np.linalg.norm(qn - an) ** 2, 4), round(2 - 2 * (qn @ an), 4))
''', """
**Falle:** Similarity → absteigend sortieren, Distanz → aufsteigend. Bei unterschiedlich langen Vektoren urteilen
Cosine und L2 verschieden; nach dem Normieren gleich.
""")

# ================================================================ B FAISS
rezept("Chunks einbetten und FAISS-Index bauen",
       "SentenceTransformer, encode, normalize_embeddings, float32, IndexFlatIP, add, ntotal, shape, Embedding",
       "«Betten Sie die Chunks ein und bauen Sie den Index.» (Original Schritt 4)", '''
chunk_texts = [item["chunk_text"] for item in chunk_records]
chunk_embeddings = embedding_model.encode(
    chunk_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,          # Länge 1 -> Inner Product = Cosine
).astype("float32")                     # FAISS verlangt float32
print("shape:", chunk_embeddings.shape, "| Norm erster Vektor:", round(float(np.linalg.norm(chunk_embeddings[0])), 4))

faiss_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])   # [1] = Dimensionen
faiss_index.add(chunk_embeddings)
print("ntotal:", faiss_index.ntotal, "| Chunks:", len(chunk_records))

# Original: embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
#           embedding_model.get_embedding_dimension() -> 384
''', """
Kontrolle: `ntotal == len(chunk_records)`, Norm = 1.0. `IndexFlatIP` = exakt (vergleicht mit allen); bei Millionen
Vektoren **ANN**-Indizes (schneller, nicht garantiert exakt).
""")

rezept("Index und Chunks speichern und laden",
       "faiss.write_index, faiss.read_index, pickle, dump, load, wb, rb, speichern, laden, Kernel-Absturz",
       "«Speichern Sie Index und Chunks und laden Sie beides wieder.» (Original Schritt 5)", '''
emb = embedding_model.encode([c["chunk_text"] for c in chunk_records], normalize_embeddings=True).astype("float32")
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

os.makedirs("faiss_uebung", exist_ok=True)
faiss.write_index(index, "faiss_uebung/esports.index")
with open("faiss_uebung/chunk_records.pkl", "wb") as f:      # wb = write binary
    pickle.dump(chunk_records, f)

loaded_index = faiss.read_index("faiss_uebung/esports.index")
with open("faiss_uebung/chunk_records.pkl", "rb") as f:      # rb = read binary
    loaded_chunk_records = pickle.load(f)
print("match:", loaded_index.ntotal == len(loaded_chunk_records))
''', """
FAISS speichert **nur Vektoren** und liefert **Positionen**. Ohne die Chunk-Liste in **derselben Reihenfolge** kann
man Treffer nicht ihrem Text zuordnen.
""")

rezept("retrieve_texts: korrekter Retriever (4 typische Fehler)",
       "retrieve_texts, index.search, scores[0], indices[0], encode([query]), -1, k > ntotal, min(k, ntotal), Retriever reparieren",
       "«Der Retriever enthält Fehler. Korrigieren Sie ihn.» (Original TODO 3)", '''
emb = embedding_model.encode([c["chunk_text"] for c in chunk_records], normalize_embeddings=True).astype("float32")
faiss_index = faiss.IndexFlatIP(emb.shape[1])
faiss_index.add(emb)


def retrieve_texts(query, k, index, chunks, embedder):
    query_vector = embedder.encode([query], convert_to_numpy=True,          # [query] -> Shape (1, d)
                                   normalize_embeddings=True).astype("float32")  # wie die Chunks
    k = min(k, index.ntotal)                                                  # Randfall k > ntotal
    scores, indices = index.search(query_vector, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):                            # [0]: eine Frage
        if idx == -1:                                                         # -1 = kein Treffer
            continue
        item = chunks[int(idx)]
        results.append({"index": int(idx), "source": item["source"], "chunk_id": item["chunk_id"],
                        "similarity": float(score), "chunk_text": item["chunk_text"]})
    return results


for item in retrieve_texts("How did Iron Tide recover after bad starts?", 3, faiss_index, chunk_records, embedding_model):
    print(f"- {item['chunk_id']} | similarity={item['similarity']:.3f}")
print("Randfall:", len(retrieve_texts("How did Iron Tide recover after bad starts?", 999, faiss_index,
                                      chunk_records, embedding_model)) == faiss_index.ntotal)
''', """
| Fehler | Symptom |
|---|---|
| `encode(query)` statt `encode([query])` | Absturz: `not enough values to unpack` |
| ohne `normalize_embeddings=True` | **still**: Similarity > 1, falsche Reihenfolge |
| `zip(scores, indices)` | Absturz bzw. Arrays statt Zahlen |
| kein `min(k, ntotal)` / `-1` nicht abgefangen | **still**: letzter Chunk mehrfach (`chunks[-1]`) |
""")

rezept("Proben-Tabelle: beste Similarity je Frage",
       "probe, direct, paraphrase, german, out_of_scope, beste Similarity, Similarity is not relevance",
       "«Schreiben Sie je eine Probe-Query und vergleichen Sie die Scores.» (Original TODO 4)", '''
emb = embedding_model.encode([c["chunk_text"] for c in chunk_records], normalize_embeddings=True).astype("float32")
idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb)

zeilen = []
for r in df_es_queries.itertuples():
    q = embedding_model.encode([r.query], normalize_embeddings=True).astype("float32")
    s, i = idx.search(q, 3)
    zeilen.append({"typ": r.typ, "query": r.query[:50], "top_chunk": chunk_records[int(i[0][0])]["chunk_id"][18:],
                   "top_sim": round(float(s[0][0]), 3)})
print(pd.DataFrame(zeilen).to_string(index=False))
''', """
Die Suche liefert **immer** k Treffer. Tiefe Similarity ≠ sicher irrelevant, hohe ≠ beantwortet. Probe-Typen:
`direct` (Wörter aus dem Bericht), `paraphrase` (ohne Namen/Fachwörter), `german`, `out_of_scope` (klingt passend,
steht nicht drin).
""")

rezept("Distance Thresholding: Schwelle kalibrieren",
       "Schwelle, Threshold, Distance Thresholding, positiv, negativ, kalibrieren, Mindestwert, max, min, Fehlalarm",
       "«Bestimmen Sie eine Schwelle aus positiven und negativen Beispielfragen.»", '''
emb = embedding_model.encode([c["chunk_text"] for c in chunk_records], normalize_embeddings=True).astype("float32")
idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb)

def best_sim(frage):
    q = embedding_model.encode([frage], normalize_embeddings=True).astype("float32")
    return float(idx.search(q, 1)[0][0][0])

kal = df_es_queries[df_es_queries["typ"].isin(["positiv", "negativ"])].copy()
kal["best_sim"] = kal["query"].apply(best_sim)
max_neg = kal.loc[kal["typ"] == "negativ", "best_sim"].max()
min_pos = kal.loc[kal["typ"] == "positiv", "best_sim"].min()
SCHWELLE = (max_neg + min_pos) / 2
print(f"max negativ {max_neg:.3f} | min positiv {min_pos:.3f} | Schwelle {SCHWELLE:.3f} | Lücke: {max_neg < min_pos}")

# Anwenden: vor dem LLM-Aufruf verweigern
frage = "How much prize money did Phantom Signal win in 2026?"
print(frage, "->", "verweigern" if best_sim(frage) < SCHWELLE else "beantworten")
''', """
Schwelle = Erfahrungswert **für dieses Modell und diese Daten**. Entscheidend ist der **beste** Treffer (`max`,
nicht `mean`). Zu wenige Kalibrierfragen → Fehlalarme bei umschriebenen Fragen. Kombinierbar mit Top-k; ersetzt den
Verweigerungssatz im Prompt nicht.
""")

# ================================================================ C Graph
rezept("Knowledge Graph aus Metadaten bauen",
       "networkx, nx.DiGraph, add_node, add_edge, kind, relation, voted_on, addresses, has_chunk, Knoten, Kanten",
       "«Bauen Sie den Graphen aus initiatives.json.» (Original Schritt 3)", '''
graph = nx.DiGraph()
for initiative in initiatives:
    i_node, d_node = "initiative:" + initiative["id"], "date:" + initiative["date"]
    graph.add_node(i_node, kind="initiative", date=initiative["date"])
    graph.add_node(d_node, kind="date")
    graph.add_edge(i_node, d_node, relation="voted_on")
    for topic in initiative["topics"]:
        graph.add_node("topic:" + topic, kind="topic")
        graph.add_edge(i_node, "topic:" + topic, relation="addresses")
for chunk in chunks:
    graph.add_node("chunk:" + chunk["chunk_id"], kind="chunk")
    graph.add_edge("initiative:" + chunk["initiative"], "chunk:" + chunk["chunk_id"], relation="has_chunk")

print("Nodes:", graph.number_of_nodes(), "| Edges:", graph.number_of_edges())
print(pd.Series([d["kind"] for _, d in graph.nodes(data=True)]).value_counts().to_dict())
print("Kante:", graph.edges["initiative:H2016", "date:2016-02-28"])
''', """
Kanten aus **Metadaten**, nicht aus einem LLM → exakt und nachprüfbar. Gemeinsame Themen-/Datumsknoten verbinden
Initiativen. Alle Kanten zeigen **von der Initiative weg**.
""")

rezept("Kanten folgen und graph_candidates (Thema, Datum)",
       "predecessors, successors, rückwärts, vorwärts, graph_candidates, date_from, date_to, Datum als Text, JJJJ-MM-TT",
       "«Wählen Sie die Chunks zum Thema X im Jahr Y.» (Original TODO 1a/1b)", '''
graph = nx.DiGraph()
for ini in initiatives:
    graph.add_node("initiative:" + ini["id"], kind="initiative", date=ini["date"])
    graph.add_edge("initiative:" + ini["id"], "date:" + ini["date"])
    for t in ini["topics"]:
        graph.add_edge("initiative:" + ini["id"], "topic:" + t)
for c in chunks:
    graph.add_edge("initiative:" + c["initiative"], "chunk:" + c["chunk_id"])

print(list(graph.predecessors("date:2024-06-09")))     # Datum -> Initiativen (rückwärts)
print(list(graph.predecessors("topic:steuern")))       # Thema -> Initiativen (rückwärts)


def graph_candidates(topic, date_from="1900-01-01", date_to="2100-12-31"):
    chunk_ids = []
    for initiative_node in graph.predecessors("topic:" + topic):
        vote_date = graph.nodes[initiative_node]["date"]
        if date_from <= vote_date <= date_to:              # nur mit JJJJ-MM-TT korrekt!
            for node in graph.successors(initiative_node):  # Initiative -> Chunks (vorwärts)
                if node.startswith("chunk:"):
                    chunk_ids.append(node.replace("chunk:", ""))
    return chunk_ids


print(len(graph_candidates("gesundheit")), len(graph_candidates("steuern", "2016-01-01", "2016-12-31")))
''', """
**Fallen:** `successors` statt `predecessors` beim Thema → leere Liste (still). Datum als `TT.MM.JJJJ` → falscher
Textvergleich (still). `"chunk:"` nicht entfernen → keine Übereinstimmung mit `chunk_id`.
""")

rezept("Graph-Filter + Vektorsuche (und dasselbe mit pandas)",
       "allowed_chunk_ids, vector_search, Filter, Metadatenfilter, GraphRAG, explode, isin, ohne networkx",
       "«Suchen Sie nur innerhalb der Chunks zum Thema X.»", '''
df_ini = pd.DataFrame(initiatives).explode("topics")          # eine Zeile pro Thema
auswahl = df_ini[(df_ini["topics"] == "steuern") & df_ini["date"].between("2016-01-01", "2016-12-31")]
allowed_ids = df_ab_chunks.loc[df_ab_chunks["initiative"].isin(auswahl["id"]), "chunk_id"].tolist()

frage = "Was sagte der Bundesrat 2016 zur Besteuerung von Ehepaaren?"
print("Ohne Filter:"); show_hits(vector_search(frage, k=4))
print("Mit Filter:");  show_hits(vector_search(frage, allowed_chunk_ids=allowed_ids, k=4))
''', """
Reihenfolge: **erst exakter Filter** (welche Dokumente kommen in Frage?), **dann Vektorsuche** (welche Passage passt
am besten?). Embeddings kennen keine Zeit; gleiche Themen verschiedener Jahre vermischen sich ohne Filter.
""")

# ================================================================ D Evaluation
rezept("hit@k und precision@k",
       "hit@k, hit, precision@k, precision, Gold-Chunk, gold_chunk_id, eval, mean, Evaluation, Retrieval bewerten",
       "«Berechnen Sie hit@5 und precision@5.» (Original TODO 3)", '''
K = 5
results = []
for row in df_ab_queries[df_ab_queries["typ"] == "eval"].to_dict("records"):
    hits = vector_search(row["question"], k=K)
    retrieved_chunk_ids = [h["chunk_id"] for h in hits]
    retrieved_initiatives = [h["initiative"] for h in hits]
    results.append({"query_id": row["query_id"],
                    "hit": row["gold_chunk_id"] in retrieved_chunk_ids,                    # Gold-CHUNK dabei?
                    "precision": retrieved_initiatives.count(row["initiative"]) / K})       # Anteil aus Initiative
results_table = pd.DataFrame(results)
print("hit@5:", results_table["hit"].mean(), "| precision@5:", results_table["precision"].mean())
''', """
`mean()` von `True/False` = Anteil. **Fallen:** Initiative statt Chunk prüfen (hit zu gut), durch Anzahl relevanter
statt durch `K` teilen (das wäre Recall).
""")

rezept("Precision@k und Recall@k mit einer Menge relevanter Chunks",
       "Recall, recall@k, Precision, relevant, alle relevanten, top-3, top-6, Konfiguration vergleichen",
       "«Vergleichen Sie Precision und Recall für top-3 und top-6.»", '''
# Folienbeispiel: 5 relevante bekannt
for name, gefunden, k in [("top-3", 2, 3), ("top-6", 4, 6)]:
    print(name, "precision", round(gefunden / k, 2), "| recall", round(gefunden / 5, 2))

# Mit Daten: relevante Menge festlegen, dann für jede Konfiguration zählen
relevant = set(df_ab_chunks.loc[df_ab_chunks["initiative"].isin(["P2024", "K2024", "U2024", "F2026"])
                                & df_ab_chunks["chunk_text"].str.contains("Nationalrat"), "chunk_id"])
hits = vector_search("Wie stimmten Nationalrat und Ständerat über die Initiativen zur Gesundheit ab?", k=6)
for k in (3, 6):
    gef = sum(h["chunk_id"] in relevant for h in hits[:k])
    print(f"k={k}: precision {gef / k:.2f} | recall {gef / len(relevant):.2f}")
''', """
Precision = relevante gefundene ÷ **gefundene**; Recall = relevante gefundene ÷ **alle relevanten**. Grösseres k →
Recall steigt, mehr Ablenker (Noise) im Prompt.
""")

rezept("Original vs. Rewrite (oder zwei Konfigurationen) vergleichen",
       "Rewrite, Query Rewriting, vergleichen, merge, suffixes, geändert, Konfiguration, fairer Vergleich",
       "«Hat der Rewrite geholfen? Bei welchen Fragen änderte sich hit?» (Original TODO 4)", '''
def bewerte(spalte, K=5):
    zeilen = []
    for row in df_ab_queries[df_ab_queries["typ"] == "eval"].to_dict("records"):
        hits = vector_search(row[spalte], k=K)
        zeilen.append({"query_id": row["query_id"],
                       "hit": row["gold_chunk_id"] in [h["chunk_id"] for h in hits],
                       "precision": [h["initiative"] for h in hits].count(row["initiative"]) / K})
    return pd.DataFrame(zeilen)

orig, rw = bewerte("question"), bewerte("rewrite")
print("Original:", orig["hit"].mean(), orig["precision"].mean(), "| Rewrite:", rw["hit"].mean(), rw["precision"].mean())
v = orig.merge(rw, on="query_id", suffixes=("_orig", "_rw"))
print(v[v["hit_orig"] != v["hit_rw"]].to_string(index=False))
''', """
Fair vergleichen: gleiche Fragen, gleicher Gold-Chunk, gleiches K; nur **eine** Sache ändern. Bei wenigen Fragen
ändert jede einzelne den Mittelwert stark.
""")

# ================================================================ E Verbessern
rezept("Hybrid Search: Vektor + Stichwort",
       "Hybrid Search, keyword, Stichwortsuche, keyword_score, BM25, exakter Begriff, Gewichtung, alpha, kombiniert",
       "«Kombinieren Sie Vektor- und Stichwortsuche.»", '''
def keyword_score(frage, text):
    woerter = [w for w in re.findall(r"\\w+", frage.lower()) if len(w) >= 4]
    return sum(w in text.lower() for w in woerter) / len(woerter) if woerter else 0.0

frage = "Mit welchem Slogan wirbt das Komitee für AHVx13?"
ALPHA = 0.5                                              # Gewicht der Vektorsuche
h = df_ab_chunks[["chunk_id"]].copy()
h["sim"] = chunk_vectors @ embed_question(frage)
h["kw"] = df_ab_chunks["chunk_text"].apply(lambda t: keyword_score(frage, t))
h["kombiniert"] = ALPHA * h["sim"] + (1 - ALPHA) * h["kw"]
print(h.sort_values("kombiniert", ascending=False).head(5).round(3).to_string(index=False))
''', """
Vektor = Bedeutung/Synonyme; Stichwort = exakte Namen, Nummern, Abkürzungen («13.085», «AHVx13»). Gewicht an
Testfragen bestimmen.
""")

rezept("Query Expansion / HyDE: Rang des Gold-Chunks",
       "HyDE, Hypothetical Document Embeddings, Query Expansion, hypothetische Antwort, Rang, index, argsort",
       "«Vergleichen Sie die Suche mit Frage, Rewrite und HyDE-Text.»", '''
def rang_von(gold, suchtext):
    scores = chunk_vectors @ embed_question(suchtext)
    reihenfolge = [chunks[i]["chunk_id"] for i in np.argsort(-scores)]   # -scores: absteigend
    return reihenfolge.index(gold) + 1                                    # +1: Rang ab 1

for qid in ("E7", "E8"):
    r = df_ab_queries.set_index("query_id").loc[qid]
    print(qid, {v: rang_von(r["gold_chunk_id"], r[v]) for v in ("question", "rewrite", "hyde")})
''', """
HyDE: LLM schreibt eine **hypothetische Antwort**, gesucht wird mit **deren** Vektor (sie wird nie ausgegeben).
Query Expansion: Frage um verwandte Begriffe/Antwortentwurf ergänzen; Original kann zusätzlich gesucht werden.
""")

rezept("Cross-Encoder Reranking",
       "Reranking, Cross-Encoder, ce_score, second opinion, mehr Kandidaten, neu sortieren, Bi-Encoder",
       "«Sortieren Sie die Top 10 mit dem Cross-Encoder neu und vergleichen Sie hit@3.»", '''
gold = df_ab_queries.set_index("query_id")["gold_chunk_id"]
zeilen = []
for qid, g in df_ab_rerank.groupby("query_id"):
    vorher = g.sort_values("vector_rank").head(3)["chunk_id"].tolist()
    nachher = g.sort_values("ce_score", ascending=False).head(3)["chunk_id"].tolist()
    zeilen.append({"query_id": qid, "vorher": gold[qid] in vorher, "nachher": gold[qid] in nachher})
t = pd.DataFrame(zeilen)
print(t.to_string(index=False)); print("hit@3:", t["vorher"].mean(), "->", t["nachher"].mean())
''', """
Bi-Encoder (Embedding): Frage und Chunk **getrennt** eingebettet, schnell. Cross-Encoder: liest beide **zusammen**,
genauer, langsam → nur auf wenige Kandidaten. Was nicht unter den Kandidaten ist, kann nicht zurückkommen.
""")

# ================================================================ F Chat
rezept("Chat Completions: System- und User-Message",
       "messages, role, system, user, chat.completions.create, max_tokens, choices[0].message.content, DeepInfra, base_url",
       "«Bauen Sie messages und lesen Sie die Antwort.» (Original TODO 6a/6b)", '''
SYSTEM_PROMPT = """You are a careful esports analyst.
Answer only from the context in the user message.
If the context is insufficient, say: "I don't know based on the provided context."
Keep the answer concise and name the team reports you used."""

context = "\\n\\n".join(f"[{c['chunk_id']}]\\n{c['chunk_text']}" for c in [c for c in chunk_records if "midnight" in c["chunk_id"]][3:6])
question = "How did Midnight Orbit integrate their new initiator Finch?"
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},                                    # Regeln
    {"role": "user", "content": f"Context:\\n{context}\\n\\nQuestion: {question}"},   # Kontext + Frage
]
response = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)
answer = response.choices[0].message.content
print(answer)

# Original-Client (nur lesen):
#   deepinfra_client = OpenAI(api_key=os.getenv("DEEPINFRA_API_KEY"),
#                             base_url="https://api.deepinfra.com/v1/openai")
''', """
**Fehler aus TODO 6a:** `message=` statt `messages=`, `max_token=` statt `max_tokens=` (→ `TypeError`),
`choices.message` statt `choices[0].message`. DeepInfra ist OpenAI-kompatibel: gleicher Client, andere `base_url`.
""")

rezept("Folgefrage mit Verlauf und Kürzen",
       "Folgefrage, follow-up, Verlauf, append, assistant, stateless, zustandslos, multi-turn, kürzen, [:400], ...",
       "«Stellen Sie eine Folgefrage im selben Gespräch und kürzen Sie die Antwort.» (Original TODO 6c)", '''
context = "\\n\\n".join(f"[{c['chunk_id']}]\\n{c['chunk_text']}" for c in [c for c in chunk_records if "midnight" in c["chunk_id"]][3:6])
messages = [{"role": "system", "content": "Answer only from the context."},
            {"role": "user", "content": f"Context:\\n{context}\\n\\nQuestion: How did Midnight Orbit integrate Finch?"}]
answer = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages).choices[0].message.content

messages.append({"role": "assistant", "content": answer})                     # 1. eigene Antwort
messages.append({"role": "user", "content": "What exactly did the team agree to do when he called utility?"})  # 2.
r2 = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)
follow_up = r2.choices[0].message.content
final_answer = follow_up[:400] + "..." if len(follow_up) > 400 else follow_up  # "..." nur wenn gekürzt

print(len(messages), [m["role"] for m in messages])
print(final_answer)
print("Input-Tokens:", r2.usage.prompt_tokens)
''', """
API ist **zustandslos**: Verlauf bei jedem Aufruf mitschicken. Kein neues Retrieval für die Folgefrage. Mehr Runden
= mehr Input-Tokens (Kosten, Kontextfenster). **Fallen:** `messages = [...]` neu statt `append`, Rolle `user` statt
`assistant` für die Antwort.
""")

# ================================================================ G Decisions
rezept("Decision Model mit choice: Aufruf und Refusal",
       "Decisions API, choice, predicate, grounding_question, SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, confidence, probabilities, refusal, requests.post",
       "«Prüfen Sie die Antworten mit dem Decision Model.» (Original TODO 5b)", '''
grounding_question = {
    "type": "choice",
    "name": "grounding",
    "instructions": "Is the answer supported by the context? Use only the context, no outside knowledge.",
    "choices": [
        {"value": "SUPPORTED", "description": "The context states this."},
        {"value": "CONTRADICTED", "description": "The context says something different."},
        {"value": "INSUFFICIENT_EVIDENCE", "description": "The context does not say whether this is true."},
    ],
}


def ask_openai_decisions(text):
    response = fake_post(                        # im Original: requests.post
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": "Bearer test-key"},   # Original: f"Bearer {openai_api_key}"
        timeout=60,
        json={"model": "gpt-6-luna", "input": text, "questions": [grounding_question]},
        data_dir=DATA,
    )
    response.raise_for_status()
    return response.json()["answers"][0]         # Liste -> erste (einzige) Antwort


for r in df_ab_decisions.head(3).itertuples():
    ctx = df_ab_chunks.set_index("chunk_id").loc[r.context_chunk_id, "chunk_text"]
    res = ask_openai_decisions(f"Context:\\n{ctx}\\n\\nAnswer:\\n{r.answer}")
    if res["type"] == "refusal":
        print(r.answer_id, "refusal")
    else:
        print(r.answer_id, res["choice"], round(res["confidence"], 2))
''', """
`predicate` = Ja/Nein mit `probability`; `choice` = eine von festen Antworten mit `choice`, `confidence`,
`probabilities` (Summe 1). `refusal` hat keine Wahl → abfangen. Strukturiertes Urteil, **keine Wahrheit**.
""")

rezept("Modell gegen menschliche Labels: Übereinstimmung, Kreuztabelle, Konfidenz",
       "human_label, Übereinstimmung, accuracy, crosstab, Kreuztabelle, Abweichung, confidence, Schwelle 0.8, Prüfung durch Person",
       "«Wie gut stimmt das Decision Model mit den menschlichen Labels überein?»", '''
dec = df_ab_decisions[df_ab_decisions["type"] == "choice"].copy()      # Refusals weglassen
dec["gleich"] = dec["choice"] == dec["human_label"]
print("Übereinstimmung:", round(dec["gleich"].mean(), 3))
print(pd.crosstab(dec["human_label"], dec["choice"]))
print(dec.loc[~dec["gleich"], ["answer_id", "human_label", "choice", "confidence"]].to_string(index=False))
print("zur Prüfung (<0.8):", dec.loc[dec["confidence"] < 0.8, "answer_id"].tolist())
''', """
Zeilen der Kreuztabelle = Mensch (Referenz), Spalten = Modell; Diagonale = Übereinstimmung. Eine Konfidenzschwelle
fängt unsichere Fälle ab, aber nicht «sicher falsche».
""")

rezept("Evidence Log und vier Verdicts",
       "Evidence Log, Verdict, Supported, Contradicted, Unsupported, Unknowable, Werturteil, Claim, Passage",
       "«Beurteilen Sie jede Behauptung der Antwort.»", '''
texte = df_ab_chunks.set_index("chunk_id")["chunk_text"]
log = df_ab_evidence.copy()
log["passage_text"] = log["passage_id"].map(lambda p: texte[p][:120] if p else "")
log["verdict"] = ["supported", "contradicted", "unsupported", "unknowable", "Werturteil"]   # selbst vergeben
print(log[["claim_id", "claim", "passage_id", "verdict"]].to_string(index=False))
print(log["verdict"].value_counts().to_dict())
''', """
| Verdict | Bedeutung |
|---|---|
| Supported | Passage sagt das (mit Datum/Umfang) |
| Contradicted | Passage sagt das Gegenteil |
| Unsupported | folgt nicht aus der Passage (z.B. «jedes Ehepaar») |
| Unresolved/unknowable | nötige Daten fehlen (persönliche Situation) |

Werturteile («Ja ist richtig») sind keine Tatsachenbehauptungen. Eine Quellenangabe nennt eine Quelle; das Evidence
Log prüft, was sie wirklich stützt.
""")

rezept("Prompt-Vorlagen: Eval-Fragen generieren und Query Rewrite",
       "QUESTION_PROMPT, REWRITE_PROMPT, format, {text}, {question}, Eval-Fragen generieren, random.seed, Referenzdatensatz",
       "«Schreiben Sie den Prompt, der aus einem Chunk eine Frage erzeugt.» (Original TODO 2, 4a)", '''
QUESTION_PROMPT = """Schreibe genau EINE kurze Frage auf Deutsch, die der folgende Text beantwortet.
Die Person, die die Frage liest, sieht den Text nicht. Nenne darum den Namen oder das Thema
der Initiative (und das Jahr, wenn es im Text steht).
Gib nur die Frage zurück, ohne Einleitung und ohne Antwort.

Text:
{text}
"""

REWRITE_PROMPT = """Formuliere die folgende Frage in eine kurze deutsche Suchanfrage für ein Archiv
mit Abstimmungsbüchlein um. Nenne Titel oder Thema der Initiative, das Jahr, wenn bekannt,
und die wichtigsten Fachbegriffe. Gib nur die Suchanfrage zurück.

Frage: {question}
"""

# Nur den fertigen Prompt anzeigen (kein Modellaufruf):
print(QUESTION_PROMPT.format(text=chunks[0]["text"][:150]))
print(REWRITE_PROMPT.format(question="Was geschah nach der Annahme der Initiative?"))
# Original: ask_openai(QUESTION_PROMPT.format(text=chunk["text"])); random.seed(7) für dieselbe Stichprobe
''', """
Platzhalter `{text}` / `{question}` müssen zum `.format(...)` passen, sonst `KeyError`. «Nur die Frage/Suchanfrage
zurückgeben», sonst landet Erklärtext in der Suche. Der Chunk, aus dem die Frage entsteht, ist der **Gold-Chunk**.
""")

rezept("Welche Verbesserung wofür? (Übersicht)",
       "Query Rewrite, Query Expansion, HyDE, Subquestions, Query Planning, Hybrid Search, Reranking, Threshold, ANN, Graph, verbessern",
       "«Welche Massnahme verbessert das Problem X?»", '''
| Problem | Massnahme | Ebene |
|---|---|---|
| Frage unvollständig, vage, Fachwörter fehlen | Query Rewrite | Query |
| Frage enthält kaum Wörter der Dokumente | Query Expansion / HyDE | Query |
| Frage braucht mehrere Fakten/Zeitpunkte | Subquestions / Query Planning | Query |
| exakte Namen, Nummern, Abkürzungen | Hybrid Search (Vektor + Stichwort) | Retrieval |
| gleiches Thema, verschiedene Jahre/Dokumente | Metadaten-/Graph-Filter | Retrieval |
| Suche über sehr viele Vektoren zu langsam | ANN-Index (genauer gegen schneller) | Retrieval |
| richtiger Chunk weit hinten | Reranking (Cross-Encoder) | Ranking |
| themenfremde Fragen bekommen Antworten | Distance Thresholding + Verweigerung | Ranking/Prompt |
| Modell ignoriert Kontext / erfindet | Grounding-Prompt, System-Message, Evidence Log | Prompt |
''', """
Slides: verbessern bei **Query** (was suchen wir), **Retrieval** (wie), **Ranking** (welchen Treffern trauen wir),
**Prompt** (wie nutzen wir sie). Jede Verbesserung mit denselben Fragen und Massen **vorher/nachher** messen.
""", lesen=True)

# ------------------------------------------------------------- Notebook bauen
zellen = [new_markdown_cell("""# Woche 12 · Code-Rezepte: Tokens, Embeddings, Graph, Evaluation

**Zum Nachschlagen in der Prüfung.** Nur was gegenüber Woche 11 **neu** ist; Chunking, Cosine, Top-k, Kontext,
Grounding-Prompt, Verweigerungsquote und Belegprüfung stehen in `../03_W11_LLM_RAG/W11_Rezepte.ipynb` (W01–W17).

**So findest du das richtige Rezept:** Ctrl+F mit einem Wort aus der Aufgabe (z.B. `Token`, `max_seq_length`,
`pickle`, `retrieve_texts`, `Schwelle`, `networkx`, `predecessors`, `hit@k`, `Recall`, `Hybrid`, `HyDE`,
`Reranking`, `messages`, `Folgefrage`, `choice`, `crosstab`, `Verdict`). Zelle kopieren, **Namen anpassen**,
ausführen, Ergebnis auf Plausibilität prüfen.

Jedes Rezept ist für sich lauffähig (nur das Setup vorher ausführen). Daten: `Uebungen_offline/data`.
Modell- und API-Aufrufe laufen über die **Attrappen** aus `Uebungen_offline/attrappen.py`; sie haben dieselbe
Schnittstelle wie das Original:

| Hier | Im Original (`Original_ZHAW/`) |
|---|---|
| `embedding_model` (`SimEmbedder`) | `SentenceTransformer(model_name)` |
| `deepinfra_client` (`FakeChatClient`) | `OpenAI(api_key=..., base_url="https://api.deepinfra.com/v1/openai")` |
| `fake_post(..., data_dir=DATA)` | `requests.post(...)` |
| `embed_question(text)` | `embed_texts([text], "RETRIEVAL_QUERY")[0]` |
| `tokens_schaetzen(text, modell)` | `len(model.tokenizer(text)["input_ids"])` |
""")]

inhalt = "| Nr. | Rezept | Stichwörter |\n|---|---|---|\n"
for i, (t, s, *_rest) in enumerate(R, 1):
    inhalt += f"| R{i:02d} | {t} | {s} |\n"
zellen.append(new_markdown_cell("## Übersicht\n\n" + inhalt))
zellen.append(new_markdown_cell("## Setup"))
zellen.append(new_code_cell(SETUP))

for i, (t, s, aufg, code, hinweis, lesen) in enumerate(R, 1):
    kopf = f"---\n## R{i:02d} · {t}\n\n**Stichwörter:** {s}\n\n**Typische Aufgabe:** {aufg}"
    if lesen:
        kopf += "\n\n" + code
    zellen.append(new_markdown_cell(kopf))
    if not lesen:
        zellen.append(new_code_cell(code))
    if hinweis:
        zellen.append(new_markdown_cell(hinweis))

nb = new_notebook(cells=zellen)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": KERNEL}
NotebookClient(nb, timeout=300, kernel_name=KERNEL,
               resources={"metadata": {"path": str(ORDNER)}}).execute()
nb.metadata["kernelspec"]["name"] = "python3"
nbformat.write(nb, ORDNER / "W12_Rezepte.ipynb")
print(len(R), "Rezepte geschrieben")
