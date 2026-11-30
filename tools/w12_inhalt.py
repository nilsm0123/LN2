"""Inhalt der Offline-Übungen zu Woche 12 (Tokens, Embeddings, Graph, Evaluation)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbau import Inhalt  # noqa: E402

SETUP = '''
# Benötigte Bibliotheken importieren.
import json
import os
import pickle
import re
import sys
from pathlib import Path

import faiss
import networkx as nx
import numpy as np
import pandas as pd

# Datenordner bestimmen.
DATA = Path.cwd() / "data"
if not (DATA / "es_chunks.csv").exists():
    DATA = Path.cwd() / "04_W12_RAG_Eval" / "Uebungen_offline" / "data"
sys.path.insert(0, str(DATA.parent))
from attrappen import FakeChatClient, SimEmbedder, fake_post, tokens_schaetzen

META = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
ES_DIMS, AB_DIMS = META["es_dims"], META["ab_dims"]
REFUSAL = META["refusal_sentence"]

# ---------- Teil Esports (wie RAG-and-embeddings) ----------
df_es_docs = pd.read_csv(DATA / "es_documents.csv")        # 5 Berichte als Volltext
df_es_chunks = pd.read_csv(DATA / "es_chunks.csv")         # Chunks 500/75
df_es_queries = pd.read_csv(DATA / "es_queries.csv")       # Test- und Probe-Fragen
df_es_tokens = pd.read_csv(DATA / "es_tokens.csv")         # Tokenizer-Beispiele
ES_MODELS = json.loads((DATA / "es_models.json").read_text(encoding="utf-8"))

chunk_records = df_es_chunks[["source", "chunk_id", "chunk_text"]].to_dict("records")
embedding_model = SimEmbedder.esports(DATA)                # Attrappe für SentenceTransformer
deepinfra_client = FakeChatClient(DATA / "es_chat.json")   # Attrappe für den DeepInfra-Client
DEEPINFRA_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

# ---------- Teil Abstimmung (wie RAG-graphs-and-eval) ----------
with open(DATA / "ab_initiatives.json", encoding="utf-8") as f:
    initiatives = json.load(f)
df_ab_chunks = pd.read_csv(DATA / "ab_chunks.csv")         # Chunks 1000/150, 10 Initiativen
df_ab_queries = pd.read_csv(DATA / "ab_queries.csv").fillna("")
df_ab_rerank = pd.read_csv(DATA / "ab_rerank.csv")         # Cross-Encoder-Scores (simuliert)
df_ab_decisions = pd.read_csv(DATA / "ab_decisions.csv")   # Urteile des Decision Models
df_ab_evidence = pd.read_csv(DATA / "ab_evidence.csv").fillna("")

# chunks und chunk_vectors heissen wie im Original.
chunks = [{"chunk_id": r.chunk_id, "initiative": r.initiative, "text": r.chunk_text}
          for r in df_ab_chunks.itertuples()]
chunk_vectors = pd.read_csv(DATA / "ab_emb_chunks.csv")[AB_DIMS].to_numpy(dtype="float32")
_q = pd.read_csv(DATA / "ab_emb_queries.csv").merge(df_ab_queries, on="query_id")
_Q_VEKTOR = {getattr(r, r.variante): np.array([getattr(r, d) for d in AB_DIMS], dtype="float32")
             for r in _q.itertuples()}


def embed_question(text):
    """Attrappe für embed_texts([text], "RETRIEVAL_QUERY")[0]: normierter Frage-Vektor."""
    return _Q_VEKTOR[text]


def vector_search(question, allowed_chunk_ids=None, k=5):
    """Wie im Original: die k ähnlichsten Chunks, optional nur aus allowed_chunk_ids."""
    scores = chunk_vectors @ embed_question(question)
    hits = []
    for i in np.argsort(-scores):
        chunk = chunks[i]
        if allowed_chunk_ids is None or chunk["chunk_id"] in allowed_chunk_ids:
            hits.append({"chunk_id": chunk["chunk_id"], "initiative": chunk["initiative"],
                         "score": round(float(scores[i]), 3), "text": chunk["text"]})
        if len(hits) == k:
            break
    return hits


def show_hits(hits):
    for hit in hits:
        print(hit["chunk_id"], "|", hit["initiative"], "| score", hit["score"])


pd.set_option("display.width", 130)
pd.set_option("display.max_colwidth", 70)
print("Esports:", df_es_chunks.shape, "| Fragen:", df_es_queries.shape)
print("Abstimmung:", df_ab_chunks.shape, "| Vektoren:", chunk_vectors.shape, "| Fragen:", df_ab_queries.shape)
'''.strip()

# Hilfscode: wird vor den fehlerhaften Codebeispielen (Teil «faulty») ausgeführt, damit diese
# dieselben Objekte vorfinden wie im Notebook nach den vorherigen Aufgaben. Nicht im Notebook sichtbar.
HILFE = '''
_q = df_ab_queries.set_index("query_id")
chunk_embeddings = embedding_model.encode([c["chunk_text"] for c in chunk_records],
                                          normalize_embeddings=True).astype("float32")
faiss_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])
faiss_index.add(chunk_embeddings)


def retrieve_texts(query, k, index, chunks, embedder):
    v = embedder.encode([query], normalize_embeddings=True).astype("float32")
    k = min(k, index.ntotal)
    scores, indices = index.search(v, k)
    return [{"index": int(i), "source": chunks[int(i)]["source"], "chunk_id": chunks[int(i)]["chunk_id"],
             "similarity": float(s), "chunk_text": chunks[int(i)]["chunk_text"]}
            for s, i in zip(scores[0], indices[0]) if i != -1]


SYSTEM_PROMPT = "You are a careful esports analyst. Answer only from the context."


def answer_question(question, k=3):
    retrieved = retrieve_texts(question, k, faiss_index, chunk_records, embedding_model)
    context = "\\n\\n".join(f"[{item['chunk_id']}]\\n{item['chunk_text']}" for item in retrieved)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\\n{context}\\n\\nQuestion: {question}"}]
    r = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=messages)
    return r.choices[0].message.content, messages, retrieved


graph = nx.DiGraph()
for _i in initiatives:
    graph.add_node("initiative:" + _i["id"], kind="initiative", date=_i["date"])
    graph.add_edge("initiative:" + _i["id"], "date:" + _i["date"], relation="voted_on")
    for _t in _i["topics"]:
        graph.add_edge("initiative:" + _i["id"], "topic:" + _t, relation="addresses")
for _c in chunks:
    graph.add_edge("initiative:" + _c["initiative"], "chunk:" + _c["chunk_id"], relation="has_chunk")
eval_rows = df_ab_queries[df_ab_queries["typ"] == "eval"].to_dict("records")
grounding_question = {"type": "choice", "name": "grounding", "instructions": "Is the answer supported?",
                      "choices": [{"value": v, "description": v} for v in
                                  ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")]}
context = df_ab_chunks.loc[df_ab_chunks["chunk_id"] == "H2016-p4-0", "chunk_text"].iloc[0]
answers_to_check = ["Der Nationalrat lehnte die Initiative mit 107 zu 85 Stimmen ab."]
'''

I = Inhalt()

I.md("""
# Woche 12 · Tokens, Embeddings, Knowledge Graph und Evaluation: Offline-Übungen{{ZUSATZ}}

Die beiden Original-Übungen der ZHAW (`../Original_ZHAW/`) laden Modelle bzw. rufen APIs auf. **Im LNW II wird im
Notebook kein Modell aufgerufen.** Diese Übungen trainieren denselben Stoff mit denselben Quellen (Esports-Berichte
und Abstimmungsbüchlein), aber offline: Was ein Modell liefern würde, liegt als Datei vor oder kommt aus einer
**Attrappe** (`attrappen.py`), die sich wie das Original bedient.

| Stufe | Thema | Aufgaben | Entspricht im Original |
|---|---|---|---|
| 1 | Tokens und Token-Limit | 1.1–1.4 | Embeddings, Schritt 3 · Slides Teil 1 |
| 2 | Ähnlichkeitsmasse | 2.1–2.3 | Slides Teil 1 «How Vector Retrieval Compares Meaning» |
| 3 | FAISS: Index, Speichern, Retriever reparieren | 3.1–3.4 | Embeddings, Schritte 4–6 (TODO 2, 3) |
| 4 | Proben und Schwelle | 4.1–4.3 | Embeddings, Schritt 7 (TODO 4, 5) · Distance Thresholding |
| 5 | Knowledge Graph | 5.1–5.6 | Graphs, Schritte 3–5 (TODO 1) |
| 6 | Retrieval bewerten | 6.1–6.4 | Graphs, Schritte 6–8 (TODO 2–4) · Precision/Recall |
| 7 | Retrieval verbessern | 7.1–7.4 | Slides Teil 2: Hybrid Search, HyDE, Reranking |
| 8 | System-/User-Message und Folgefrage | 8.1–8.4 | Embeddings, Schritt 9 (TODO 6) |
| 9 | Decision Model und Evidence Log | 9.1–9.4 | Graphs, Schritt 9 (TODO 5) · Four verdicts |
| 10 | Fehlerjagd (Teil B) und Konzeptfragen (Teil A) | FJ1–FJ7, K1–K7 | Prüfungsformat |

★ markiert das Kernprogramm (ca. 3 Stunden). Erst selbst lösen, dann die «Kontrolle» aufklappen, erst danach ins
Lösungs-Notebook schauen. Nachschlagen: `../W12_Rezepte.ipynb` (R01–R25) und `../../03_W11_LLM_RAG/W11_Rezepte.ipynb`.
Die Aufgaben einer Stufe bauen aufeinander auf; Stufe 8 braucht `retrieve_texts` und `faiss_index` aus Stufe 3.
""")

I.md("""
## Hinweise zu den Daten

| Datei | Variable | Inhalt |
|---|---|---|
| `es_documents.csv` | `df_es_docs` | die fünf Esports-Berichte als Text (`source`, `text`) |
| `es_chunks.csv` | `df_es_chunks`, `chunk_records` | 54 Chunks, `RecursiveCharacterTextSplitter(500, 75)`, Spalten `chunk_id`, `source`, `chunk_index`, `chunk_text`, `n_chars` |
| `es_queries.csv` | `df_es_queries` | Fragen mit `typ`: `test`, die vier Proben `direct`, `paraphrase`, `german`, `out_of_scope` und für die Schwelle `positiv`/`negativ` |
| `es_tokens.csv` | `df_es_tokens` | vier Texte, tokenisiert nach dem Muster der beiden Tokenizer (`tokens` mit `|` getrennt) |
| `es_models.json` | `ES_MODELS` | Dimension, `max_seq_length` und Tokenizer der beiden Hugging-Face-Modelle |
| `ab_initiatives.json` | `initiatives` | die zehn Initiativen mit `id`, `title`, `date`, `topics`, `booklet`, `pages` (Original) |
| `ab_chunks.csv` | `df_ab_chunks`, `chunks` | 210 Chunks der Büchlein (1000/150 wie im Original), ID `Initiative-pSeite-Nummer` |
| `ab_queries.csv` | `df_ab_queries` | Fragen mit `typ` (`graph`, `eval`, `hybrid`, `negativ`), dazu `rewrite`, `hyde`, `gold_chunk_id`, `initiative` |
| `ab_rerank.csv` | `df_ab_rerank` | je Eval-Frage die Top 10 der Vektorsuche mit `similarity` und `ce_score` eines Cross-Encoders |
| `ab_decisions.csv` | `df_ab_decisions` | geprüfte Antworten mit `human_label` und dem Urteil des Decision Models (`choice`, `confidence`, `p_…`) |
| `ab_evidence.csv` | `df_ab_evidence` | Behauptungen einer Antwort mit der zitierten Passage |

**Simuliert** sind die Vektoren (Stichwortzählung über ein festes Vokabular plus vier Rest-Dimensionen, siehe
`ES_DIMS` und `AB_DIMS`), die Token-Beispiele, die «generierten» Eval-Fragen, Rewrites und HyDE-Texte, die
Cross-Encoder-Scores, die Chat-Antworten und die Urteile des Decision Models. Echt sind die Texte der Berichte und
Büchlein und die Metadaten der Initiativen. Die Rechnungen sind dieselben wie mit echten Modellen.

**Attrappen** (`attrappen.py`): `embedding_model.encode(...)` wie `SentenceTransformer`,
`deepinfra_client.chat.completions.create(...)` wie der OpenAI-Client, `fake_post(...)` wie `requests.post`, und
`tokens_schaetzen(text, modell)` als grobe Token-Schätzung. `embed_question(text)` und `vector_search(...)` stehen
im Setup, weil sie im Original vorgegeben sind.
""")
I.md("## Setup")
I.setup()

# ======================================================================= Stufe 1
I.md("---\n## Stufe 1 · Tokens und Token-Limit")

I.aufgabe("1.1", """
### Aufgabe 1.1 ★ – Tokens zählen

Embedding-Modelle sehen keine Wörter, sondern **Tokens**. `df_es_tokens` enthält vier Texte, je zerlegt von beiden
Tokenizern.

a) Erstelle eine Tabelle `tok_tabelle` mit einer Zeile pro `text_id`, einer Spalte pro Modell und der Anzahl Tokens
(`n_tokens`) als Wert. Gib sie aus.

b) Welches Modell braucht für den deutschen Satz `K2` mehr Tokens, und warum?
""", ex='''
# 1.1 a) Tokens je Text und Modell

''', sol='''
# 1.1 a) Tokens je Text und Modell: pivot_table (Zeilen, Spalten, Werte).
tok_tabelle = df_es_tokens.pivot_table(index="text_id", columns="model", values="n_tokens")
print(tok_tabelle)
print()
print(df_es_tokens.loc[df_es_tokens["text_id"] == "K2", ["model", "tokens"]].to_string(index=False))
''', ans="""
b) Das englische Modell `all-MiniLM-L6-v2` braucht für `K2` deutlich mehr Tokens. Sein Vokabular (WordPiece,
englisch) kennt deutsche Wörter wie «Vertrauen» oder «gegeben» nicht als Ganzes und zerlegt sie in viele
**Wortstücke** (`ve`, `##rt`, `##rau`, `##en`). Das mehrsprachige Modell hat deutsche Wörter im Vokabular und hält
sie ganz. Mehr Stücke heisst: Die Bedeutung muss aus Bruchstücken zusammengesetzt werden, und das Token-Limit ist
schneller erreicht.
""")

I.aufgabe("1.2", """
### Aufgabe 1.2 – Wortstücke erkennen

Die Tokenizer markieren Wortstücke unterschiedlich:

- WordPiece (`all-MiniLM-L6-v2`): Ein Stück, das an das vorherige **anschliesst**, beginnt mit `##`.
- SentencePiece (`paraphrase-multilingual-…`): Ein Stück, das ein **neues Wort beginnt**, beginnt mit `▁`.
- Sondertokens: `[CLS]`, `[SEP]`, `<s>`, `</s>`.

Schreibe `anzahl_fortsetzungen(tokens, model)`, die zählt, wie viele Tokens **Fortsetzungsstücke** eines Wortes sind
(WordPiece: beginnt mit `##`; SentencePiece: beginnt **nicht** mit `▁` und ist kein Sondertoken und kein
Satzzeichen). Wende sie auf alle Zeilen von `df_es_tokens` an (neue Spalte `fortsetzungen`).
""", ex='''
# 1.2 Fortsetzungsstücke zählen
SONDER = {"[CLS]", "[SEP]", "<s>", "</s>"}


def anzahl_fortsetzungen(tokens, model):
    ...


tok = df_es_tokens.copy()
# tok["fortsetzungen"] = ...
''', sol='''
# 1.2 Fortsetzungsstücke zählen
SONDER = {"[CLS]", "[SEP]", "<s>", "</s>"}


def anzahl_fortsetzungen(tokens, model):
    liste = tokens.split("|")
    if "MiniLM-L6" in model:                       # WordPiece
        return sum(t.startswith("##") for t in liste)
    # SentencePiece: kein ▁ am Anfang, kein Sondertoken, kein Satzzeichen
    return sum(not t.startswith("▁") and t not in SONDER and t.isalnum() for t in liste)


tok = df_es_tokens.copy()
tok["fortsetzungen"] = tok.apply(lambda r: anzahl_fortsetzungen(r["tokens"], r["model"]), axis=1)
print(tok.pivot_table(index="text_id", columns="model", values="fortsetzungen"))
''', ans="""
Beim englischen Modell hat nur der deutsche Satz `K2` und das deutsche Wort `K3` («Heiratsstrafe») viele
Fortsetzungsstücke. Das mehrsprachige Modell zerlegt dafür manche englische Namen («Mid|night», «Fin|ch»). **Folge
für RAG (Folie «Same word ≠ same tokens»):** Dasselbe Wort kann je nach Tokenizer anders zerlegt werden, und das
beeinflusst den Vektor und damit das Retrieval.
""")

I.aufgabe("1.3", """
### Aufgabe 1.3 ★ – Token-Limit und Chunk-Grösse

Jedes Embedding-Modell liest höchstens `max_seq_length` Tokens (`ES_MODELS`). Was darüber liegt, wird beim
Einbetten **abgeschnitten** (*truncation*), ohne Fehlermeldung.

a) Gib für beide Modelle `max_seq_length` aus.

b) Schätze mit `tokens_schaetzen(text, "multilingual")` die Tokens jedes Chunks in `df_es_chunks` (500/75) und
berechne den **Anteil** der Chunks über 128 Tokens.

c) Zerlege die Berichte (`df_es_docs`) neu mit `chunk_size=800`, `chunk_overlap=150` und berechne denselben Anteil.

d) Was folgt daraus für TODO 1 der Original-Übung?
""", ex='''
# 1.3 a) Limits der Modelle

# 1.3 b) Chunks 500/75

# 1.3 c) Chunks 800/150
from langchain_text_splitters import RecursiveCharacterTextSplitter
''', sol='''
# 1.3 a) Limits der Modelle
for m in ES_MODELS:
    print(m["model"], "| max_seq_length:", m["max_seq_length"], "| Dimension:", m["dimension"])

# 1.3 b) Chunks 500/75
LIMIT = 128
tok_500 = df_es_chunks["chunk_text"].apply(lambda t: tokens_schaetzen(t, "multilingual"))
print("\\n500/75:  Chunks", len(tok_500), "| max Tokens", tok_500.max(),
      "| Anteil über 128:", round((tok_500 > LIMIT).mean(), 2))

# 1.3 c) Chunks 800/150
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter_800 = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
texte_800 = [c for t in df_es_docs["text"] for c in splitter_800.split_text(t)]
tok_800 = pd.Series([tokens_schaetzen(t, "multilingual") for t in texte_800])
print("800/150: Chunks", len(tok_800), "| max Tokens", tok_800.max(),
      "| Anteil über 128:", round((tok_800 > LIMIT).mean(), 2))
''', ans="""
d) Mit 800 Zeichen liegen fast alle Chunks über dem Limit von 128 Tokens des mehrsprachigen Modells: Ihr Ende wird
beim Einbetten **abgeschnitten** und ist danach **nicht mehr auffindbar**, obwohl es im Chunk steht und später auch
im Prompt landet. `chunk_size` zählt **Zeichen**, das Modell zählt **Tokens**; beides muss man zusammen denken. Für
das mehrsprachige Modell sind kleinere Chunks (hier 500) nötig; mit dem englischen Modell (256 Tokens) gingen auch
800 Zeichen. Die Zahlen hier sind geschätzt, in der Original-Übung zählt man mit `model.tokenizer(text)`.
""")

I.aufgabe("1.4", """
### Aufgabe 1.4 – One-Hot statt Embedding

Folie «Old Approach: No Notion of Similarity»: Jedes Wort bekommt einen Vektor mit genau einer 1.

a) Schreibe `one_hot(wort, vokabular)` und bilde die Vektoren für «ehe» und «heirat» mit
`vokabular = ["ehe", "familie", "heirat", "rente", "steuer"]`.

b) Berechne ihre Cosine-Similarity. Was bedeutet das Ergebnis für die Suche nach «Heiratsstrafe», wenn im Text
«Benachteiligung von Ehepaaren» steht?
""", ex='''
# 1.4 One-Hot
vokabular = ["ehe", "familie", "heirat", "rente", "steuer"]

''', sol='''
# 1.4 One-Hot
vokabular = ["ehe", "familie", "heirat", "rente", "steuer"]


def one_hot(wort, vokabular):
    return np.array([1.0 if w == wort else 0.0 for w in vokabular])


ehe, heirat = one_hot("ehe", vokabular), one_hot("heirat", vokabular)
cos = ehe @ heirat / (np.linalg.norm(ehe) * np.linalg.norm(heirat))
print("ehe:   ", ehe)
print("heirat:", heirat)
print("Cosine:", cos)
''', ans="""
b) Die Cosine-Similarity ist **0**: Zwei One-Hot-Vektoren verschiedener Wörter stehen immer senkrecht aufeinander.
One-Hot kennt **keine Ähnlichkeit**, nur «gleiches Wort» oder «anderes Wort». Eine Suche nach «Heiratsstrafe»
fände «Benachteiligung von Ehepaaren» nicht (wie eine **Stichwortsuche**). **Embeddings** lernen die Bedeutung aus
dem **Kontext**, in dem Wörter vorkommen (Folie «Meaning Comes From Context»): Wörter in ähnlichen Kontexten
bekommen ähnliche Vektoren.
""")

# ======================================================================= Stufe 2
I.md("---\n## Stufe 2 · Ähnlichkeitsmasse")

I.aufgabe("2.1", """
### Aufgabe 2.1 ★ – Cosine, Euklid, Manhattan

Beispiel aus den Slides: `query = [50, 10]`, `answer = [48, 12]`, `wrong = [12, 48]`.

Berechne für `answer` und `wrong` je die **Cosine-Similarity**, die **euklidische Distanz** (L2) und die
**Manhattan-Distanz** (L1) zur Query und gib sie als Tabelle aus. Welcher Kandidat ist bei allen drei Massen näher?
Achtung: Bei der Similarity ist **grösser** besser, bei den Distanzen **kleiner**.
""", ex='''
# 2.1 Drei Masse
query = np.array([50, 10])
answer = np.array([48, 12])
wrong = np.array([12, 48])

''', sol='''
# 2.1 Drei Masse
query = np.array([50, 10])
answer = np.array([48, 12])
wrong = np.array([12, 48])


def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


zeilen = []
for name, v in [("answer", answer), ("wrong", wrong)]:
    zeilen.append({"kandidat": name,
                   "cosine": round(cosine(query, v), 4),
                   "euklid_L2": round(np.linalg.norm(query - v), 2),
                   "manhattan_L1": int(np.abs(query - v).sum())})
print(pd.DataFrame(zeilen).to_string(index=False))
''', ans="""
`answer` ist bei allen drei Massen näher: höhere Cosine-Similarity, kleinere L2- und L1-Distanz. Cosine misst den
**Winkel** (Richtung), L2 die **Luftlinie**, L1 die Summe der Abstände je Achse («Häuserblocks»).
""")

I.aufgabe("2.2", """
### Aufgabe 2.2 ★ – Wann Winkel und Distanz verschieden urteilen

Ein weiterer Kandidat `kurz = [5, 1]` zeigt in **genau dieselbe Richtung** wie die Query, ist aber zehnmal kürzer.

a) Berechne Cosine-Similarity und L2-Distanz von `kurz` zur Query und vergleiche mit `answer` aus 2.1.

b) Normiere `query`, `answer` und `kurz` auf Länge 1 und berechne die L2-Distanzen erneut. Was fällt auf?
""", ex='''
# 2.2 a)
kurz = np.array([5, 1])

# 2.2 b) normieren
''', sol='''
# 2.2 a)
kurz = np.array([5, 1])
print("kurz:   cosine", round(cosine(query, kurz), 4), "| L2", round(np.linalg.norm(query - kurz), 2))
print("answer: cosine", round(cosine(query, answer), 4), "| L2", round(np.linalg.norm(query - answer), 2))

# 2.2 b) normieren: durch die eigene Länge teilen
def normiert(v):
    return v / np.linalg.norm(v)


qn, an, kn = normiert(query), normiert(answer), normiert(kurz)
print("\\nnormiert: L2 kurz", round(np.linalg.norm(qn - kn), 4), "| L2 answer", round(np.linalg.norm(qn - an), 4))
print("normiert: Skalarprodukt answer", round(qn @ an, 4), "= cosine", round(cosine(query, answer), 4))
''', ans="""
a) Nach Cosine ist `kurz` **perfekt** ähnlich (1.0), nach L2 aber **weit weg**, weil die Länge mitzählt. Die Masse
können also verschieden urteilen, wenn Vektoren unterschiedlich lang sind.

b) Nach dem Normieren hat `kurz` die L2-Distanz 0, und das Skalarprodukt ist gleich der Cosine-Similarity. Für
**normierte** Vektoren gilt: L2² = 2 − 2·cos. Darum liefern L2 und Cosine dann **dieselbe Reihenfolge**. Das ist der
Grund, warum man vor `IndexFlatIP` normiert (W11) bzw. `normalize_embeddings=True` setzt.
""")

I.aufgabe("2.3", """
### Aufgabe 2.3 – Rohe und normierte Vektoren der Attrappe

`embedding_model.encode(...)` liefert wie `SentenceTransformer` **rohe** Vektoren, ausser man setzt
`normalize_embeddings=True`.

Bette die Testfrage `T1` und die ersten drei Chunks einmal roh und einmal normiert ein und berechne jeweils das
Skalarprodukt Frage · Chunk. Woran erkennst du die rohe Variante sofort?
""", ex='''
# 2.3 roh vs. normiert
frage_T1 = df_es_queries.loc[df_es_queries["query_id"] == "T1", "query"].iloc[0]
texte_3 = df_es_chunks["chunk_text"].head(3).tolist()

''', sol='''
# 2.3 roh vs. normiert
frage_T1 = df_es_queries.loc[df_es_queries["query_id"] == "T1", "query"].iloc[0]
texte_3 = df_es_chunks["chunk_text"].head(3).tolist()

roh_q = embedding_model.encode(frage_T1)
roh_c = embedding_model.encode(texte_3)
norm_q = embedding_model.encode(frage_T1, normalize_embeddings=True)
norm_c = embedding_model.encode(texte_3, normalize_embeddings=True)

print("Längen roh:     ", np.linalg.norm(roh_c, axis=1).round(2))
print("Skalarprodukt roh:     ", (roh_c @ roh_q).round(3))
print("Skalarprodukt normiert:", (norm_c @ norm_q).round(3))
''', ans="""
Die rohen Skalarprodukte liegen **über 1**. Eine Cosine-Similarity liegt immer zwischen −1 und 1; ein Wert über 1
zeigt sofort, dass nicht normiert wurde. Dazu ändert sich die **Reihenfolge**: Ohne Normierung gewinnen lange
Chunks mit vielen Fachwörtern, auch wenn ihre Richtung schlechter passt.
""")

# ======================================================================= Stufe 3
I.md("---\n## Stufe 3 · FAISS: Index bauen, speichern, Retriever reparieren")

I.aufgabe("3.1", """
### Aufgabe 3.1 ★ – Index bauen (Original Schritt 4)

a) Bette alle Chunk-Texte aus `chunk_records` mit `embedding_model` ein: als NumPy-Array, **normiert**, Datentyp
`float32`. Nenne das Ergebnis `chunk_embeddings` und gib Shape und Länge des ersten Vektors aus.

b) Baue einen `faiss.IndexFlatIP` und füge die Vektoren hinzu (`faiss_index`). Gib `ntotal` aus.
""", ex='''
# 3.1 a) Embeddings

# 3.1 b) FAISS-Index
''', sol='''
# 3.1 a) Embeddings
chunk_texts = [item["chunk_text"] for item in chunk_records]
chunk_embeddings = embedding_model.encode(
    chunk_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
).astype("float32")
print("Chunk embeddings shape:", chunk_embeddings.shape)
print("Norm of the first vector:", round(float(np.linalg.norm(chunk_embeddings[0])), 4))

# 3.1 b) FAISS-Index: Dimension = Anzahl Spalten = shape[1]
faiss_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])
faiss_index.add(chunk_embeddings)
print("Vectors in FAISS:", faiss_index.ntotal)
''', ans="""
Shape = (Anzahl Chunks, Dimensionen). Die Länge 1.0 bestätigt die Normierung; erst dann ist das **Inner Product**
im `IndexFlatIP` gleich der Cosine-Similarity. `ntotal` muss gleich der Anzahl Chunks sein.
""")

I.aufgabe("3.2", """
### Aufgabe 3.2 ★ – Index und Chunks speichern und laden (Original Schritt 5)

a) Speichere `faiss_index` im Ordner `faiss_uebung` als `esports.index` und `chunk_records` mit `pickle` als
`chunk_records.pkl`.

b) Lade beides wieder (`loaded_index`, `loaded_chunk_records`) und prüfe, ob Anzahl Vektoren und Anzahl Chunks
übereinstimmen.

c) Warum genügt es nicht, nur den Index zu speichern?
""", ex='''
# 3.2 a) speichern
os.makedirs("faiss_uebung", exist_ok=True)

# 3.2 b) laden und prüfen
''', sol='''
# 3.2 a) speichern
os.makedirs("faiss_uebung", exist_ok=True)
faiss.write_index(faiss_index, "faiss_uebung/esports.index")
with open("faiss_uebung/chunk_records.pkl", "wb") as f:       # "wb" = binär schreiben
    pickle.dump(chunk_records, f)

# 3.2 b) laden und prüfen
loaded_index = faiss.read_index("faiss_uebung/esports.index")
with open("faiss_uebung/chunk_records.pkl", "rb") as f:       # "rb" = binär lesen
    loaded_chunk_records = pickle.load(f)

print("Vectors in loaded index:", loaded_index.ntotal)
print("Loaded chunk records:", len(loaded_chunk_records))
print("Index and chunks match:", loaded_index.ntotal == len(loaded_chunk_records))
''', ans="""
c) FAISS speichert **nur Vektoren** und gibt bei der Suche nur **Positionen** (`indices`) zurück. Text, Quelle und
`chunk_id` stehen in `chunk_records`, und zwar in **derselben Reihenfolge** wie die Vektoren. Ohne diese Liste weiss
man nach einem Neustart nicht mehr, welcher Text zu Position 17 gehört. Darum beides speichern und vergleichen
(`ntotal == len(...)`). Nutzen: Nach einem Kernel-Absturz muss nicht alles neu eingebettet werden.
""")

I.aufgabe("3.3", """
### Aufgabe 3.3 ★ – Retriever reparieren (Original TODO 3)

Die Funktion soll eine Frage einbetten, den Index durchsuchen und die Top-k-Chunks mit Similarity zurückgeben. Sie
enthält **vier Fehler**:

{{F}}

Prüffragen aus dem Original: Welche Shape erwartet `index.search`? Wird die Frage gleich vorbereitet wie die
Chunks? Was enthalten `scores` und `indices` bei einer einzigen Frage? Was liefert FAISS, wenn man mehr Treffer
verlangt, als der Index enthält?

Schreibe die korrigierte Funktion und teste sie mit der Testfrage `T1` und `k=3`.
""", faulty={"F": '''
def retrieve_texts(query, k, index, chunks, embedder):
    query_vector = embedder.encode(query)
    scores, indices = index.search(query_vector, k)

    results = []
    for score, idx in zip(scores, indices):
        item = chunks[idx]
        results.append({"index": idx, "source": item["source"], "chunk_id": item["chunk_id"],
                        "similarity": score, "chunk_text": item["chunk_text"]})
    return results


print(retrieve_texts("How did Iron Tide recover after bad starts?", 3, faiss_index, chunk_records, embedding_model))
'''}, ex='''
# 3.3 korrigierter Retriever
def retrieve_texts(query, k, index, chunks, embedder):
    ...


test_query = "How did Iron Tide recover after bad starts?"
''', sol='''
# 3.3 korrigierter Retriever
def retrieve_texts(query, k, index, chunks, embedder):
    # 1+2: Liste übergeben -> Shape (1, d); gleich normiert wie die Chunks; float32 für FAISS
    query_vector = embedder.encode([query], convert_to_numpy=True,
                                   normalize_embeddings=True).astype("float32")
    # 4: nie mehr Treffer verlangen, als Vektoren im Index sind
    k = min(k, index.ntotal)
    scores, indices = index.search(query_vector, k)

    results = []
    # 3: eine Zeile pro Frage -> [0]
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:                       # Sicherheitsnetz: -1 heisst «kein Treffer»
            continue
        item = chunks[int(idx)]
        results.append({"index": int(idx), "source": item["source"], "chunk_id": item["chunk_id"],
                        "similarity": float(score), "chunk_text": item["chunk_text"]})
    return results


test_query = "How did Iron Tide recover after bad starts?"
for item in retrieve_texts(test_query, 3, faiss_index, chunk_records, embedding_model):
    print(f"- {item['chunk_id']} | similarity={item['similarity']:.3f}")
''', ans="""
| Fehler | Korrektur | Ohne Korrektur |
|---|---|---|
| `encode(query)` liefert Shape `(d,)` | `encode([query])` → `(1, d)` | Absturz in `index.search` |
| Frage nicht normiert | `normalize_embeddings=True` (wie bei den Chunks) | **still**: Werte > 1, falsche Reihenfolge |
| `zip(scores, indices)` läuft über Zeilen | `zip(scores[0], indices[0])` | Absturz bzw. Arrays statt Zahlen |
| `k` grösser als `ntotal` | `k = min(k, index.ntotal)` bzw. `if idx == -1: continue` | **still**: `chunks[-1]` (letzter Chunk) erscheint mehrfach |
""")

I.aufgabe("3.4", """
### Aufgabe 3.4 – Der Randfall k > ntotal

a) Frage den Index **direkt** (`faiss_index.search`) mit dem normierten Vektor von `T1` und `k = ntotal + 5` ab und
gib die letzten acht Einträge von `indices[0]` aus.

b) Was würde der fehlerhafte Retriever aus 3.3 mit diesen Einträgen machen? Prüfe danach, dass dein korrigierter
Retriever genau `ntotal` Treffer liefert.
""", ex='''
# 3.4 a)

# 3.4 b)
''', sol='''
# 3.4 a)
q_T1 = embedding_model.encode([test_query], normalize_embeddings=True).astype("float32")
scores_roh, indices_roh = faiss_index.search(q_T1, faiss_index.ntotal + 5)
print("letzte 8 indices:", indices_roh[0][-8:])
print("letzte 8 scores: ", [f"{x:.3g}" for x in scores_roh[0][-8:]])

# 3.4 b)
alle = retrieve_texts(test_query, faiss_index.ntotal + 5, faiss_index, chunk_records, embedding_model)
print("\\nverlangt:", faiss_index.ntotal + 5, "| geliefert:", len(alle), "| im Index:", faiss_index.ntotal)
print("Edge case handled:", len(alle) == faiss_index.ntotal)
''', ans="""
b) FAISS füllt fehlende Plätze mit dem Index **−1** (und einem extremen Score). In Python ist `chunks[-1]` aber
gültig: der **letzte** Chunk. Der fehlerhafte Retriever würde ihn also fünfmal als Treffer ausgeben, ohne Fehler.
Das ist ein **stiller Fehler**.
""")

# ======================================================================= Stufe 4
I.md("---\n## Stufe 4 · Proben und Schwelle")

I.aufgabe("4.1", """
### Aufgabe 4.1 ★ – Vier Proben (Original TODO 4)

Die vier Proben stehen in `df_es_queries` (`typ` = `direct`, `paraphrase`, `german`, `out_of_scope`).

Erstelle mit `retrieve_texts` (k=3) eine Tabelle `proben` mit je einer Zeile pro Probe: `typ`, `query`,
`top_chunk` (chunk_id des besten Treffers), `top_similarity`. Beantworte danach: Ist der beste Treffer jeweils
relevant? Heisst eine tiefere Similarity zuverlässig «nicht relevant»?
""", ex='''
# 4.1 Proben
TOP_K = 3
probe_typen = ["direct", "paraphrase", "german", "out_of_scope"]

''', sol='''
# 4.1 Proben
TOP_K = 3
probe_typen = ["direct", "paraphrase", "german", "out_of_scope"]

zeilen = []
for _, r in df_es_queries[df_es_queries["typ"].isin(probe_typen)].iterrows():
    treffer = retrieve_texts(r["query"], TOP_K, faiss_index, chunk_records, embedding_model)
    zeilen.append({"typ": r["typ"], "query": r["query"],
                   "top_chunk": treffer[0]["chunk_id"].replace("esports_overview_", ""),
                   "top_similarity": round(treffer[0]["similarity"], 3)})
proben = pd.DataFrame(zeilen)
print(proben.to_string(index=False))
''', ans="""
- `direct` findet Neon Assembly, `german` findet einen Bericht zur Kommunikation (dank des simulierten
  **mehrsprachigen** Modells), aber nicht den von Midnight Orbit: Der Teamname zieht weniger als das Thema.
- `paraphrase` hat **keinen** Teamnamen und kein Fachwort und erreicht nur eine tiefe Similarity.
- `out_of_scope` liefert trotzdem drei Treffer (**die Suche verweigert nie**), mit einer Similarity in derselben
  Grössenordnung wie die echte, aber umschriebene Frage.

Eine tiefere Similarity heisst also **nicht zuverlässig** «nicht relevant», und eine höhere nicht «beantwortet die
Frage» (**Similarity is not relevance**). Man merkt es nur durch **Lesen** der Treffer.
""")

I.aufgabe("4.2", """
### Aufgabe 4.2 ★ – Distance Thresholding

Folie «Distance Thresholding»: Statt immer Top-k zu nehmen, legt man eine **Mindest-Similarity** fest. Gefunden
wird sie mit **bekannten** positiven Fragen (die Berichte beantworten sie) und negativen Fragen (themenfremd).

a) Berechne für alle Fragen mit `typ` `positiv` oder `negativ` die beste Similarity (`retrieve_texts`, k=1).

b) Setze `SCHWELLE` in die Mitte zwischen der **höchsten negativen** und der **tiefsten positiven** besten
Similarity. Trennt sie die beiden Gruppen sauber?

c) Wende die Schwelle auf die vier Proben aus 4.1 an: Welche würden abgewiesen? Ist das jeweils richtig?
""", ex='''
# 4.2 a)

# 4.2 b)

# 4.2 c)
''', sol='''
# 4.2 a)
kal = df_es_queries[df_es_queries["typ"].isin(["positiv", "negativ"])].copy()
kal["best_sim"] = [retrieve_texts(q, 1, faiss_index, chunk_records, embedding_model)[0]["similarity"]
                   for q in kal["query"]]
print(kal[["query_id", "typ", "best_sim"]].round(3).to_string(index=False))

# 4.2 b)
max_neg = kal.loc[kal["typ"] == "negativ", "best_sim"].max()
min_pos = kal.loc[kal["typ"] == "positiv", "best_sim"].min()
SCHWELLE = round((max_neg + min_pos) / 2, 3)
print("\\nhöchste negative:", round(max_neg, 3), "| tiefste positive:", round(min_pos, 3), "| SCHWELLE:", SCHWELLE)
print("saubere Trennung:", max_neg < min_pos)

# 4.2 c)
proben["abgewiesen"] = proben["top_similarity"] < SCHWELLE
print(proben[["typ", "top_similarity", "abgewiesen"]].to_string(index=False))
''', ans="""
b) Ja, mit diesen wenigen Beispielen liegt eine Lücke zwischen den Gruppen; die Schwelle ist ein **Erfahrungswert**
für genau dieses Modell und diese Daten (bei einem anderen Modell neu bestimmen).

c) `out_of_scope` wird zu Recht abgewiesen. Aber auch `paraphrase` **und sogar `direct`** werden abgewiesen, obwohl
die Berichte sie beantworten: **Fehlalarme**. Die Schwelle wurde an nur sieben Fragen bestimmt und passt nicht auf
anders formulierte Fragen. Eine Schwelle tauscht verpasste Antworten gegen weniger falsche Antworten; man braucht
mehr Kalibrierfragen (auch umschriebene) und kombiniert sie mit Top-k und dem Verweigerungssatz im Prompt (Folie:
«Threshold can be used exclusively or combined with top k retrieval»).
""")

I.aufgabe("4.3", """
### Aufgabe 4.3 – UMAP-Plot deuten (Original TODO 5, nur Text)

Im Original projiziert UMAP die 384-dimensionalen Vektoren auf 2D; die Frage ist ein rotes X, die Treffer sind grün
umrandet. Bei der `out_of_scope`-Probe liegt das X mitten in den Chunks von Phantom Signal.

Was zeigt der Plot, und was zeigt er **nicht**? (2 Sätze)
""", ans="""
Der Plot zeigt, dass die Frage **in der Nähe** der Phantom-Signal-Chunks landet, weil der Teamname und das
Esports-Vokabular den Vektor dorthin ziehen. Er zeigt **nicht**, ob einer dieser Chunks die Frage beantwortet (kein
Preisgeld), und die Abstände sind verzerrt: Von 384 auf 2 Dimensionen geht Information verloren, **nahe im Bild ist
nicht dasselbe wie relevant**.
""")

# ======================================================================= Stufe 5
I.md("---\n## Stufe 5 · Knowledge Graph")

I.aufgabe("5.1", """
### Aufgabe 5.1 ★ – Graph aus den Metadaten bauen (Original Schritt 3)

Baue einen gerichteten Graphen `graph = nx.DiGraph()` mit vier Knotenarten und drei Kantenarten:

| Knoten | Name | Attribut |
|---|---|---|
| Initiative | `"initiative:" + id` | `kind="initiative"`, `date=...` |
| Thema | `"topic:" + thema` | `kind="topic"` |
| Datum | `"date:" + datum` | `kind="date"` |
| Chunk | `"chunk:" + chunk_id` | `kind="chunk"` |

Kanten: Initiative → Datum (`relation="voted_on"`), Initiative → Thema (`"addresses"`), Initiative → Chunk
(`"has_chunk"`). Quellen: `initiatives` und `chunks`. Gib die Anzahl Knoten und Kanten aus.
""", ex='''
# 5.1 Graph bauen
graph = nx.DiGraph()

''', sol='''
# 5.1 Graph bauen
graph = nx.DiGraph()

for initiative in initiatives:
    initiative_node = "initiative:" + initiative["id"]
    date_node = "date:" + initiative["date"]
    graph.add_node(initiative_node, kind="initiative", date=initiative["date"])
    graph.add_node(date_node, kind="date")
    graph.add_edge(initiative_node, date_node, relation="voted_on")
    for topic in initiative["topics"]:
        topic_node = "topic:" + topic
        graph.add_node(topic_node, kind="topic")
        graph.add_edge(initiative_node, topic_node, relation="addresses")

for chunk in chunks:
    chunk_node = "chunk:" + chunk["chunk_id"]
    graph.add_node(chunk_node, kind="chunk")
    graph.add_edge("initiative:" + chunk["initiative"], chunk_node, relation="has_chunk")

print("Nodes:", graph.number_of_nodes())
print("Edges:", graph.number_of_edges())
print(pd.Series([d["kind"] for _, d in graph.nodes(data=True)]).value_counts().to_string())
''', ans="""
Kontrolle: 10 Initiativen + Themen + 4 Abstimmungstage + 210 Chunks. Die Kanten kommen **direkt aus den
Metadaten**, kein Sprachmodell ist beteiligt; darum sind sie exakt und nachprüfbar. Ein Thema- oder Datumsknoten
wird von allen Initiativen **geteilt**, die es haben (`add_node` legt einen vorhandenen Knoten nicht doppelt an).
""")

I.aufgabe("5.2", """
### Aufgabe 5.2 ★ – Kanten folgen

Die Kanten zeigen von der Initiative weg. `graph.successors(knoten)` folgt ihnen **vorwärts**,
`graph.predecessors(knoten)` **rückwärts**.

a) Welche Initiativen wurden am 9. Juni 2024 abgestimmt?

b) Welche Initiativen haben das Thema `steuern`?

c) Welche Themen hat `H2016`? (nur Themenknoten)

d) Wie viele Chunks hat `C2026`?
""", ex='''
# 5.2 a)

# 5.2 b)

# 5.2 c)

# 5.2 d)
''', sol='''
# 5.2 a) rückwärts vom Datum zu den Initiativen
print("a)", list(graph.predecessors("date:2024-06-09")))
# 5.2 b) rückwärts vom Thema
print("b)", list(graph.predecessors("topic:steuern")))
# 5.2 c) vorwärts von der Initiative, nur Themen
print("c)", [n for n in graph.successors("initiative:H2016") if graph.nodes[n]["kind"] == "topic"])
# 5.2 d) vorwärts, nur Chunks
print("d)", sum(1 for n in graph.successors("initiative:C2026") if n.startswith("chunk:")))
''', ans="""
Merkregel: **Kanten zeigen von der Initiative weg.** Wer vom Thema oder Datum aus sucht, geht rückwärts
(`predecessors`), wer von der Initiative aus sucht, vorwärts (`successors`). Mit der falschen Richtung kommt eine
**leere Liste** zurück, ohne Fehlermeldung.
""")

I.aufgabe("5.3", """
### Aufgabe 5.3 ★ – Graph-Filter plus Vektorsuche (Original TODO 1a)

a) Schreibe `graph_candidates(topic, date_from="1900-01-01", date_to="2100-12-31")`: vom Themenknoten rückwärts zu
den Initiativen, nur solche mit Datum im Bereich behalten, dann vorwärts zu ihren Chunks; zurückgegeben wird eine
Liste von `chunk_id` (ohne `"chunk:"`).

b) Frage `G1`: Suche zuerst **ohne** Filter (k=6), dann nur innerhalb der Chunks zum Thema `gesundheit` (k=6). Gib
beide Trefferlisten mit `show_hits` aus.
""", ex='''
# 5.3 a)
def graph_candidates(topic, date_from="1900-01-01", date_to="2100-12-31"):
    ...


# 5.3 b)
question = df_ab_queries.loc[df_ab_queries["query_id"] == "G1", "question"].iloc[0]
''', sol='''
# 5.3 a)
def graph_candidates(topic, date_from="1900-01-01", date_to="2100-12-31"):
    chunk_ids = []
    for initiative_node in graph.predecessors("topic:" + topic):
        vote_date = graph.nodes[initiative_node]["date"]
        if date_from <= vote_date <= date_to:          # JJJJ-MM-TT: Textvergleich = Zeitvergleich
            for node in graph.successors(initiative_node):
                if node.startswith("chunk:"):
                    chunk_ids.append(node.replace("chunk:", ""))
    return chunk_ids


# 5.3 b)
question = df_ab_queries.loc[df_ab_queries["query_id"] == "G1", "question"].iloc[0]
print(question)
print("\\nOhne Graph:")
plain_hits = vector_search(question, k=6)
show_hits(plain_hits)

allowed_ids = graph_candidates("gesundheit")
graph_hits = vector_search(question, allowed_chunk_ids=allowed_ids, k=6)
print("\\nMit Graph, erlaubte Chunks:", len(allowed_ids))
show_hits(graph_hits)
''', ans="""
Ohne Graph stammen mehrere Treffer aus 2016 (`D2016`, `S2016`): Ihre Abstimmungsseiten nennen Nationalrat,
Ständerat und Stimmen, genau wie die Frage. Ähnlich im **Wortlaut**, aber nicht im **Thema**. Mit dem Graphen kommen
nur noch die vier Gesundheits-Initiativen in Frage. Reihenfolge: **zuerst exakter Filter auf Metadaten, dann
Vektorsuche innerhalb der Kandidaten.**
""")

I.aufgabe("5.4", """
### Aufgabe 5.4 ★ – Gleiches Thema, anderes Jahr (Original TODO 1b)

Frage `G2` fragt nach 2016. Das Thema `steuern` haben aber `H2016` **und** `C2026`.

a) Suche ohne Filter (k=6) und zähle, wie viele Treffer aus welcher Initiative stammen.

b) Suche nur in den Chunks zum Thema `steuern` mit Abstimmung zwischen `2016-01-01` und `2016-12-31`.

c) Warum funktioniert der Vergleich `date_from <= vote_date <= date_to` mit Text?
""", ex='''
# 5.4 a)
question_2016 = df_ab_queries.loc[df_ab_queries["query_id"] == "G2", "question"].iloc[0]

# 5.4 b)
''', sol='''
# 5.4 a)
question_2016 = df_ab_queries.loc[df_ab_queries["query_id"] == "G2", "question"].iloc[0]
plain_hits_2016 = vector_search(question_2016, k=6)
print("Ohne Graph:", pd.Series([h["initiative"] for h in plain_hits_2016]).value_counts().to_dict())

# 5.4 b)
allowed_ids_2016 = graph_candidates("steuern", "2016-01-01", "2016-12-31")
graph_hits_2016 = vector_search(question_2016, allowed_chunk_ids=allowed_ids_2016, k=6)
print("Mit Graph: ", pd.Series([h["initiative"] for h in graph_hits_2016]).value_counts().to_dict())
show_hits(graph_hits_2016)
''', ans="""
a) Die Treffer mischen 2016 und 2026. Embeddings kennen keine Zeit; «2016» ist nur ein Token, und beide Initiativen
behandeln die Besteuerung von Ehepaaren. Eine Antwort daraus könnte die Haltung von 2026 als die von 2016 ausgeben
(Folie: *Same topic. Different dates. Both statements can be historically correct.*).

c) Text wird Zeichen für Zeichen verglichen. Im Format **`JJJJ-MM-TT`** steht das Grösste (Jahr) vorne, darum ist
die alphabetische Reihenfolge gleich der zeitlichen. Mit `28.02.2016` wäre `"28.02.2016" > "09.06.2024"`: falsch.
""")

I.aufgabe("5.5", """
### Aufgabe 5.5 – Derselbe Filter ohne networkx

Falls an der Prüfung `networkx` fehlt: Derselbe Filter geht mit pandas. Bilde aus `initiatives` einen DataFrame,
zerlege die Themenliste mit `.explode("topics")` in eine Zeile pro Thema, filtere Thema `steuern` und Jahr 2016 und
hole dann aus `df_ab_chunks` die passenden `chunk_id`. Prüfe, dass dasselbe herauskommt wie in 5.4.
""", ex='''
# 5.5 Filter mit pandas
''', sol='''
# 5.5 Filter mit pandas
df_ini = pd.DataFrame(initiatives).explode("topics")
auswahl = df_ini[(df_ini["topics"] == "steuern") & df_ini["date"].between("2016-01-01", "2016-12-31")]
ids_pandas = df_ab_chunks.loc[df_ab_chunks["initiative"].isin(auswahl["id"]), "chunk_id"].tolist()
print("Initiativen:", auswahl["id"].tolist(), "| Chunks:", len(ids_pandas))
print("gleich wie Graph:", sorted(ids_pandas) == sorted(allowed_ids_2016))
''', ans="""
Für **einen** Schritt (Thema → Initiative → Chunks) ist der Graph nur eine andere Schreibweise für einen Filter auf
Metadaten. Seine Stärke zeigt sich bei **mehreren Schritten** (*multi-hop*), z.B. «Welche anderen Initiativen
wurden am selben Tag wie die Initiative zur 13. AHV-Rente abgestimmt?» (Initiative → Datum → andere Initiativen).
""")

I.aufgabe("5.6", """
### Aufgabe 5.6 – Vektor, Graph oder beides? (Konzept)

Ordne jede Frage dem passenden Ansatz zu (Vektor-Retrieval, Graph-Retrieval, kombiniert) und begründe in einem Satz:

1. «Welche Argumente nennt das Initiativkomitee zur Prämienlast?»
2. «Welche Initiativen wurden am selben Tag wie die Kostenbremse-Initiative abgestimmt?»
3. «Was sagte der Bundesrat 2016 zur Besteuerung von Ehepaaren?»
""", ans="""
1. **Vektor**: eine Passage gesucht, die Wortwahl kann variieren (Prämienlast, Krankenkassenprämien).
2. **Graph**: verbundene Fakten über mehrere Schritte (Initiative → Datum → Initiativen), exakt in den Metadaten.
3. **Kombiniert** (GraphRAG): Graph filtert Thema **und** Datum, die Vektorsuche findet darin die passende Passage.

Folie «Different retrieval approaches»: Vektor für Formulierungsvarianten und Passagen, Graph für Beziehungen,
Daten und Mehrschritt-Fragen; Kombinationen bringen mehr Möglichkeiten, aber auch mehr Betriebsaufwand.
""")

# ======================================================================= Stufe 6
I.md("---\n## Stufe 6 · Retrieval bewerten")

I.aufgabe("6.1", """
### Aufgabe 6.1 ★ – hit@k und precision@k (Original TODO 3)

Die Fragen mit `typ == "eval"` wurden (simuliert) von einem LLM aus **je einem Chunk** erzeugt; dieser Chunk ist der
erwartete Treffer (`gold_chunk_id`).

Berechne für jede Eval-Frage mit `vector_search(frage, k=K)` und `K = 5`:

- `hit`: Ist `gold_chunk_id` unter den K Treffern? (`True`/`False`)
- `precision`: Anteil der K Treffer, die aus der erwarteten `initiative` stammen.

Speichere das Ergebnis als `results_table` und gib hit@5 und precision@5 (Mittelwerte) aus.
""", ex='''
# 6.1 hit@5 und precision@5
K = 5
eval_rows = df_ab_queries[df_ab_queries["typ"] == "eval"].to_dict("records")

results = []
for row in eval_rows:
    ...
''', sol='''
# 6.1 hit@5 und precision@5
K = 5
eval_rows = df_ab_queries[df_ab_queries["typ"] == "eval"].to_dict("records")

results = []
for row in eval_rows:
    hits = vector_search(row["question"], k=K)
    retrieved_chunk_ids = [hit["chunk_id"] for hit in hits]
    retrieved_initiatives = [hit["initiative"] for hit in hits]

    hit = row["gold_chunk_id"] in retrieved_chunk_ids
    precision = retrieved_initiatives.count(row["initiative"]) / K

    results.append({"query_id": row["query_id"], "question": row["question"],
                    "hit": hit, "precision": precision})

results_table = pd.DataFrame(results)
print("hit@5:", results_table["hit"].mean())
print("precision@5:", results_table["precision"].mean())
print(results_table.to_string(index=False))
''', ans="""
`True` zählt beim Mittelwert als 1, `False` als 0: `mean()` ist also der **Anteil** Fragen mit Treffer. Die Werte
sind tief, weil viele «generierte» Fragen die Initiative gar nicht nennen (`E3`, `E7`) oder Wörter benutzen, die im
Chunk anders geschrieben sind. Das ist realistisch: Der Gold-Chunk ist **ein** bestimmter Abschnitt, oft steht die
Antwort auch in anderen Chunks derselben Initiative.
""")

I.aufgabe("6.2", """
### Aufgabe 6.2 ★ – Rewrite vergleichen (Original TODO 4b)

In der Spalte `rewrite` steht für jede Eval-Frage eine (simuliert) vom LLM umgeschriebene Suchanfrage.

a) Wiederhole 6.1 mit `row["rewrite"]` als Suchtext (`rewrite_table`) und vergleiche hit@5 und precision@5.

b) Bei welchen Fragen hat sich `hit` geändert? In welche Richtung?
""", ex='''
# 6.2 a)

# 6.2 b)
''', sol='''
# 6.2 a)
rewrite_results = []
for row in eval_rows:
    hits = vector_search(row["rewrite"], k=K)
    retrieved_chunk_ids = [hit["chunk_id"] for hit in hits]
    retrieved_initiatives = [hit["initiative"] for hit in hits]
    rewrite_results.append({"query_id": row["query_id"],
                            "hit": row["gold_chunk_id"] in retrieved_chunk_ids,
                            "precision": retrieved_initiatives.count(row["initiative"]) / K})
rewrite_table = pd.DataFrame(rewrite_results)
print("Original: hit@5 =", results_table["hit"].mean(), "| precision@5 =", results_table["precision"].mean())
print("Rewrite:  hit@5 =", rewrite_table["hit"].mean(), "| precision@5 =", rewrite_table["precision"].mean())

# 6.2 b)
vergleich = results_table[["query_id", "hit", "precision"]].merge(
    rewrite_table, on="query_id", suffixes=("_orig", "_rw"))
print(vergleich[vergleich["hit_orig"] != vergleich["hit_rw"]].to_string(index=False))
''', ans="""
a) Der Rewrite verbessert beide Masse, weil er **Titel und Fachbegriffe** der Initiative in die Anfrage schreibt
(`E7`: «Durchsetzungsinitiative», `E3`: «Renteninitiative»; bei `E3` steigt die precision stark, der Gold-Chunk
bleibt aber knapp ausserhalb der Top 5).

b) `E2`, `E7`, `E8` wechseln von `False` zu `True`. Aber `E4` **verliert** den Treffer: Die umgeschriebene Anfrage
führt zu anderen Abschnitten derselben Initiative. Und bei `E1` zieht der Rewrite («Ehepaare», «Bundessteuer») vor
allem Chunks von `C2026` an, der Initiative von 2026 zum selben Thema. **Ein Rewrite kann auch schaden**; bei acht
Fragen ändert jede einzelne den Mittelwert um 0.125.
""")

I.aufgabe("6.3", """
### Aufgabe 6.3 ★ – Precision und Recall (Slides Teil 2)

a) Rechne das Folienbeispiel nach: 5 relevante Passagen sind bekannt. Konfiguration C (top-3) liefert 2 relevante,
Konfiguration D (top-6) liefert 4 relevante. Berechne Precision und Recall für beide.

b) Für Frage `G1` gelten als relevant alle Chunks der vier Gesundheits-Initiativen (`P2024`, `K2024`, `U2024`,
`F2026`), deren Text «Nationalrat» enthält. Bestimme diese Menge `relevant` und berechne precision@k und recall@k
für `plain_hits` und `graph_hits` aus 5.3 mit k = 3 und k = 6.
""", ex='''
# 6.3 a)

# 6.3 b)
GESUNDHEIT = ["P2024", "K2024", "U2024", "F2026"]
''', sol='''
# 6.3 a)
for name, rel_gefunden, k in [("C top-3", 2, 3), ("D top-6", 4, 6)]:
    print(f"{name}: precision = {rel_gefunden}/{k} = {rel_gefunden / k:.2f} | recall = {rel_gefunden}/5 = {rel_gefunden / 5:.2f}")

# 6.3 b)
GESUNDHEIT = ["P2024", "K2024", "U2024", "F2026"]
relevant = set(df_ab_chunks.loc[df_ab_chunks["initiative"].isin(GESUNDHEIT)
                                & df_ab_chunks["chunk_text"].str.contains("Nationalrat"), "chunk_id"])
print("\\nrelevant:", sorted(relevant))


def precision_recall(hits, relevant, k):
    ids = [h["chunk_id"] for h in hits[:k]]
    gefunden = sum(cid in relevant for cid in ids)
    return gefunden / k, gefunden / len(relevant)


for name, hits in [("ohne Graph", plain_hits), ("mit Graph", graph_hits)]:
    for k in (3, 6):
        p, r = precision_recall(hits, relevant, k)
        print(f"{name:10s} k={k}: precision@k = {p:.2f} | recall@k = {r:.2f}")
''', ans="""
| | Formel | Frage dahinter |
|---|---|---|
| **Precision@k** | relevante unter den k ÷ **k** | Wie **sauber** ist die Trefferliste? |
| **Recall@k** | relevante unter den k ÷ **alle relevanten** | Wie viel der bekannten Belege wurde **gefunden**? |

Ein grösseres k erhöht den Recall (mehr Belege gefunden), bringt aber auch mehr Ablenker in den Prompt (Folie:
*More documents → better recall → more noise → worse answer*). Recall braucht eine **bekannte Menge** relevanter
Passagen (Referenzdatensatz); hit@k ist der Spezialfall mit genau **einer** relevanten Passage.
""")

I.aufgabe("6.4", """
### Aufgabe 6.4 – Drei Ebenen der Bewertung (Konzept)

Ein Team misst nur hit@5 und meldet: «Retrieval 100 %, das System ist fertig.» Nenne die drei Ebenen der Bewertung
aus den Slides und je eine Frage, die hit@5 **nicht** beantwortet.
""", ans="""
1. **Retrieval-Qualität** (hit@k, precision@k, recall@k): Wurden die relevanten Passagen gefunden? hit@5 sagt nicht,
   ob **wichtige Belege fehlen** (nur ein Gold-Chunk pro Frage) und wie viele Ablenker mitkamen.
2. **Grounding / Support**: Stützen die gelieferten Passagen die Aussagen der Antwort? Das Modell kann den Kontext
   ignorieren oder etwas dazuerfinden.
3. **Nützlichkeit der Antwort**: Hilft die Antwort (z.B. einer Stimmbürgerin)? Sind Fakten von Werturteilen
   getrennt?

Die Ebenen können sich widersprechen: Mehr Treffer verbessern den Recall und verschlechtern womöglich die Antwort.
""")

# ======================================================================= Stufe 7
I.md("---\n## Stufe 7 · Retrieval verbessern")

I.aufgabe("7.1", """
### Aufgabe 7.1 ★ – Hybrid Search

Frage `H1` «Mit welchem Slogan wirbt das Komitee für AHVx13?» enthält das exakte Stichwort `AHVx13`. Die
Vektorsuche kennt es nicht (es ist in keiner Dimension enthalten).

a) Schreibe `keyword_score(frage, text)`: Anteil der Wörter der Frage mit **mindestens 4 Zeichen** (klein
geschrieben, `re.findall(r"\\w+", ...)`), die im kleingeschriebenen Text vorkommen.

b) Berechne für alle Chunks `sim` (Vektor, `chunk_vectors @ embed_question(frage)`), `kw` (Stichwort) und
`kombiniert = 0.5 * sim + 0.5 * kw`. Gib die Top 5 nach `sim` und nach `kombiniert` aus. Auf welchem Rang steht
`A2024-p15-0`, der Chunk mit «Ja AHVx13»?
""", ex='''
# 7.1 a)
def keyword_score(frage, text):
    ...


# 7.1 b)
frage_h1 = df_ab_queries.loc[df_ab_queries["query_id"] == "H1", "question"].iloc[0]
''', sol='''
# 7.1 a)
def keyword_score(frage, text):
    woerter = [w for w in re.findall(r"\\w+", frage.lower()) if len(w) >= 4]
    if not woerter:
        return 0.0
    text = text.lower()
    return sum(w in text for w in woerter) / len(woerter)


# 7.1 b)
frage_h1 = df_ab_queries.loc[df_ab_queries["query_id"] == "H1", "question"].iloc[0]
hyb = df_ab_chunks[["chunk_id", "initiative"]].copy()
hyb["sim"] = chunk_vectors @ embed_question(frage_h1)
hyb["kw"] = df_ab_chunks["chunk_text"].apply(lambda t: keyword_score(frage_h1, t))
hyb["kombiniert"] = 0.5 * hyb["sim"] + 0.5 * hyb["kw"]

print("Nur Vektor:");  print(hyb.sort_values("sim", ascending=False).head(5).round(3).to_string(index=False))
print("\\nHybrid:");    print(hyb.sort_values("kombiniert", ascending=False).head(5).round(3).to_string(index=False))
for spalte in ("sim", "kombiniert"):
    rang = hyb[spalte].rank(ascending=False).loc[hyb["chunk_id"] == "A2024-p15-0"].iloc[0]
    print(f"Rang A2024-p15-0 nach {spalte}: {int(rang)}")
''', ans="""
Nach Vektor allein ist `A2024-p15-0` nicht in den Top 5; hybrid rückt er nach vorne, weil er das seltene, exakte
Wort «AHVx13» enthält. **Hybrid Search** kombiniert die **Vektorsuche** (Bedeutung, Synonyme) mit einer
**Stichwortsuche** (exakte Begriffe wie Namen, Nummern, Abkürzungen, z.B. «13.085» oder «AHVx13»). Das Gewicht
(hier 0.5/0.5) ist eine Einstellung, die man an Testfragen bestimmt. Praxis: Stichwortteil meist mit BM25 statt
mit diesem einfachen Anteil.
""")

I.aufgabe("7.2", """
### Aufgabe 7.2 – HyDE

Folie «Query Transformation: HyDE»: Ein LLM schreibt zuerst eine **hypothetische Antwort**; gesucht wird mit
**deren** Vektor. Für `E7` und `E8` steht der HyDE-Text in der Spalte `hyde`.

Berechne für `E7` und `E8` den **Rang** des Gold-Chunks bei der Suche mit `question`, `rewrite` und `hyde`.
""", ex='''
# 7.2 HyDE
def rang_von(gold, suchtext):
    ...
''', sol='''
# 7.2 HyDE
def rang_von(gold, suchtext):
    scores = chunk_vectors @ embed_question(suchtext)
    reihenfolge = [chunks[i]["chunk_id"] for i in np.argsort(-scores)]
    return reihenfolge.index(gold) + 1          # index zählt ab 0


for qid in ("E7", "E8"):
    r = df_ab_queries.set_index("query_id").loc[qid]
    print(qid, {v: rang_von(r["gold_chunk_id"], r[v]) for v in ("question", "rewrite", "hyde")})
''', ans="""
Bei `E7` («Was geschah nach der Annahme der Initiative?») fehlt in der Frage jedes Fachwort; der Gold-Chunk liegt
weit hinten. Die hypothetische Antwort enthält die Begriffe, die in den Büchlein stehen, und bringt ihn auf Rang 1.
Bei `E8` hilft HyDE nicht mehr als der Rewrite. **Grenze:** Die hypothetische Antwort darf falsch sein (sie wird
nur zum **Suchen** benutzt, nie als Antwort), aber führt sie in die falsche Richtung, sucht das System dort.
""")

I.aufgabe("7.3", """
### Aufgabe 7.3 ★ – Cross-Encoder Reranking

Folie «Cross-encoder Reranking»: Mehr Treffer holen als nötig (hier 10), jeden zusammen mit der Frage von einem
**Cross-Encoder** bewerten lassen (`ce_score`) und danach neu sortieren.

Berechne für jede Eval-Frage, ob der Gold-Chunk unter den **Top 3** ist: einmal nach `vector_rank`, einmal nach
`ce_score`. Gib hit@3 vorher und nachher aus.
""", ex='''
# 7.3 Reranking
gold = df_ab_queries.set_index("query_id")["gold_chunk_id"]
''', sol='''
# 7.3 Reranking
gold = df_ab_queries.set_index("query_id")["gold_chunk_id"]

zeilen = []
for qid, g in df_ab_rerank.groupby("query_id"):
    top3_vektor = g.sort_values("vector_rank").head(3)["chunk_id"].tolist()
    top3_rerank = g.sort_values("ce_score", ascending=False).head(3)["chunk_id"].tolist()
    zeilen.append({"query_id": qid, "hit_vektor": gold[qid] in top3_vektor,
                   "hit_rerank": gold[qid] in top3_rerank, "gold_in_top10": gold[qid] in g["chunk_id"].tolist()})
rr = pd.DataFrame(zeilen)
print(rr.to_string(index=False))
print("\\nhit@3 vorher:", rr["hit_vektor"].mean(), "| nachher:", rr["hit_rerank"].mean())
''', ans="""
Reranking hilft nur, wenn der Gold-Chunk **überhaupt unter den 10 Kandidaten** ist; was die erste Suche verpasst,
kann der Reranker nicht zurückholen. Unterschied: Das Embedding-Modell (Bi-Encoder) bettet Frage und Chunk
**getrennt** ein und vergleicht die Vektoren (schnell, für Millionen Chunks). Der **Cross-Encoder** liest Frage und
Chunk **zusammen** und urteilt genauer, ist aber langsam; darum nur für die wenigen Kandidaten («second opinion»).
""")

I.aufgabe("7.4", """
### Aufgabe 7.4 – Welche Verbesserung wofür? (Konzept)

Ordne zu und begründe kurz: Query Rewrite, Query Expansion/HyDE, Subquestions, Hybrid Search, Distance
Thresholding, Reranking, ANN-Index.

1. Nutzer schreiben «Und die Kosten?» statt vollständiger Fragen.
2. «Warum änderte der Bundesrat seine Position zwischen 2013 und 2015?»
3. Gesucht werden Geschäftsnummern wie «13.085».
4. Unter den Top 5 sind oft passende, aber nicht die besten Chunks; die beste Passage steht auf Rang 8.
5. Bei themenfremden Fragen antwortet das System trotzdem.
6. Die Suche über 50 Millionen Vektoren dauert zu lange.
""", ans="""
1. **Query Rewrite** (LLM formuliert eine vollständige Suchanfrage aus Frage und Verlauf).
2. **Subquestions / Query Planning**: in Teilfragen zerlegen (Position 2013? Position 2015? Begründungen?), einzeln
   suchen, Antworten zusammenführen.
3. **Hybrid Search**: exakte Stichwortsuche ergänzt die Vektorsuche.
4. **Reranking**: mehr Kandidaten holen, mit Cross-Encoder neu ordnen.
5. **Distance Thresholding** (plus Verweigerungssatz im Prompt).
6. **ANN** (Approximate Nearest Neighbour): ähnliche Vektoren vorab in Clustern/Graphen ablegen; schneller, dafür
   nicht garantiert exakt (*we trade accuracy for speed*). `IndexFlatIP` ist dagegen exakt (vergleicht mit allen).

Die Slides gliedern die Verbesserungen nach **Query** (was suchen wir), **Retrieval** (wie suchen wir), **Ranking**
(welchen Treffern trauen wir) und **Prompt** (wie nutzen wir die Treffer).
""")

# ======================================================================= Stufe 8
I.md("---\n## Stufe 8 · System-/User-Message und Folgefrage (braucht 3.1 und 3.3)")

I.aufgabe("8.1", """
### Aufgabe 8.1 ★ – Testaufruf reparieren (Original TODO 6a)

`deepinfra_client` ist eine Attrappe mit derselben Schnittstelle wie der OpenAI-Client. Der Aufruf enthält drei
Fehler:

{{F}}

Korrigiere ihn so, dass die Antwort ausgegeben wird.
""", faulty={"F": '''
test_response = deepinfra_client.chat.completions.create(
    model=DEEPINFRA_MODEL,
    message=[{"role": "user", "content": "Say hello in one short sentence."}],
    max_token=200,
)
print(test_response.choices.message.content)
'''}, ex='''
# 8.1 korrigierter Testaufruf
''', sol='''
# 8.1 korrigierter Testaufruf
test_response = deepinfra_client.chat.completions.create(
    model=DEEPINFRA_MODEL,
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],
    max_tokens=200,
)
print(test_response.choices[0].message.content)
''', ans="""
`message` → `messages`, `max_token` → `max_tokens` (unbekannte Parameter: `TypeError`), `choices` ist eine
**Liste** → `choices[0].message.content`. Die Fehlermeldung nennt nur den **ersten** Fehler; nach jeder Korrektur
erneut ausführen.
""")

I.aufgabe("8.2", """
### Aufgabe 8.2 ★ – Antwort mit System-Message (Original TODO 6b)

Ergänze `answer_question`: `messages` mit einer **System-Message** (`SYSTEM_PROMPT`) und einer **User-Message**
(Kontext und Frage), dann das Modell aufrufen und den Text lesen. Teste mit der Frage zu Finch.
""", ex='''
# 8.2
SYSTEM_PROMPT = """You are a careful esports analyst.
Answer only from the context in the user message.
If the context is insufficient, say: "I don't know based on the provided context."
Keep the answer concise and name the team reports you used."""


def answer_question(question, k=3):
    retrieved = retrieve_texts(question, k, faiss_index, chunk_records, embedding_model)
    context = "\\n\\n".join(f"[{item['chunk_id']}]\\n{item['chunk_text']}" for item in retrieved)
    messages = ...
    response = ...
    answer = ...
    return answer, messages, retrieved


first_question = "How did Midnight Orbit integrate their new initiator Finch?"
''', sol='''
# 8.2
SYSTEM_PROMPT = """You are a careful esports analyst.
Answer only from the context in the user message.
If the context is insufficient, say: "I don't know based on the provided context."
Keep the answer concise and name the team reports you used."""


def answer_question(question, k=3):
    retrieved = retrieve_texts(question, k, faiss_index, chunk_records, embedding_model)
    context = "\\n\\n".join(f"[{item['chunk_id']}]\\n{item['chunk_text']}" for item in retrieved)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\\n{context}\\n\\nQuestion: {question}"},
    ]
    response = deepinfra_client.chat.completions.create(
        model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)
    answer = response.choices[0].message.content
    return answer, messages, retrieved


first_question = "How did Midnight Orbit integrate their new initiator Finch?"
answer, messages, used_chunks = answer_question(first_question)
print("Answer:\\n", answer)
print("\\nRetrieved chunks:")
for item in used_chunks:
    print(f"- {item['chunk_id']} | similarity={item['similarity']:.3f}")
''', ans="""
Die **System-Message** enthält die stabilen Regeln (Rolle, Grounding, wörtlicher Verweigerungssatz), die
**User-Message** das, was sich pro Frage ändert (Kontext und Frage). Das entspricht in W11 dem oberen und unteren
Teil von `PROMPT_TEMPLATE`, bei der OpenAI Responses API `instructions=` und `input=`. `messages` und `retrieved`
werden zurückgegeben: das eine für die Folgefrage, das andere als Beleg (Traceability).
""")

I.aufgabe("8.3", """
### Aufgabe 8.3 ★ – Folgefrage mit Verlauf (Original TODO 6c)

Die Folgefrage «What exactly did the team agree to do when he called utility?» ist nur mit dem Verlauf verständlich.

1. Hänge die bisherige Antwort als `assistant`-Nachricht an `messages` an.
2. Hänge die Folgefrage als neue `user`-Nachricht an.
3. Rufe das Modell mit der ganzen Liste auf.
4. `final_answer`: auf 400 Zeichen kürzen und `"..."` anhängen, **nur** wenn gekürzt wurde.

Gib die Anzahl Nachrichten, die Rollen und `final_answer` aus.
""", ex='''
# 8.3
follow_up_question = "What exactly did the team agree to do when he called utility?"
''', sol='''
# 8.3
follow_up_question = "What exactly did the team agree to do when he called utility?"

messages.append({"role": "assistant", "content": answer})
messages.append({"role": "user", "content": follow_up_question})
follow_up_response = deepinfra_client.chat.completions.create(
    model=DEEPINFRA_MODEL, messages=messages, max_tokens=400)
follow_up_answer = follow_up_response.choices[0].message.content

if len(follow_up_answer) > 400:
    final_answer = follow_up_answer[:400] + "..."
else:
    final_answer = follow_up_answer

print("Messages in the conversation:", len(messages))
print([message["role"] for message in messages])
print("Länge vorher:", len(follow_up_answer), "| nachher:", len(final_answer))
print("\\nFollow-up answer:\\n", final_answer)
''', ans="""
Erwartet: 4 Nachrichten, `['system', 'user', 'assistant', 'user']`. Die API ist **zustandslos**: Ein Gespräch
entsteht nur, weil jeder Aufruf den **ganzen Verlauf** mitschickt. Für die Folgefrage gibt es **kein neues
Retrieval**; sie stützt sich auf den Kontext in der ersten User-Nachricht.
""")

I.aufgabe("8.4", """
### Aufgabe 8.4 – Was kostet der Verlauf?

Die Attrappe liefert wie die echte API `response.usage.prompt_tokens`. Vergleiche die Input-Tokens des ersten
Aufrufs (`answer_question` erneut ausführen) mit denen der Folgefrage aus 8.3. Was bedeutet das für lange Gespräche?
""", ex='''
# 8.4
''', sol='''
# 8.4
_, msgs_1, _ = answer_question(first_question)
r1 = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=msgs_1)
print("Input-Tokens erster Aufruf:", r1.usage.prompt_tokens)
print("Input-Tokens Folgefrage:   ", follow_up_response.usage.prompt_tokens)
''', ans="""
Die Folgefrage kostet mehr Input-Tokens, weil der ganze Verlauf (System, Kontext, erste Antwort) erneut gesendet
wird. In langen Gesprächen wachsen **Kosten** und **Wartezeit** mit jeder Runde, und irgendwann ist das
**Kontextfenster** des Modells voll. Gegenmassnahmen: alte Runden zusammenfassen oder kürzen, Kontext nur einmal
mitschicken.
""")

# ======================================================================= Stufe 9
I.md("---\n## Stufe 9 · Decision Model und Evidence Log")

I.aufgabe("9.1", """
### Aufgabe 9.1 ★ – Selbst beurteilen (Original TODO 5a)

Kontext ist der Chunk `H2016-p4-0`. Lies ihn (Code) und vergib für die drei Antworten je ein Label: `SUPPORTED`,
`CONTRADICTED` oder `INSUFFICIENT_EVIDENCE`. Begründe jedes in einem Halbsatz.

1. «Der Nationalrat lehnte die Initiative mit 107 zu 85 Stimmen ab.»
2. «Bundesrat und Parlament empfahlen, die Initiative anzunehmen.»
3. «Das Volk lehnte die Initiative am 28. Februar 2016 knapp ab.»
""", ex='''
# 9.1 Kontext lesen
context = df_ab_chunks.loc[df_ab_chunks["chunk_id"] == "H2016-p4-0", "chunk_text"].iloc[0]
print(context)

my_labels = ["", "", ""]
''', sol='''
# 9.1 Kontext lesen
context = df_ab_chunks.loc[df_ab_chunks["chunk_id"] == "H2016-p4-0", "chunk_text"].iloc[0]
print(context)

my_labels = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]
''', ans="""
1. **SUPPORTED**: Zahl und Richtung stehen wörtlich im Kontext.
2. **CONTRADICTED**: Der Kontext sagt «empfehlen, die Initiative abzulehnen».
3. **INSUFFICIENT_EVIDENCE**: historisch richtig, aber Volksentscheid und Datum stehen **nicht** im Kontext. Geprüft
   wird, ob die **Quelle** die Aussage stützt, nicht, ob sie stimmt.
""")

I.aufgabe("9.2", """
### Aufgabe 9.2 ★ – Decision-Aufruf (Original TODO 5b)

Schreibe `ask_openai_decisions(text)` wie im Original, aber mit `fake_post` statt `requests.post`: URL
`https://api.openai.com/v1/decisions`, Header `{"Authorization": "Bearer test-key"}`, `timeout=60`, JSON mit
`model` (`"gpt-6-luna"`), `input` und `questions` (eine Liste mit `grounding_question`). Danach
`raise_for_status()` und die **erste** Antwort zurückgeben.

Prüfe damit die drei Antworten aus 9.1 und gib je eigenes Label, Modellwahl und Konfidenz aus.
""", ex='''
# 9.2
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
answers_to_check = [
    "Der Nationalrat lehnte die Initiative mit 107 zu 85 Stimmen ab.",
    "Bundesrat und Parlament empfahlen, die Initiative anzunehmen.",
    "Das Volk lehnte die Initiative am 28. Februar 2016 knapp ab.",
]


def ask_openai_decisions(text):
    ...
''', sol='''
# 9.2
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
answers_to_check = [
    "Der Nationalrat lehnte die Initiative mit 107 zu 85 Stimmen ab.",
    "Bundesrat und Parlament empfahlen, die Initiative anzunehmen.",
    "Das Volk lehnte die Initiative am 28. Februar 2016 knapp ab.",
]


def ask_openai_decisions(text):
    response = fake_post(
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": "Bearer test-key"},
        timeout=60,
        json={"model": "gpt-6-luna", "input": text, "questions": [grounding_question]},
        data_dir=DATA,
    )
    response.raise_for_status()
    return response.json()["answers"][0]


for answer_text, my_label in zip(answers_to_check, my_labels):
    result = ask_openai_decisions(f"Context:\\n{context}\\n\\nAnswer:\\n{answer_text}")
    print(answer_text)
    print("  my label:", my_label, "| model:", result["choice"], "| confidence:", round(result["confidence"], 2))
    print("  probabilities:", result["probabilities"])
''', ans="""
Bei Antwort 3 wählt das Modell `SUPPORTED`, aber nur mit Konfidenz 0.52; `INSUFFICIENT_EVIDENCE` liegt mit 0.42
knapp dahinter. Vermutlich hat es **Weltwissen** benutzt, obwohl die Anweisung das verbietet. **Ein Decision Model
gibt ein strukturiertes Urteil, keine Wahrheit**: Abweichungen am Quelltext prüfen.
""")

I.aufgabe("9.3", """
### Aufgabe 9.3 ★ – Modell gegen menschliche Labels

In `df_ab_decisions` stehen elf geprüfte Antworten mit `human_label` und dem Urteil des Modells.

a) Wie viele Antworten hat das Modell **verweigert** (`type == "refusal"`)? Lass sie für b)–d) weg.

b) Berechne die **Übereinstimmung** (Anteil `choice == human_label`).

c) Erstelle eine Kreuztabelle `human_label` × `choice` und gib die Antworten aus, bei denen Modell und Mensch
verschieden urteilen.

d) Regel: Unter `confidence` 0.8 prüft eine Person. Welche Antworten gehen zur Prüfung? Fängt die Regel alle
Abweichungen ab?
""", ex='''
# 9.3 a)

# 9.3 b)

# 9.3 c)

# 9.3 d)
''', sol='''
# 9.3 a)
print("verweigert:", (df_ab_decisions["type"] == "refusal").sum())
dec = df_ab_decisions[df_ab_decisions["type"] == "choice"].copy()

# 9.3 b)
dec["gleich"] = dec["choice"] == dec["human_label"]
print("Übereinstimmung:", round(dec["gleich"].mean(), 3))

# 9.3 c)
print(pd.crosstab(dec["human_label"], dec["choice"]))
print(dec.loc[~dec["gleich"], ["answer_id", "answer", "human_label", "choice", "confidence"]].to_string(index=False))

# 9.3 d)
pruefen = dec[dec["confidence"] < 0.8]
print("\\nzur Prüfung:", pruefen["answer_id"].tolist())
print("alle Abweichungen erfasst:", set(dec.loc[~dec["gleich"], "answer_id"]) <= set(pruefen["answer_id"]))
''', ans="""
a) `D11` («Ein Ja ist die richtige Entscheidung») ist ein **Werturteil**, keine Tatsachenbehauptung; das Modell
verweigert, und der Code muss den Typ `refusal` abfangen.

d) Die Schwelle schickt die unsicheren Fälle zur Prüfung; hier fängt sie die Abweichungen ab. Garantiert ist das
nicht: Ein Modell kann auch **sicher falsch** liegen. Darum vergleicht man auf einem Referenzdatensatz mit
menschlichen Labels, bevor man der Automatik traut (Folie «End-to-end Evaluation»: *Validate and compare*).
""")

I.aufgabe("9.4", """
### Aufgabe 9.4 – Vier Verdicts im Evidence Log (Konzept)

Folie «Four verdicts for a claim»: **Supported**, **Contradicted**, **Unsupported**, **Unresolved / unknowable**.
Gib die Behauptungen aus `df_ab_evidence` mit dem Text der zitierten Passage aus (soweit vorhanden) und vergib für
jede Behauptung ein Verdict. Welche Behauptung ist gar keine Tatsachenfrage?
""", ex='''
# 9.4
texte = df_ab_chunks.set_index("chunk_id")["chunk_text"]
''', sol='''
# 9.4
texte = df_ab_chunks.set_index("chunk_id")["chunk_text"]
for r in df_ab_evidence.itertuples():
    print(f"{r.claim_id}: {r.claim}")
    print("   Passage:", r.passage_id or "-", "|", texte[r.passage_id][:220] + " ..." if r.passage_id else "")
''', ans="""
| Claim | Verdict | Begründung |
|---|---|---|
| A1 | **Supported** | `C2026-p9-0`: «Bundesrat und Parlament empfehlen, die Initiative abzulehnen.» |
| A2 | **Contradicted** | `H2016-p5-1`: «Der Bundesrat stimmte der Initiative ursprünglich zu.» |
| A3 | **Unsupported** | Die Passage sagt nichts darüber, dass **jedes** Ehepaar weniger zahlt. |
| A4 | **Unresolved / unknowable** | Dafür fehlen persönliche Daten (Einkommen, Situation). |
| A5 | keine Tatsachenfrage | **Werturteil**, hängt von Prioritäten ab; nicht als wahr/falsch bewerten. |

Folie: *A citation names a source; an evidence log checks what each claim is actually supported by.* Eine
Quellenangabe allein beweist nichts; man muss jede Behauptung gegen ihre Passage prüfen.
""")

# ====================================================================== Stufe 10
I.md("---\n## Stufe 10 · Fehlerjagd (Teil B) und Konzeptfragen (Teil A)\n\nJeder Ausschnitt enthält **genau einen** "
     "Fehler. Schreibe die korrigierte Fassung und begründe in einem Satz. Notiere, ob der Fehler **abstürzt** oder "
     "**still** ein falsches Ergebnis liefert.")

I.aufgabe("FJ1", """
### FJ1 – hit@k zu gut

{{F}}
""", faulty={"F": '''
K = 5
treffer_fj1 = []
for row in eval_rows:
    hits = vector_search(row["question"], k=K)
    hit = row["initiative"] in [h["initiative"] for h in hits]
    treffer_fj1.append(hit)
print("hit@5:", np.mean(treffer_fj1))
'''}, ex='''
# FJ1
''', sol='''
# FJ1: verglichen wird der Gold-CHUNK, nicht die Initiative
K = 5
treffer_fj1 = []
for row in eval_rows:
    hits = vector_search(row["question"], k=K)
    hit = row["gold_chunk_id"] in [h["chunk_id"] for h in hits]
    treffer_fj1.append(hit)
print("hit@5:", np.mean(treffer_fj1))
''', ans="""
**Still.** Geprüft wurde, ob **irgendein** Chunk der richtigen Initiative dabei ist. hit@k fragt nach dem **einen**
erwarteten Chunk (`gold_chunk_id`). Der falsche Wert ist viel zu optimistisch.
""")

I.aufgabe("FJ2", """
### FJ2 – Graph liefert nichts

{{F}}
""", faulty={"F": '''
def kandidaten_fj2(topic):
    ids = []
    for ini in graph.successors("topic:" + topic):
        for node in graph.successors(ini):
            if node.startswith("chunk:"):
                ids.append(node.replace("chunk:", ""))
    return ids


erlaubt_fj2 = kandidaten_fj2("gesundheit")
print("erlaubte Chunks:", len(erlaubt_fj2))
print("Treffer:", vector_search("Wie stimmten Nationalrat und Ständerat über die Initiativen zur Gesundheit ab?",
                                allowed_chunk_ids=erlaubt_fj2, k=3))
'''}, ex='''
# FJ2
''', sol='''
# FJ2: vom Thema aus RÜCKWÄRTS zu den Initiativen (Kanten zeigen Initiative -> Thema)
def kandidaten_fj2(topic):
    ids = []
    for ini in graph.predecessors("topic:" + topic):
        for node in graph.successors(ini):
            if node.startswith("chunk:"):
                ids.append(node.replace("chunk:", ""))
    return ids


erlaubt_fj2 = kandidaten_fj2("gesundheit")
print("erlaubte Chunks:", len(erlaubt_fj2))
show_hits(vector_search("Wie stimmten Nationalrat und Ständerat über die Initiativen zur Gesundheit ab?",
                        allowed_chunk_ids=erlaubt_fj2, k=3))
''', ans="""
**Still.** Ein Themenknoten hat keine ausgehenden Kanten, `successors` liefert eine leere Liste. Mit
`allowed_chunk_ids=[]` findet die Suche nichts, und `answer_question` antwortet «No evidence found», obwohl es
Belege gibt. Richtig: `predecessors`.
""")

I.aufgabe("FJ3", """
### FJ3 – Datumsfilter

Die Daten werden als `TT.MM.JJJJ` gespeichert und gefiltert (Initiativen zwischen 1.1.2016 und 31.12.2016):

{{F}}
""", faulty={"F": '''
daten_ch = {i["id"]: f"{i['date'][8:10]}.{i['date'][5:7]}.{i['date'][:4]}" for i in initiatives}
auswahl_fj3 = [i for i, d in daten_ch.items() if "01.01.2016" <= d <= "31.12.2016"]
print(auswahl_fj3)
'''}, ex='''
# FJ3
''', sol='''
# FJ3: im Format JJJJ-MM-TT vergleichen (oder echte Datumswerte verwenden)
auswahl_fj3 = [i["id"] for i in initiatives if "2016-01-01" <= i["date"] <= "2016-12-31"]
print(auswahl_fj3)
# Alternative mit pandas: pd.to_datetime(..., format="%d.%m.%Y").dt.year == 2016
''', ans="""
**Still.** Text wird Zeichen für Zeichen verglichen; bei `TT.MM.JJJJ` entscheidet zuerst der **Tag**. So fallen
alle zehn Initiativen hinein (z.B. liegt `"09.06.2024"` zwischen `"01.01.2016"` und `"31.12.2016"`). Nur `JJJJ-MM-TT` oder
echte Datumswerte sortieren zeitlich richtig.
""")

I.aufgabe("FJ4", """
### FJ4 – Normierung vergessen

{{F}}
""", faulty={"F": '''
def retrieve_fj4(query, k):
    v = embedding_model.encode([query]).astype("float32")
    scores, indices = faiss_index.search(v, k)
    return [(chunk_records[int(i)]["chunk_id"][18:], round(float(s), 3)) for s, i in zip(scores[0], indices[0])]


print(retrieve_fj4("How did Iron Tide recover after bad starts?", 3))
'''}, ex='''
# FJ4
''', sol='''
# FJ4: die Frage genauso normieren wie die Chunks
def retrieve_fj4(query, k):
    v = embedding_model.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = faiss_index.search(v, k)
    return [(chunk_records[int(i)]["chunk_id"][18:], round(float(s), 3)) for s, i in zip(scores[0], indices[0])]


print(retrieve_fj4("How did Iron Tide recover after bad starts?", 3))
''', ans="""
**Still.** Die Chunks sind normiert, die Frage nicht. Die Werte sind dann keine Cosine-Similarity mehr (hier über 1)
und eine feste Schwelle wie in 4.2 passt nicht mehr. Die Reihenfolge bleibt hier zufällig gleich, weil nur die
Frage unnormiert ist; die **Werte** sind aber falsch.
""")

I.aufgabe("FJ5", """
### FJ5 – Folgefrage ohne Gedächtnis

{{F}}
""", faulty={"F": '''
_, verlauf_fj5, _ = answer_question("How did Midnight Orbit integrate their new initiator Finch?")
verlauf_fj5 = [{"role": "user", "content": "What exactly did the team agree to do when he called utility?"}]
r = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=verlauf_fj5)
print(len(verlauf_fj5), "Nachricht(en):", r.choices[0].message.content[:120])
'''}, ex='''
# FJ5
''', sol='''
# FJ5: Verlauf erweitern statt neu erstellen
antwort_fj5, verlauf_fj5, _ = answer_question("How did Midnight Orbit integrate their new initiator Finch?")
verlauf_fj5.append({"role": "assistant", "content": antwort_fj5})
verlauf_fj5.append({"role": "user", "content": "What exactly did the team agree to do when he called utility?"})
r = deepinfra_client.chat.completions.create(model=DEEPINFRA_MODEL, messages=verlauf_fj5)
print(len(verlauf_fj5), "Nachricht(en):", r.choices[0].message.content[:120])
''', ans="""
**Still** (die Attrappe antwortet trotzdem, ein echtes Modell wüsste nicht, wer «he» ist und hätte keinen Kontext
und keine Regeln). `messages = [...]` überschreibt den Verlauf; die API ist zustandslos. Richtig: Antwort als
`assistant` und Folgefrage als `user` **anhängen**.
""")

I.aufgabe("FJ6", """
### FJ6 – Decision-Antwort lesen

{{F}}
""", faulty={"F": '''
def ask_fj6(text):
    response = fake_post("https://api.openai.com/v1/decisions", headers={"Authorization": "Bearer test-key"},
                         json={"model": "gpt-6-luna", "input": text, "questions": [grounding_question]},
                         data_dir=DATA)
    response.raise_for_status()
    return response.json()["answers"]


result = ask_fj6(f"Context:\\n{context}\\n\\nAnswer:\\n{answers_to_check[0]}")
print(result["choice"])
'''}, ex='''
# FJ6
''', sol='''
# FJ6: answers ist eine LISTE (eine Antwort pro Frage) -> [0]
def ask_fj6(text):
    response = fake_post("https://api.openai.com/v1/decisions", headers={"Authorization": "Bearer test-key"},
                         json={"model": "gpt-6-luna", "input": text, "questions": [grounding_question]},
                         data_dir=DATA)
    response.raise_for_status()
    return response.json()["answers"][0]


result = ask_fj6(f"Context:\\n{context}\\n\\nAnswer:\\n{answers_to_check[0]}")
print(result["choice"])
''', ans="""
**Absturz** (`TypeError: list indices must be integers or slices, not str`). `answers` ist eine Liste mit einer
Antwort pro Frage; bei einer Frage `["answers"][0]`.
""")

I.aufgabe("FJ7", """
### FJ7 – Kürzen

{{F}}
""", faulty={"F": '''
kurz_fj7 = "Short answer."
final_fj7 = kurz_fj7[:400] + "..."
print(final_fj7)
'''}, ex='''
# FJ7
''', sol='''
# FJ7: "..." nur anhängen, wenn wirklich gekürzt wurde
kurz_fj7 = "Short answer."
final_fj7 = kurz_fj7[:400] + "..." if len(kurz_fj7) > 400 else kurz_fj7
print(final_fj7)
''', ans="""
**Still.** `[:400]` funktioniert auch bei kurzen Texten, aber `"..."` steht dann fälschlich dran und suggeriert,
dass etwas fehlt. Die Bedingung `len(...) > 400` gehört dazu.
""")

I.aufgabe("K1", """
### K1 – Token vs. Embedding

Erkläre den Unterschied zwischen Token und Embedding in zwei Sätzen.
""", ans="""
Ein **Token** ist eine Texteinheit (Wort oder Wortstück), in die ein **Tokenizer** den Text zerlegt; Modelle sehen
nur Tokens, und jedes Modell hat seinen eigenen Tokenizer. Ein **Embedding** ist ein Zahlenvektor, den ein
Embedding-Modell aus den Tokens eines Textes berechnet und der seine Bedeutung so darstellt, dass ähnliche
Bedeutungen ähnliche Vektoren haben.
""")

I.aufgabe("K2", """
### K2 – Zwei Zwecke von Vektoren

Folie «From Text to Vectors: Two Different Purposes». Wozu braucht das **LLM** Vektoren, wozu der **Retriever**?
""", ans="""
Im **LLM** werden die Eingabe-Tokens eingebettet, damit das Modell das **nächste Token vorhersagen** kann
(Generierung). Im **Retriever** werden Chunks und Frage eingebettet, damit man ihre Vektoren **vergleichen** und
die ähnlichsten Chunks finden kann. Das LLM bekommt am Ende **Texte**, nicht die Vektoren des Retrievers.
""")

I.aufgabe("K3", """
### K3 – Was Embeddings nicht garantieren

Nenne drei Dinge, die Embeddings laut Folie **nicht** garantieren, und ein Beispiel aus den Daten.
""", ans="""
**Faktische Richtigkeit**, **exakte Übereinstimmung** (z.B. AHVx13, 13.085), **Schlussfolgern** und **Neutralität
bzw. Fairness**. Beispiel: Frage `G2` (2016) findet Chunks von 2026, weil Embeddings ähnliche Bedeutung, aber keine
Zeit erfassen.
""")

I.aufgabe("K4", """
### K4 – Was ging schief?

Folie «What went wrong?»: Frage «Why did the Federal Council recommend rejecting the «Heiratsstrafe» initiative in
2016?» – Antwort «The initiative aimed to eliminate tax disadvantages for married couples.» Wo in der Pipeline liegt
das Problem, und wie würdest du es beheben?
""", ans="""
Das **Retrieval** hat einen ähnlichen, aber nicht relevanten Chunk geliefert (Ziel der Initiative statt Begründung
der Ablehnung); die Begründung (Ehedefinition, Individualbesteuerung ausgeschlossen) fehlt in den Top k. Mögliche
Orte laut Folie: Retrieval verpasst relevante Chunks, falsche Ähnlichkeit, Modell ignoriert Kontext. Behebung:
Query Rewrite mit Fachbegriffen, Graph-Filter (Initiative, Jahr), grösseres k plus Reranking, Grounding-Prompt mit
Verweigerung, wenn die Begründung nicht im Kontext steht.
""")

I.aufgabe("K5", """
### K5 – Vector Store vs. Datenbank

Nenne zwei Unterschiede zwischen einem Vector Store und einer «traditionellen» Datenbank.
""", ans="""
Vector Store: **unstrukturierte** Daten (Text, Bilder) mit ihren Embeddings, Ergebnisse nach **Ähnlichkeit**, der
Index gruppiert ähnliche Einträge (ANN). Traditionelle Datenbank: **strukturierte** Daten in Tabellen mit
vordefinierten Attributen, Ergebnisse nach **exakter** Übereinstimmung (`WHERE`), Tabellen gruppieren
zusammengehörige Attribute. Ein Knowledge Graph liegt dazwischen: exakte Beziehungen zwischen Entitäten.
""")

I.aufgabe("K6", """
### K6 – Generierte Eval-Fragen

Nenne zwei Grenzen von Evaluationsfragen, die ein LLM aus einzelnen Chunks erzeugt.
""", ans="""
Jede Frage hat genau **einen** Gold-Chunk, obwohl die Antwort oft auch anderswo steht (Overlap, «In Kürze»); ein
richtiger anderer Treffer zählt als Fehler. Die Fragen übernehmen die **Wörter des Chunks** und sind leichter als
echte Nutzerfragen; manche nennen die Initiative nicht und sind ohne Text unbeantwortbar. Darum braucht es einen
von Menschen geprüften **Referenzdatensatz**.
""")

I.aufgabe("K7", """
### K7 – Lokal oder gehostet?

Die Embeddings laufen lokal (Hugging Face), das LLM bei DeepInfra. Nenne je einen Vorteil und ein Risiko.
""", ans="""
**Lokal:** + Daten verlassen den Rechner nicht (Datenschutz), keine Kosten pro Aufruf; − Download und
Rechenleistung nötig, Modell selbst aktualisieren. **Gehostet:** + grosse Modelle ohne eigene Hardware, schnell
einsatzbereit; − Daten gehen an einen Dritten, Kosten pro Token, Abhängigkeit von Verfügbarkeit und Modellversion
des Anbieters.
""")
