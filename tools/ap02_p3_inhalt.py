"""Inhalt der AP02-Probeprüfung P3 «Graph und Evaluation» (aus RAG-graphs-and-eval und RAG-and-embeddings)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbau import Inhalt  # noqa: E402

SETUP = '''
# Benötigte Bibliotheken importieren.
import json
import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

# Datenordner bestimmen.
DATA = Path.cwd() / "data"
if not (DATA / "chunks.csv").exists():
    DATA = Path.cwd() / "Probepruefungen" / "AP02_P3_Graph_Eval" / "data"
sys.path.insert(0, str(DATA.parent))
from attrappen import FakeChatClient, fake_post, tokens_schaetzen

AB_DIMS = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))["ab_dims"]

with open(DATA / "initiatives.json", encoding="utf-8") as f:
    initiatives = json.load(f)
df_chunks = pd.read_csv(DATA / "chunks.csv")                 # 210 Chunks, 1000/150
df_queries = pd.read_csv(DATA / "queries.csv").fillna("")    # Fragen mit typ, rewrite, Gold-Chunk
df_tokens = pd.read_csv(DATA / "tokens.csv")                 # Tokenizer-Beispiele
df_decisions = pd.read_csv(DATA / "ab_decisions.csv")        # Urteile des Decision Models

chunks = [{"chunk_id": r.chunk_id, "initiative": r.initiative, "text": r.chunk_text}
          for r in df_chunks.itertuples()]
chunk_vectors = pd.read_csv(DATA / "embeddings_chunks.csv")[AB_DIMS].to_numpy(dtype="float32")
_q = pd.read_csv(DATA / "embeddings_queries.csv").merge(df_queries, on="query_id")
_Q_VEKTOR = {getattr(r, r.variante): np.array([getattr(r, d) for d in AB_DIMS], dtype="float32")
             for r in _q.itertuples()}


def embed_question(text):
    """Normierter Frage-Vektor (Attrappe für das Embedding-Modell)."""
    return _Q_VEKTOR[text]


def vector_search(question, allowed_chunk_ids=None, k=5):
    """Die k ähnlichsten Chunks, optional nur aus allowed_chunk_ids (wie im Original)."""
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


# Knowledge Graph wie im Original (vorgegeben).
graph = nx.DiGraph()
for initiative in initiatives:
    i_node = "initiative:" + initiative["id"]
    graph.add_node(i_node, kind="initiative", date=initiative["date"])
    graph.add_edge(i_node, "date:" + initiative["date"], relation="voted_on")
    for topic in initiative["topics"]:
        graph.add_node("topic:" + topic, kind="topic")
        graph.add_edge(i_node, "topic:" + topic, relation="addresses")
for chunk in chunks:
    graph.add_node("chunk:" + chunk["chunk_id"], kind="chunk")
    graph.add_edge("initiative:" + chunk["initiative"], "chunk:" + chunk["chunk_id"], relation="has_chunk")

client = FakeChatClient(DATA / "chat.json")      # Attrappe für den Chat-Client
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

pd.set_option("display.width", 130)
pd.set_option("display.max_colwidth", 70)
print("chunks:", df_chunks.shape, "| Vektoren:", chunk_vectors.shape, "| Fragen:", df_queries.shape)
print("Graph:", graph.number_of_nodes(), "Knoten,", graph.number_of_edges(), "Kanten")
'''.strip()

HILFE = '''
_qq = df_queries.set_index("query_id")
_tok = df_chunks["chunk_text"].apply(lambda t: tokens_schaetzen(t, "multilingual"))
_TOK_MED = int(_tok.median())
_TOK_ANTEIL = round(float((_tok > 128).mean()) * 100)
_p6 = vector_search(_qq.loc["P6", "question"], k=5)
_p6_tab = "\\n".join(f"| {i+1} | `{h['chunk_id']}` | {h['initiative']} | {h['score']} |" for i, h in enumerate(_p6))
_g4 = vector_search(_qq.loc["G4", "question"], k=5)
_g4_ini = sorted({h["initiative"] for h in _g4})
SYSTEM = "Beantworte nur aus den Quellen in der User-Nachricht."
frage_B1 = _qq.loc["P3", "question"]
'''

I = Inhalt()

I.md("""
# Arbeitspaket (AP) 2: Retrieval Augmented Generation — Probeprüfung P3 «Graph und Evaluation»{{ZUSATZ}}

**40 Punkte, Richtzeit 60 Minuten.** Format wie die offizielle Übungsprüfung zum AP1. Stoff: Woche 12 (Tokens,
Embeddings, Knowledge Graph, Evaluation, System-/User-Message, Decision Model).

Erlaubte Hilfsmittel wie an der Prüfung: eigene Unterlagen (Rezept-Notebooks, Theoriedokumente). **Nicht erlaubt:
generative KI.**

| Teil | Aufgaben | Punkte |
|---|---|---:|
| A: Konzeptfragen mit Datenbezug | A1–A3 | 12 |
| B: Fehleranalyse und Korrektur | B1–B2 | 16 |
| C: Python-Code ergänzen und Ergebnisse einordnen | C1–C3 | 12 |
| **Total** | **8 Aufgaben** | **40** |

Antworte knapp: pro Teilfrage ein bis zwei Sätze oder Stichpunkte, mit den **Fachbegriffen**. Bewertung wie in der
offiziellen Übungsprüfung (100 % / 75 % / 50 % / 25 % / 0 %; nicht lauffähiger Code ohne korrekten schriftlichen
Teil gibt 0 Punkte).
""")

I.md("""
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
""")
I.md("## Setup (vorgegeben, nicht bewertet)")
I.setup()
I.md("""
---
**Ab hier beginnt die bewertete Prüfung — 40 Punkte.** Alle Aufgaben sind unabhängig voneinander lösbar. In Teil B
schreibst du die korrigierte Fassung in die Codezelle, in Teil C ergänzt du die Stellen mit `# TODO`.

---
## Teil A – Konzeptfragen (12 Punkte)
""")

I.aufgabe("A1", """
### A1 (4 Punkte)

Das Team will die Chunks mit einem Hugging-Face-Modell lokal einbetten. Zur Wahl stehen
`all-MiniLM-L6-v2` (englisch, `max_seq_length` 256) und `paraphrase-multilingual-MiniLM-L12-v2` (mehrsprachig,
`max_seq_length` 128). So zerlegen die Tokenizer drei Begriffe:

| Text | all-MiniLM-L6-v2 | paraphrase-multilingual-MiniLM-L12-v2 |
|---|---|---|
| Prämienverbilligung | `[CLS] pr ##am ##ien ##ver ##bill ##ig ##ung [SEP]` | `<s> ▁Prämien verbilligung </s>` |
| Krankenkassenprämien | `[CLS] krank ##en ##kas ##sen ##pr ##am ##ien [SEP]` | `<s> ▁Kranken kassen prämien </s>` |
| health insurance premiums | `[CLS] health insurance premiums [SEP]` | `<s> ▁health ▁insurance ▁premium s </s>` |

Die Chunks sind bis 1000 Zeichen lang; mit dem mehrsprachigen Tokenizer haben sie geschätzt im Median
**{{=_TOK_MED}} Tokens**, und **{{=_TOK_ANTEIL}} %** liegen über 128.

a) Welches Modell empfiehlst du für diese Daten? Begründe mit der Tokenizer-Ausgabe. (2 Punkte)

b) Welches Problem entsteht mit der gewählten Chunk-Grösse, und was schlägst du vor? (2 Punkte)
""", ans="""
a) Das **mehrsprachige** Modell. Die Büchlein und Fragen sind deutsch. Der englische **WordPiece**-Tokenizer zerlegt
deutsche Wörter in viele bedeutungsarme **Wortstücke** (`##`), z.B. «Prämienverbilligung» in 7 Stücke; der
**SentencePiece**-Tokenizer des mehrsprachigen Modells hält die Wortbestandteile («Prämien», «verbilligung»)
zusammen. Zerstückelte Wörter verlieren Bedeutung und verschlechtern das Retrieval.

b) Fast alle Chunks überschreiten das **Token-Limit** (`max_seq_length` 128). Was darüber liegt, wird beim Einbetten
**ohne Fehlermeldung abgeschnitten** (*truncation*) und ist nicht mehr auffindbar (**stiller Fehler**). Vorschlag:
`chunk_size` verkleinern (bei ca. 4–5 Zeichen pro Token etwa 400–500 Zeichen, Overlap 10–20 %) und die Tokens pro
Chunk mit dem Tokenizer prüfen; oder ein Modell mit grösserem Limit wählen.
""")

I.aufgabe("A2", """
### A2 (4 Punkte)

Die Eval-Frage `P6` wurde aus dem Chunk `C2026-p9-0` (Ehepaarbesteuerung 2026) erzeugt. Sie lautet:

> {{=_qq.loc["P6", "question"]}}

Die Vektorsuche liefert:

| Rang | chunk_id | Initiative | score |
|---|---|---|---|
{{=_p6_tab}}

a) Warum findet die Suche den Gold-Chunk nicht? Liegt der Fehler bei der Suche? (2 Punkte)

b) Nenne zwei Massnahmen aus Woche 12, die hier helfen, und sage je, an welcher Stelle der Pipeline sie greifen.
(2 Punkte)
""", ans="""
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
""")

I.aufgabe("A3", """
### A3 (4 Punkte)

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
""", ans="""
a) A: Precision = 3/4 = **0.75**, Recall = 3/6 = **0.50**. B: Precision = 5/10 = **0.50**, Recall = 5/6 ≈ **0.83**.
Ein grösseres k findet mehr Belege (**Recall** steigt), bringt aber mehr Ablenker in den Prompt (**Precision**
sinkt; *more documents → better recall → more noise → worse answer*). Für einen Prompt mit begrenztem Kontext eher
A (sauberer), wenn die Frage mit wenigen Belegen beantwortbar ist; B, wenn vollständige Belege wichtig sind,
idealerweise mit **Reranking**, damit die besten zuerst kommen. Punkte für eine begründete Abwägung.

b) 1. **Unsupported**: Die Passage nennt Rentenbeträge, sagt aber nicht, dass die 13. Rente **alle** absichert. 2.
**Unresolved / unknowable**: Dafür fehlen persönliche Daten (Rente der Grossmutter); nicht aus den Quellen
beurteilbar.
""")

I.md("---\n## Teil B – Fehleranalyse (16 Punkte)")

I.aufgabe("B1", """
### B1 (8 Punkte)

Jeder der beiden Codeausschnitte enthält **genau einen Fehler**. Schreibe die korrigierte Fassung in die Codezelle
und begründe in einem Satz.

**a) Graph-Filter (3 Punkte):** Gesucht sind die Chunks aller Initiativen zum Thema `altersvorsorge`, die **2024**
abgestimmt wurden, und darin die drei besten Treffer zur Frage `P3`.

{{A}}

**b) Recall@k (3 Punkte):** Als relevant gelten für `P3` alle Chunks der Renteninitiative `R2024`. Der Code soll
Recall@k für k = 3, 5 und 10 ausgeben.

{{B}}

**c) (2 Punkte)** Woran erkennst du in beiden Ausgaben ohne Blick auf den Code, dass etwas nicht stimmt?
""", faulty={"A": '''
# B1 a) Graph-Filter
ids_B1 = []
for ini in graph.predecessors("topic:altersvorsorge"):
    if "2024-01-01" <= graph.nodes[ini]["date"] <= "2024-12-31":
        ids_B1 += [n for n in graph.successors(ini) if n.startswith("chunk:")]

frage_B1 = df_queries.loc[df_queries["query_id"] == "P3", "question"].iloc[0]
print("erlaubte Chunks:", len(ids_B1))
show_hits(vector_search(frage_B1, allowed_chunk_ids=ids_B1, k=3))
print("Ende")
''', "B": '''
# B1 b) Recall@k
frage_B1 = df_queries.loc[df_queries["query_id"] == "P3", "question"].iloc[0]
relevant_B1 = set(df_chunks.loc[df_chunks["initiative"] == "R2024", "chunk_id"])
treffer_B1 = vector_search(frage_B1, k=10)
for k in (3, 5, 10):
    gefunden = sum(h["chunk_id"] in relevant_B1 for h in treffer_B1[:k])
    print(f"k={k}: recall@k = {gefunden / k:.2f}")
'''}, ex=['''
# B1 a) Graph-Filter
''', '''
# B1 b) Recall@k
'''], sol=['''
# B1 a) Graph-Filter: Präfix "chunk:" entfernen, sonst passt keine ID zu chunk_id
ids_B1 = []
for ini in graph.predecessors("topic:altersvorsorge"):
    if "2024-01-01" <= graph.nodes[ini]["date"] <= "2024-12-31":
        ids_B1 += [n.replace("chunk:", "") for n in graph.successors(ini) if n.startswith("chunk:")]

frage_B1 = df_queries.loc[df_queries["query_id"] == "P3", "question"].iloc[0]
print("erlaubte Chunks:", len(ids_B1))
show_hits(vector_search(frage_B1, allowed_chunk_ids=ids_B1, k=3))
print("Ende")
''', '''
# B1 b) Recall@k: durch die Anzahl ALLER relevanten Chunks teilen, nicht durch k
frage_B1 = df_queries.loc[df_queries["query_id"] == "P3", "question"].iloc[0]
relevant_B1 = set(df_chunks.loc[df_chunks["initiative"] == "R2024", "chunk_id"])
treffer_B1 = vector_search(frage_B1, k=10)
for k in (3, 5, 10):
    gefunden = sum(h["chunk_id"] in relevant_B1 for h in treffer_B1[:k])
    print(f"k={k}: recall@k = {gefunden / len(relevant_B1):.2f}  (precision@k = {gefunden / k:.2f})")
'''], ans="""
**a)** Die Graph-Knoten heissen `"chunk:R2024-p6-0"`, die Chunks in `vector_search` aber `"R2024-p6-0"`. Ohne
`.replace("chunk:", "")` passt keine ID, und die Suche liefert **nichts**, obwohl es Kandidaten gibt (**stiller
Fehler**: «erlaubte Chunks» > 0, aber keine Treffer).

**b)** Geteilt wird durch `k`; das ist **Precision@k**. **Recall@k** teilt durch die Anzahl **aller relevanten**
Chunks: `gefunden / len(relevant_B1)`.

**c)** a) Es gibt Kandidaten, aber keinen einzigen Treffer. b) Recall kann mit grösserem k **nie sinken** (es
kommen nur Treffer dazu, der Nenner bleibt gleich); in der fehlerhaften Ausgabe schwankt er bzw. sinkt.
""")

I.aufgabe("B2", """
### B2 (8 Punkte)

**a) Folgefrage (3 Punkte):** Der Assistent soll nach der Antwort zur Kostenbremse eine Folgefrage im selben
Gespräch beantworten. Der Code enthält **einen fachlichen Fehler**, obwohl er ohne Fehlermeldung läuft.

{{A}}

**b) Decision Model (3 Punkte):** Alle Urteile in `df_decisions` sollen ausgegeben werden. Der Code enthält **einen
Fehler**.

{{B}}

**c) (2 Punkte)** Welcher der beiden Fehler ist in einem produktiven System gefährlicher, und warum?
""", faulty={"A": '''
# B2 a) Folgefrage
kontext_B2 = df_chunks.loc[df_chunks["chunk_id"] == "K2024-p7-0", "chunk_text"].iloc[0]
messages_B2 = [
    {"role": "system", "content": "Beantworte nur aus den Quellen in der User-Nachricht."},
    {"role": "user", "content": f"Quellen:\\n{kontext_B2}\\n\\nQuestion: Warum lehnen Bundesrat und Parlament die Kostenbremse ab?"},
]
antwort_B2 = client.chat.completions.create(model=MODEL, messages=messages_B2).choices[0].message.content

messages_B2.append({"role": "user", "content": antwort_B2})
messages_B2.append({"role": "user", "content": "Und was macht der Gegenvorschlag anders?"})
folge_B2 = client.chat.completions.create(model=MODEL, messages=messages_B2).choices[0].message.content
print([m["role"] for m in messages_B2])
print(folge_B2)
''', "B": '''
# B2 b) Urteile ausgeben
for zeile in df_decisions.itertuples():
    print(zeile.answer_id, zeile.choice, f"{zeile.confidence:.2f}", "| Mensch:", zeile.human_label)
'''}, ex=['''
# B2 a) Folgefrage
''', '''
# B2 b) Urteile ausgeben
'''], sol=['''
# B2 a) Folgefrage: die Antwort des Modells gehört als "assistant" in den Verlauf
kontext_B2 = df_chunks.loc[df_chunks["chunk_id"] == "K2024-p7-0", "chunk_text"].iloc[0]
messages_B2 = [
    {"role": "system", "content": "Beantworte nur aus den Quellen in der User-Nachricht."},
    {"role": "user", "content": f"Quellen:\\n{kontext_B2}\\n\\nQuestion: Warum lehnen Bundesrat und Parlament die Kostenbremse ab?"},
]
antwort_B2 = client.chat.completions.create(model=MODEL, messages=messages_B2).choices[0].message.content

messages_B2.append({"role": "assistant", "content": antwort_B2})
messages_B2.append({"role": "user", "content": "Und was macht der Gegenvorschlag anders?"})
folge_B2 = client.chat.completions.create(model=MODEL, messages=messages_B2).choices[0].message.content
print([m["role"] for m in messages_B2])
print(folge_B2)
''', '''
# B2 b) Urteile ausgeben: refusal zuerst abfangen (dort gibt es keine Wahl und keine Konfidenz)
for zeile in df_decisions.itertuples():
    if zeile.type == "refusal":
        print(zeile.answer_id, "refusal (keine Wahl)", "| Mensch:", zeile.human_label)
        continue
    print(zeile.answer_id, zeile.choice, f"{zeile.confidence:.2f}", "| Mensch:", zeile.human_label)
'''], ans="""
**a)** Die eigene Antwort des Modells wird mit der Rolle `user` statt `assistant` angehängt. Das Modell hält sie
dann für eine Aussage der Nutzerin; die Rollen sind `['system', 'user', 'user', 'user']` statt
`['system', 'user', 'assistant', 'user']`. Die API ist **zustandslos**, der Verlauf muss mit den **richtigen Rollen**
mitgeschickt werden.

**b)** Bei `Q8` hat das Modell **verweigert** (`type == "refusal"`): Es gibt keine Wahl und keine Konfidenz, die
Ausgabe zeigt `nan nan`, als wäre es ein Urteil (beim echten API-Dictionary gäbe `result["choice"]` sogar einen
`KeyError`). Der Typ `refusal` muss **vor** dem Lesen von `choice` und `confidence` abgefangen werden. Die
Verweigerung ist hier richtig: «Man sollte … annehmen» ist ein **Werturteil**.

**c)** a) ist gefährlicher: Der Code läuft **still** weiter, die Ausgabe sieht normal aus, und die Antworten werden
unbemerkt schlechter (das Modell hält seine eigene Antwort für eine Aussage der Nutzerin). b) ist in der Ausgabe
sichtbar (`nan`) bzw. stürzt mit der echten API ab und wird darum schnell behoben.
""")

I.md("---\n## Teil C – Python-Code ergänzen (12 Punkte)")

I.aufgabe("C1", """
### C1 (4 Punkte)

Frage `G4`: «{{=_qq.loc["G4", "question"]}}» Ohne Filter stammen die Top 5 aus {{=", ".join(_g4_ini)}}.

**a) Code ergänzen (3 Punkte):** Ergänze `graph_candidates(topic, year)`: alle `chunk_id` (ohne Präfix) der
Initiativen mit diesem Thema, die im angegebenen **Jahr** (Zahl, z.B. `2024`) abgestimmt wurden. Suche danach die
Top 5 zu `G4` nur innerhalb der Chunks zum Thema `grundrechte` im Jahr 2024 und gib aus, aus welchen Initiativen die
Treffer stammen.

**b) (1 Punkt)** Was hat sich gegenüber der Suche ohne Filter geändert, und warum war der Filter hier nötig?
""", ex='''
# C1 a)
def graph_candidates(topic, year):
    chunk_ids = []
    # TODO: vom Themenknoten zu den Initiativen, Jahr prüfen, dann zu deren Chunks
    return chunk_ids


frage_C1 = df_queries.loc[df_queries["query_id"] == "G4", "question"].iloc[0]
# TODO: Suche mit allowed_chunk_ids, k=5; Treffer und Initiativen ausgeben
''', sol='''
# C1 a)
def graph_candidates(topic, year):
    chunk_ids = []
    for ini in graph.predecessors("topic:" + topic):                 # Thema -> Initiativen (rückwärts)
        if graph.nodes[ini]["date"].startswith(str(year)):           # Jahr = erste 4 Zeichen
            for node in graph.successors(ini):                       # Initiative -> Chunks (vorwärts)
                if node.startswith("chunk:"):
                    chunk_ids.append(node.replace("chunk:", ""))
    return chunk_ids


frage_C1 = df_queries.loc[df_queries["query_id"] == "G4", "question"].iloc[0]
erlaubt_C1 = graph_candidates("grundrechte", 2024)
treffer_C1 = vector_search(frage_C1, allowed_chunk_ids=erlaubt_C1, k=5)
print("erlaubte Chunks:", len(erlaubt_C1))
show_hits(treffer_C1)
print("Initiativen ohne Filter:", sorted({h["initiative"] for h in vector_search(frage_C1, k=5)}))
print("Initiativen mit Filter: ", sorted({h["initiative"] for h in treffer_C1}))
''', ans="""
a) Varianten für das Jahr: `graph.nodes[ini]["date"][:4] == str(year)` oder
`f"{year}-01-01" <= date <= f"{year}-12-31"`. Wichtig: Thema mit `predecessors`, Chunks mit `successors`,
Präfix `"chunk:"` entfernen.

b) Ohne Filter stammen die Treffer aus der **Durchsetzungsinitiative 2016** (Grundrechte, Menschenrechte,
Verhältnismässigkeit) und der Prämien-Entlastungs-Initiative, mit Filter nur noch aus `U2024`. Die Frage sagt «die Initiative», nennt aber weder Titel noch
Jahr; Embeddings erfassen das Thema, nicht die Zeit. Der **Graph-Filter auf Metadaten** (Thema + Jahr) legt exakt
fest, welche Dokumente in Frage kommen; die Vektorsuche wählt darin die Passagen.
""")

I.aufgabe("C2", """
### C2 (4 Punkte)

**a) Code ergänzen (3 Punkte):** Berechne für die acht Eval-Fragen **hit@3** und **precision@3** (Anteil der drei
Treffer aus der erwarteten `initiative`), einmal mit der Frage (`question`) und einmal mit dem Rewrite (`rewrite`).
Erstelle eine Tabelle mit einer Zeile pro Frage und den Spalten `hit_q`, `prec_q`, `hit_rw`, `prec_rw` und gib die
vier Mittelwerte aus.

**b) (1 Punkt)** Hat der Rewrite geholfen? Nenne eine Frage, bei der er geschadet hat, und einen möglichen Grund.
""", ex='''
# C2 a)
K = 3
eval_C2 = df_queries[df_queries["typ"] == "eval"]

zeilen_C2 = []
for row in eval_C2.to_dict("records"):
    # TODO: für question und rewrite je hit und precision berechnen
    pass

# TODO: Tabelle und Mittelwerte ausgeben
''', sol='''
# C2 a)
K = 3
eval_C2 = df_queries[df_queries["typ"] == "eval"]

zeilen_C2 = []
for row in eval_C2.to_dict("records"):
    z = {"query_id": row["query_id"]}
    for spalte, kurz in (("question", "q"), ("rewrite", "rw")):
        hits = vector_search(row[spalte], k=K)
        z[f"hit_{kurz}"] = row["gold_chunk_id"] in [h["chunk_id"] for h in hits]
        z[f"prec_{kurz}"] = round([h["initiative"] for h in hits].count(row["initiative"]) / K, 2)
    zeilen_C2.append(z)

tab_C2 = pd.DataFrame(zeilen_C2)
print(tab_C2.to_string(index=False))
print(tab_C2[["hit_q", "prec_q", "hit_rw", "prec_rw"]].mean().round(3).to_string())
''', ans="""
b) Ja, deutlich: hit@3 und precision@3 steigen, weil der Rewrite **Titel, Jahr und Fachbegriffe** der Initiative
enthält (z.B. `P6`: precision 0.33 → 1.0; `P8`: Gold-Chunk neu gefunden). Geschadet hat er bei `P3`: precision@3
sinkt von 1.0 auf 0.67, weil der Rewrite viele allgemeine Begriffe (AHV, Rentenalter, Reformen) ergänzt und so einen
Chunk der 13. AHV-Rente (`A2024`) nach vorne holt. Ein Rewrite kann Begriffe hinzufügen, die zu anderen Initiativen
passen; darum immer **vorher/nachher messen**.
""")

I.aufgabe("C3", """
### C3 (4 Punkte)

Das Team möchte Fragen ohne Grundlage mit einer Schwelle abweisen (**Distance Thresholding**).

**a) Code ergänzen (3 Punkte):** Berechne für alle Fragen mit `typ` `eval` (positiv) und `negativ` die **beste**
Similarity (`chunk_vectors @ embed_question(frage)`). Gib die tiefste positive und die höchste negative beste
Similarity aus und prüfe, ob eine Schwelle die beiden Gruppen trennt.

**b) (1 Punkt)** Was folgt daraus für das System?
""", ex='''
# C3 a)
kal_C3 = df_queries[df_queries["typ"].isin(["eval", "negativ"])].copy()
# TODO: beste Similarity je Frage, min positiv, max negativ, Trennung prüfen
''', sol='''
# C3 a)
kal_C3 = df_queries[df_queries["typ"].isin(["eval", "negativ"])].copy()
kal_C3["best_sim"] = [float((chunk_vectors @ embed_question(q)).max()) for q in kal_C3["question"]]
min_pos = kal_C3.loc[kal_C3["typ"] == "eval", "best_sim"].min()
max_neg = kal_C3.loc[kal_C3["typ"] == "negativ", "best_sim"].max()
print(kal_C3[["query_id", "typ", "best_sim"]].round(3).to_string(index=False))
print(f"\\ntiefste positive: {min_pos:.3f} | höchste negative: {max_neg:.3f} | trennbar: {max_neg < min_pos}")
''', ans="""
b) Die Gruppen sind **nicht trennbar**: Themenfremde Fragen (z.B. Ferienregelung, Fussball) erreichen eine höhere
beste Similarity als manche echte Frage (`P3`). Jede Schwelle weist entweder echte Fragen ab oder lässt fremde
durch. Eine Schwelle allein genügt nicht; nötig sind der **Grounding-Prompt mit Verweigerungssatz**, die Prüfung
der Antwort (Evidence Log/Decision Model) und mehr Kalibrierfragen. Die Schwelle ist höchstens eine zusätzliche
Absicherung (*Similarity is not relevance*).
""")

I.md("""
---
## Selbstbewertung

Vergleiche erst nach dem Lösen mit der Musterlösung. Ziel: **mindestens 24 von 40**.

| Aufgabe | A1 | A2 | A3 | B1 | B2 | C1 | C2 | C3 | Total |
|---|---|---|---|---|---|---|---|---|---|
| Max. | 4 | 4 | 4 | 8 | 8 | 4 | 4 | 4 | 40 |
| Erreicht | | | | | | | | | |
""")
