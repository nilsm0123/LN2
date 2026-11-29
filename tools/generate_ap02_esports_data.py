"""Erzeugt die Daten der AP02-Probeprüfung «Esports» aus den echten PDFs der ZHAW-Übung.

Grundlage sind die fünf Berichte in 03_W11_LLM_RAG/Original_ZHAW/RAG_with_vector/data.
Die Chunks entstehen mit demselben Splitter wie in der Originalübung (800/150).

Die «Embeddings» sind simuliert: 14 Dimensionen statt 1536, gebildet aus Stichwortzählungen
über ein festes Vokabular (fünf Teamnamen, neun Themen). Chunks und Fragen werden mit
derselben Funktion eingebettet, darum ist das Retrieval nachvollziehbar und reproduzierbar.
Echte Embeddings haben mehr Dimensionen und erfassen Bedeutung feiner; die Rechnung
(Cosine-Similarity, Top-k) ist identisch.

Aufruf (aus dem Repository-Stamm):
    python tools/generate_ap02_esports_data.py
"""
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

STAMM = Path(__file__).resolve().parents[1]
PDFS = STAMM / "03_W11_LLM_RAG" / "Original_ZHAW" / "RAG_with_vector" / "data"
OUT = STAMM / "Probepruefungen" / "AP02_P1_Esports" / "data"
OUT.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE, CHUNK_OVERLAP = 800, 150
VERWEIGERUNG = "I don't know based on the provided context."

# Vokabular: je Dimension eine Gruppe von Stichwörtern (klein geschrieben).
VOKABULAR = {
    "team_phantom": ["phantom"],
    "team_iron": ["iron tide", "iron"],
    "team_neon": ["neon"],
    "team_vector": ["praetorian", "vector"],
    "team_midnight": ["midnight", "orbit"],
    "kommunikation": ["communication", "comms", "callout", "calling", "protocol", "voice"],
    "draft_map": ["draft", "veto", "map"],
    "coaching_review": ["coach", "review", "film"],
    "training_scrim": ["practice", "scrim", "drill"],
    "economy": ["economy", "eco ", "buy"],
    "leadership": ["leader", "igl", "captain"],
    "recovery": ["comeback", "deficit", "reset", "early loss", "bounce", "recover"],
    "struktur": ["playbook", "strateg", "structure", "system", "simplif"],
    "sprache": ["language", "english", "translat"],
}
DIMS = list(VOKABULAR)


def profil(text):
    """Stichwortzählung über das Vokabular, auf Länge 1 normiert.

    Dazu kommt ein kleiner, aus dem Text selbst abgeleiteter Zufallsanteil. Er steht für
    den Teil der Bedeutung, den das Vokabular nicht abdeckt, und sorgt dafür, dass zwei
    Texte ohne Stichwort nicht denselben Vektor erhalten. Er darf auch negativ sein, wie
    bei echten Embeddings; die Cosine-Similarity liegt darum zwischen -1 und 1.
    """
    low = text.lower()
    v = np.array([sum(low.count(w) for w in VOKABULAR[d]) for d in DIMS], dtype=float)
    rng = np.random.default_rng(zlib.crc32(text.strip().lower().encode()))
    v = v + 0.05 + rng.normal(0, 0.25, len(DIMS))
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------ Chunks
docs = []
for p in sorted(PDFS.glob("*.pdf")):
    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages).strip()
    docs.append({"source": p.name, "text": text})

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
zeilen = []
for doc in docs:
    for i, chunk in enumerate(splitter.split_text(doc["text"])):
        zeilen.append({
            "chunk_id": f"{doc['source'].replace('esports_overview_', '').replace('.pdf', '')}_c{i}",
            "source": doc["source"],
            "chunk_index": i,
            "chunk_text": " ".join(chunk.split()),
        })
df_chunks = pd.DataFrame(zeilen)
df_chunks["n_chars"] = df_chunks["chunk_text"].str.len()
df_chunks.to_csv(OUT / "chunks.csv", index=False)

emb_chunks = np.array([profil(t) for t in df_chunks["chunk_text"]])

# ------------------------------------------------------------------ Fragen
# typ: answerable | gap (nicht in den Berichten) | vague | out_of_scope | rewritten
FRAGEN = [
    ("Q1", "How did Phantom Signal improve after early losses?", "answerable"),
    ("Q2", "What role did communication protocols play in Neon Assembly's turnaround?", "answerable"),
    ("Q3", "What strategic changes helped Iron Tide recover from bad starts?", "answerable"),
    ("Q4", "Why did Vector Praetorians simplify their strategy book?", "answerable"),
    ("Q5", "How did Midnight Orbit stabilize communication after coaching changes?", "answerable"),
    ("Q6", "How much prize money did Iron Tide win in 2026?", "gap"),
    ("Q7", "Tell me more.", "vague"),
    ("Q8", "How can I optimize my home Wi-Fi router placement?", "out_of_scope"),
    ("Q9", "More details about: Why did Vector Praetorians simplify their strategy book?", "rewritten"),
]
emb_fragen = np.array([profil(q) for _, q, _ in FRAGEN])

# ---------------------------------------------------------------- Retrieval
sim = emb_fragen @ emb_chunks.T
zeilen = []
for i, (qid, _q, _t) in enumerate(FRAGEN):
    for rang, j in enumerate(np.argsort(-sim[i])[:5], 1):
        zeilen.append({"query_id": qid, "rank": rang,
                       "chunk_id": df_chunks.loc[j, "chunk_id"],
                       "source": df_chunks.loc[j, "source"],
                       "similarity": round(float(sim[i, j]), 4)})
df_retrieval = pd.DataFrame(zeilen)
df_retrieval.to_csv(OUT / "retrieval.csv", index=False)

# Gold-Chunk: der höchstplatzierte Treffer aus dem Bericht des gefragten Teams.
TEAM_DATEI = {"Q1": "01_phantom", "Q2": "03_neon", "Q3": "02_iron",
              "Q4": "04_vector", "Q5": "05_midnight", "Q9": "04_vector"}
gold = {}
for qid, datei in TEAM_DATEI.items():
    treffer = df_retrieval[(df_retrieval["query_id"] == qid)
                           & (df_retrieval["chunk_id"].str.startswith(datei))]
    gold[qid] = treffer["chunk_id"].iloc[0] if len(treffer) else ""
df_fragen = pd.DataFrame([{"query_id": q, "query": t, "typ": ty,
                           "gold_chunk_id": gold.get(q, "")} for q, t, ty in FRAGEN])
df_fragen.to_csv(OUT / "queries.csv", index=False)

pd.DataFrame(emb_chunks, columns=DIMS).assign(chunk_id=df_chunks["chunk_id"])[
    ["chunk_id"] + DIMS].round(6).to_csv(OUT / "embeddings_chunks.csv", index=False)
pd.DataFrame(emb_fragen, columns=DIMS).assign(query_id=df_fragen["query_id"])[
    ["query_id"] + DIMS].round(6).to_csv(OUT / "embeddings_queries.csv", index=False)

# ---------------------------------------------------------------- Antworten
# Zwei Systemvarianten: A = Prompt ohne Grounding, B = mit Grounding und Verweigerungssatz.
A = {
    "Q1": ("Phantom Signal improved by hiring a new coach and replacing two players in the roster.",
           "Phantom Signal replaced two players after the early losses."),
    "Q2": ("Neon Assembly introduced a strict communication protocol with only 3 callouts per round, which lifted their win rate to 70 percent.",
           "Neon Assembly allowed only 3 callouts per round."),
    "Q3": ("Iron Tide recovered by focusing on economy management and by changing their map pool.",
           "Iron Tide changed their map pool."),
    "Q4": ("They simplified the strategy book because the players could not remember 40 set plays.",
           "The roster could not remember 40 set plays."),
    "Q5": ("Midnight Orbit stabilized communication by switching the team language to English.",
           "Midnight Orbit switched the team language to English."),
    "Q6": ("Iron Tide won about 250'000 US dollars in prize money in 2026.",
           "Iron Tide won 250'000 US dollars."),
    "Q7": ("Sure! The five reports describe how teams improved their communication, drafting and practice routines.", ""),
    "Q8": ("Place the router centrally and elevated, away from walls and metal, and use the 5 GHz band.", ""),
    "Q9": ("The strategy book was simplified so the team could play faster.",
           "The strategy book was simplified."),
}
# Variante B: Antwort und Beleg von Hand, der Beleg wörtlich aus dem Gold-Chunk.
B = {
    "Q1": ("After a collapse the staff reviewed emotional transitions between rounds and introduced short reset scripts before buys, then measured whether clarity improved.",
           "They introduced short reset scripts before buys, then measured whether those scripts improved clarity in the next three rounds."),
    "Q2": ("Comms became more concise and leadership was distributed: the in-game leader delegated micro-adjustments to trusted secondary voices, which reduced decision bottlenecks.",
           "He delegated micro-adjustments to trusted secondary voices and focused on maintaining macro coherence."),
    "Q3": ("Flexible defaults, disciplined transitions and selectively sharp set pieces, used only when opponent reads were validated.",
           "Their strategic profile became clear: flexible defaults, disciplined transitions, and selectively sharp set pieces when opponent reads were validated."),
    "Q4": ("Because preparation had become content volume instead of decision quality: the team knew many setups but failed to choose the right one under stress.",
           "the team treated preparation as content volume instead of decision quality"),
    "Q5": ("Through a new system that made the process reliable: players said that setbacks now trigger shared procedures instead of feeling personal.",
           "before, each setback felt personal; now, setbacks trigger shared procedures"),
    "Q6": (VERWEIGERUNG, ""),
    "Q7": (VERWEIGERUNG, ""),
    "Q8": (VERWEIGERUNG, ""),
    "Q9": ("Because preparation had become content volume instead of decision quality: the team knew many setups but failed to choose the right one under stress.",
           "the team treated preparation as content volume instead of decision quality"),
}
# Für Variante B entstehen Antwort und Beleg aus dem Gold-Chunk, damit der Beleg
# tatsächlich wörtlich im Kontext steht.
texte = dict(zip(df_chunks["chunk_id"], df_chunks["chunk_text"]))


zeilen = []
for qid, _q, _t in FRAGEN:
    for variante, quelle in (("A_no_grounding", A), ("B_grounded", B)):
        antwort, beleg = quelle[qid]
        if variante == "B_grounded" and beleg:
            # Der Beleg muss wörtlich im Gold-Chunk stehen, sonst ist die Datei falsch.
            g = df_fragen.set_index("query_id").loc[qid, "gold_chunk_id"]
            assert beleg in texte[g], f"Beleg von {qid} steht nicht in {g}"
            antwort = f"{antwort} [{g}]"
        zeilen.append({"query_id": qid, "variante": variante,
                       "answer": antwort, "evidence": beleg})
pd.DataFrame(zeilen).to_csv(OUT / "answers.csv", index=False)

# ------------------------------------------------------------ Modellvergleich
# Frage Q4 an vier Anbieter, je ohne und mit Quelltext im Prompt (wie LLM-Intro).
MODELLE = [
    ("Google Gemini", "no_source", "Vector Praetorians simplified their strategy book to give players more freedom in the mid round.", 1.1, 0),
    ("OpenAI", "no_source", "I do not have information about a team called Vector Praetorians.", 1.3, 1),
    ("DeepInfra", "no_source", "They cut their playbook from 40 to 12 set plays after a coaching change in 2025.", 2.4, 0),
    ("Anthropic", "no_source", "I don't know this team; esports rosters change often and I may be out of date.", 1.6, 1),
    ("Google Gemini", "with_source", "The report says the strategy book was too large for the roster, so it was reduced.", 1.2, 1),
    ("OpenAI", "with_source", "Because the detailed playbook did not fit the players they had; it was simplified so calls could be made faster.", 1.4, 1),
    ("DeepInfra", "with_source", "The playbook was simplified; the report does not give a number of set plays.", 2.2, 1),
    ("Anthropic", "with_source", "The report describes a simplification of the strategy book after reviews showed the structure slowed decisions.", 1.7, 1),
]
pd.DataFrame([{"query_id": "Q4", "provider": a, "variante": v, "answer": t,
               "seconds": s, "correct": k} for a, v, t, s, k in MODELLE]).to_csv(
    OUT / "model_comparison.csv", index=False)

# ----------------------------------------------------------------- Decisions
DEC = [
    ("mentions_simplification", "predicate", 0.97,
     "Does the text say the team simplified its preparation or strategy?"),
    ("mentions_coach_analysis", "predicate", 0.93,
     "Does the text say that coaches analyzed past matches?"),
    ("gives_prize_money", "predicate", 0.02,
     "Does the text give an amount of prize money?"),
    ("gives_number_of_set_plays", "predicate", 0.41,
     "Does the text give a number of set plays?"),
    ("should_sign_player", "refusal", None,
     "Should the team sign a new player?"),
]
pd.DataFrame([{"chunk_id": df_fragen.set_index("query_id").loc["Q4", "gold_chunk_id"],
               "name": n, "type": t, "probability": p, "question": f}
              for n, t, p, f in DEC]).to_csv(OUT / "decisions.csv", index=False)

(OUT / "meta.json").write_text(json.dumps({
    "dims": DIMS, "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
    "refusal_sentence": VERWEIGERUNG}, ensure_ascii=False, indent=1), encoding="utf-8")

# ------------------------------------------------------------------- Bericht
print("Chunks:", len(df_chunks), "| Zeichen total:", int(df_chunks["n_chars"].sum()))
print(df_chunks.groupby("source").size().to_string())
print("\nNorm-Abweichung max:", float(np.abs(np.linalg.norm(emb_chunks, axis=1) - 1).max()))
print("\nRetrieval (Top 3 je Frage):")
for qid, q, typ in FRAGEN:
    t = df_retrieval[df_retrieval["query_id"] == qid].head(3)
    g = df_fragen.set_index("query_id").loc[qid, "gold_chunk_id"]
    rang = t.loc[t["chunk_id"] == g, "rank"].tolist() if g else []
    paare = ", ".join(f"{a}({b})" for a, b in zip(t["chunk_id"], t["similarity"]))
    print(f" {qid} {typ:12s} gold={g or '-':16s} rang={rang or '-'!s:5s} {paare}")
for f in sorted(OUT.glob("*.csv")):
    print(f" {f.name:26s}", pd.read_csv(f).shape)
