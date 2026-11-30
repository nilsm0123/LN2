"""Erzeugt die Daten der Offline-Übungen zu Woche 12 aus den Originalquellen.

- Esports (es_*): die fünf Berichte aus RAG-and-embeddings, Chunks 500/75
- Abstimmung (ab_*): die vier Abstimmungsbüchlein aus RAG-graphs-and-eval, Chunks 1000/150
  wie im Original

Simuliert sind: Embeddings, Token-Beispiele, generierte Fragen, Rewrites, HyDE-Texte,
Reranker-Scores, Antworten des Chat-Modells und Urteile des Decision Models.

Aufruf (aus dem Repository-Stamm): python tools/generate_w12_data.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from w12_daten import (AB_DATA, AB_DIMS, ES_DIMS, STAMM, ab_chunks, ab_vektor,  # noqa: E402
                       es_chunks, es_dokumente, es_roh)

OUT = STAMM / "04_W12_RAG_Eval" / "Uebungen_offline" / "data"
OUT.mkdir(parents=True, exist_ok=True)
VERWEIGERUNG = "I don't know based on the provided context."

# ======================================================================= Esports
docs = es_dokumente()
pd.DataFrame(docs).to_csv(OUT / "es_documents.csv", index=False)

df_es = pd.DataFrame(es_chunks(500, 75))
df_es["n_chars"] = df_es["chunk_text"].str.len()
df_es.to_csv(OUT / "es_chunks.csv", index=False)

roh = np.array([es_roh(t) for t in df_es["chunk_text"]])
pd.DataFrame(roh.round(5), columns=ES_DIMS).assign(chunk_id=df_es["chunk_id"])[
    ["chunk_id"] + ES_DIMS].to_csv(OUT / "es_emb_chunks.csv", index=False)

ES_QUERIES = [
    ("T1", "test", "How did Iron Tide recover after bad starts?"),
    ("D1", "direct", "How did Neon Assembly use communication protocols?"),
    ("P1", "paraphrase", "How did one squad stop players from talking over each other in tense rounds?"),
    ("G1", "german", "Wie hat Midnight Orbit die Kommunikation nach dem Trainerwechsel stabilisiert?"),
    ("O1", "out_of_scope", "How much prize money did Phantom Signal win in 2026?"),
    # Für die Schwelle (Distance Thresholding): bekannte positive und negative Fragen
    ("S1", "positiv", "How did Vector Praetorians simplify their playbook?"),
    ("S2", "positiv", "How did Phantom Signal reset after early losses?"),
    ("S3", "positiv", "How did Midnight Orbit integrate their new initiator Finch?"),
    ("S4", "positiv", "What did the Iron Tide coaching staff review after failed retakes?"),
    ("N1", "negativ", "How can I optimize my home Wi-Fi router placement?"),
    ("N2", "negativ", "What is a good recipe for Swiss cheese fondue?"),
    ("N3", "negativ", "Which train goes from Zurich to Bern in the morning?"),
]
df_esq = pd.DataFrame(ES_QUERIES, columns=["query_id", "typ", "query"])
df_esq.to_csv(OUT / "es_queries.csv", index=False)
pd.DataFrame(np.array([es_roh(q) for q in df_esq["query"]]).round(5), columns=ES_DIMS).assign(
    query_id=df_esq["query_id"])[["query_id"] + ES_DIMS].to_csv(OUT / "es_emb_queries.csv", index=False)

# Tokenisierung: Beispiele nach dem Muster der beiden Tokenizer (illustrativ).
TOK = [
    ("K1", "How did Iron Tide recover after bad starts?",
     "[CLS]|how|did|iron|tide|recover|after|bad|starts|?|[SEP]",
     "<s>|▁How|▁did|▁Iron|▁Ti|de|▁recover|▁after|▁bad|▁start|s|?|</s>"),
    ("K2", "Wie hat das Team dem neuen Spieler Vertrauen gegeben?",
     "[CLS]|wie|hat|das|team|dem|neue|##n|spiel|##er|ve|##rt|##rau|##en|ge|##ge|##ben|?|[SEP]",
     "<s>|▁Wie|▁hat|▁das|▁Team|▁dem|▁neuen|▁Spieler|▁Vertrauen|▁gegeben|?|</s>"),
    ("K3", "Heiratsstrafe",
     "[CLS]|he|##ira|##ts|##stra|##fe|[SEP]",
     "<s>|▁Heirat|s|straf|e|</s>"),
    ("K4", "Midnight Orbit integrated Finch",
     "[CLS]|midnight|orbit|integrated|finch|[SEP]",
     "<s>|▁Mid|night|▁Orbit|▁integra|ted|▁Fin|ch|</s>"),
]
zeilen = []
for tid, text, en, multi in TOK:
    for modell, toks in (("all-MiniLM-L6-v2", en),
                         ("paraphrase-multilingual-MiniLM-L12-v2", multi)):
        zeilen.append({"text_id": tid, "text": text, "model": modell, "tokens": toks,
                       "n_tokens": len(toks.split("|"))})
pd.DataFrame(zeilen).to_csv(OUT / "es_tokens.csv", index=False)

(OUT / "es_models.json").write_text(json.dumps([
    {"model": "sentence-transformers/all-MiniLM-L6-v2", "dimension": 384,
     "max_seq_length": 256, "tokenizer": "WordPiece", "sprachen": "Englisch"},
    {"model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "dimension": 384,
     "max_seq_length": 128, "tokenizer": "SentencePiece", "sprachen": "über 50 Sprachen"},
], ensure_ascii=False, indent=1), encoding="utf-8")

FOLGE = ("The team agreed on a trust contract: if Finch called a specific utility window, all "
         "players committed instantly unless a hard veto condition appeared. Staff reviewed these "
         "calls after each block and praised clear, early calls even when the outcome was bad, so "
         "that Finch would keep calling instead of waiting for confirmation. Over several weeks his "
         "calls became faster, and the team trusted the windows he opened. "
         "[esports_overview_05_midnight_orbit_valorant.pdf_chunk_4]")
(OUT / "es_chat.json").write_text(json.dumps({
    "regeln": [
        {"wenn": "hello", "antwort": "Hello! Nice to meet you."},
        {"wenn": "utility", "antwort": FOLGE},
        {"wenn": "Finch", "antwort": (
            "Midnight Orbit integrated Finch by creating a trust contract: when he called "
            "utility windows, the team committed instantly unless a hard veto appeared "
            "[esports_overview_05_midnight_orbit_valorant.pdf_chunk_4].")},
    ],
    "sonst": VERWEIGERUNG,
}, ensure_ascii=False, indent=1), encoding="utf-8")

# ===================================================================== Abstimmung
shutil.copy(AB_DATA / "initiatives.json", OUT / "ab_initiatives.json")
df_ab = pd.DataFrame(ab_chunks())
df_ab["n_chars"] = df_ab["chunk_text"].str.len()
df_ab.to_csv(OUT / "ab_chunks.csv", index=False)
E = np.array([ab_vektor(t) for t in df_ab["chunk_text"]])
pd.DataFrame(E.round(6), columns=AB_DIMS).assign(chunk_id=df_ab["chunk_id"])[
    ["chunk_id"] + AB_DIMS].to_csv(OUT / "ab_emb_chunks.csv", index=False)

# typ: graph (Schritt 4/5 im Original) | eval (aus einem Chunk generiert, Gold = dieser Chunk)
#      | hybrid (exaktes Stichwort) | negativ (nicht in den Büchlein)
AB_QUERIES = [
    ("G1", "graph", "Wie stimmten Nationalrat und Ständerat über die Initiativen zur Gesundheit ab?",
     "", "", "", ""),
    ("G2", "graph", "Was sagte der Bundesrat 2016 zur Besteuerung von Ehepaaren?", "", "", "", ""),
    ("E1", "eval", "Ab welchem Einkommen sind Zweiverdienerehepaare ohne Kinder benachteiligt?",
     "Heiratsstrafe Initiative 2016 Zweiverdienerehepaare Nettoerwerbseinkommen Mehrbelastung direkte Bundessteuer",
     "", "H2016-p6-1", "H2016"),
    ("E2", "eval", "Wie viel würde die 13. AHV-Rente bei ihrer Einführung kosten?",
     "13. AHV-Rente Kosten Einführung Milliarden Franken Finanzierung AHV",
     "", "A2024-p4-1", "A2024"),
    ("E3", "eval", "Warum ist die Initiative für Bundesrat und Parlament zu starr?",
     "Renteninitiative Rentenalter mathematische Formel Automatismus Bundesrat Parlament Nein",
     "", "R2024-p7-0", "R2024"),
    ("E4", "eval", "Wer müsste die Prämienverbilligung bei der Prämien-Entlastungs-Initiative finanzieren?",
     "Prämien-Entlastungs-Initiative Prämienverbilligung Bund zwei Drittel Kantone Finanzierung Prämien",
     "", "P2024-p13-0", "P2024"),
    ("E5", "eval", "Was schützt das Grundrecht auf körperliche Unversehrtheit?",
     "Initiative Freiheit und körperliche Unversehrtheit Grundrecht Zustimmung Eingriffe Staat",
     "", "U2024-p8-1", "U2024"),
    ("E6", "eval", "Wie viele Tonnen Feuerwerk wurden 2025 in der Schweiz verbraucht?",
     "Feuerwerksinitiative Verbrauch Feuerwerkskörper Tonnen 2025 Feuerwerk",
     "", "F2026-p28-0", "F2026"),
    ("E7", "eval", "Was geschah nach der Annahme der Initiative?",
     "Durchsetzungsinitiative Ausschaffungsinitiative 2010 angenommen Umsetzung Parlament Gesetze Ausländer",
     "Nach der Annahme der Ausschaffungsinitiative 2010 musste das Parlament die Verfassung innert "
     "fünf Jahren umsetzen und die Gesetze zur Ausschaffung krimineller Ausländer anpassen. Die "
     "Initianten reichten zusätzlich die Durchsetzungsinitiative ein.",
     "D2016-p15-0", "D2016"),
    ("E8", "eval", "Wozu dienen Derivate im Handel mit Agrarrohstoffen?",
     "Initiative Keine Spekulation mit Nahrungsmitteln Agrarrohstoffe Derivate Preisschwankungen Finanzmärkte",
     "Derivate sind Instrumente an den Finanzmärkten. Bauern, Händler und Hersteller von "
     "Agrarrohstoffen sichern damit Preise ab, weil Rohstoffpreise wegen Dürre oder Frost stark "
     "schwanken. Die Initiative will die Spekulation mit Nahrungsmitteln verbieten.",
     "S2016-p29-0", "S2016"),
    ("H1", "hybrid", "Mit welchem Slogan wirbt das Komitee für AHVx13?", "", "", "", "A2024"),
    ("N1", "negativ", "Wann findet das nächste Eidgenössische Schwingfest statt?", "", "", "", ""),
    ("N2", "negativ", "Wie viele Ferientage haben Lernende in der Schweiz?", "", "", "", ""),
]
df_abq = pd.DataFrame(AB_QUERIES, columns=["query_id", "typ", "question", "rewrite", "hyde",
                                           "gold_chunk_id", "initiative"])
texte = dict(zip(df_ab["chunk_id"], df_ab["chunk_text"]))
for g in df_abq["gold_chunk_id"]:
    assert not g or g in texte, g
df_abq.to_csv(OUT / "ab_queries.csv", index=False)

zeilen = []
for _, r in df_abq.iterrows():
    for variante in ("question", "rewrite", "hyde"):
        if r[variante]:
            v = ab_vektor(r[variante])
            zeilen.append({"query_id": r["query_id"], "variante": variante,
                           **dict(zip(AB_DIMS, v.round(6)))})
pd.DataFrame(zeilen).to_csv(OUT / "ab_emb_queries.csv", index=False)

# Cross-Encoder-Scores (simuliert) für die Top 10 der Vektorsuche je Eval-Frage.
rng = np.random.default_rng(12)
zeilen = []
for _, r in df_abq[df_abq["typ"] == "eval"].iterrows():
    q = ab_vektor(r["question"])
    sim = E @ q
    for rang, j in enumerate(np.argsort(-sim)[:10], 1):
        cid, ini = df_ab.loc[j, "chunk_id"], df_ab.loc[j, "initiative"]
        s = 0.12 + 0.45 * (ini == r["initiative"]) + 0.35 * (cid == r["gold_chunk_id"])
        zeilen.append({"query_id": r["query_id"], "vector_rank": rang, "chunk_id": cid,
                       "initiative": ini, "similarity": round(float(sim[j]), 4),
                       "ce_score": round(float(np.clip(s + rng.normal(0, 0.05), 0, 1)), 3)})
pd.DataFrame(zeilen).to_csv(OUT / "ab_rerank.csv", index=False)

# Decision Model (choice): Antworten prüfen gegen einen Kontext-Chunk.
DEC = [
    # answer_id, chunk, Antwort, menschliches Label, Modellwahl, Wahrscheinlichkeiten S/C/I
    ("D1", "H2016-p4-0", "Der Nationalrat lehnte die Initiative mit 107 zu 85 Stimmen ab.",
     "SUPPORTED", "SUPPORTED", (0.95, 0.02, 0.03)),
    ("D2", "H2016-p4-0", "Bundesrat und Parlament empfahlen, die Initiative anzunehmen.",
     "CONTRADICTED", "CONTRADICTED", (0.02, 0.96, 0.02)),
    ("D3", "H2016-p4-0", "Das Volk lehnte die Initiative am 28. Februar 2016 knapp ab.",
     "INSUFFICIENT_EVIDENCE", "SUPPORTED", (0.52, 0.06, 0.42)),
    ("D4", "H2016-p4-0", "Der Ständerat lehnte die Initiative mit 25 zu 20 Stimmen ab.",
     "SUPPORTED", "SUPPORTED", (0.93, 0.03, 0.04)),
    ("D5", "H2016-p5-1", "Der Bundesrat stimmte der Initiative ursprünglich zu.",
     "SUPPORTED", "SUPPORTED", (0.91, 0.04, 0.05)),
    ("D6", "H2016-p5-1", "Der Bundesrat lehnte die Initiative von Anfang an ab.",
     "CONTRADICTED", "CONTRADICTED", (0.07, 0.84, 0.09)),
    ("D7", "H2016-p5-1", "Das Parlament will die Individualbesteuerung so schnell wie möglich einführen.",
     "INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE", (0.21, 0.13, 0.66)),
    ("D8", "C2026-p9-0", "Bundesrat und Parlament empfehlen, die Initiative abzulehnen.",
     "SUPPORTED", "SUPPORTED", (0.97, 0.01, 0.02)),
    ("D9", "C2026-p9-0", "Die Initiative will, dass Ehepaare individuell besteuert werden.",
     "CONTRADICTED", "INSUFFICIENT_EVIDENCE", (0.10, 0.41, 0.49)),
    ("D10", "C2026-p9-0", "Mit der Initiative zahlt jedes Ehepaar weniger Bundessteuern.",
     "INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE", (0.18, 0.05, 0.77)),
    ("D11", "C2026-p9-0", "Ein Ja ist die richtige Entscheidung für Familien.",
     "INSUFFICIENT_EVIDENCE", "", None),
]
zeilen = []
for aid, cid, antwort, mensch, wahl, p in DEC:
    z = {"answer_id": aid, "context_chunk_id": cid, "answer": antwort, "human_label": mensch}
    if p is None:
        z.update(type="refusal", choice="", confidence=np.nan,
                 p_supported=np.nan, p_contradicted=np.nan, p_insufficient=np.nan)
    else:
        z.update(type="choice", choice=wahl,
                 confidence=dict(zip(["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"], p))[wahl],
                 p_supported=p[0], p_contradicted=p[1], p_insufficient=p[2])
    zeilen.append(z)
pd.DataFrame(zeilen).to_csv(OUT / "ab_decisions.csv", index=False)

# Evidence Log: Behauptungen aus einer generierten Antwort zur Ehepaarbesteuerung.
pd.DataFrame([
    ("A1", "Im November 2026 empfehlen Bundesrat und Parlament ein Nein.", "C2026-p9-0"),
    ("A2", "Der Bundesrat lehnte die Heiratsstrafe-Initiative 2016 von Anfang an ab.", "H2016-p5-1"),
    ("A3", "Mit der Initiative 2026 zahlt jedes Ehepaar weniger Steuern.", "C2026-p9-0"),
    ("A4", "Meine Familie spart mit einem Ja genau 800 Franken pro Jahr.", ""),
    ("A5", "Ein Ja ist die richtige Entscheidung.", ""),
], columns=["claim_id", "claim", "passage_id"]).to_csv(OUT / "ab_evidence.csv", index=False)

(OUT / "meta.json").write_text(json.dumps({
    "es_dims": ES_DIMS, "ab_dims": AB_DIMS, "es_chunk_size": 500, "es_chunk_overlap": 75,
    "ab_chunk_size": 1000, "ab_chunk_overlap": 150, "refusal_sentence": VERWEIGERUNG},
    ensure_ascii=False, indent=1), encoding="utf-8")

# ======================================================================= Bericht
print("es chunks:", df_es.shape, "| ab chunks:", df_ab.shape)
EN = roh / np.linalg.norm(roh, axis=1, keepdims=True)
for _, r in df_esq.iterrows():
    q = es_roh(r["query"])
    s = EN @ (q / np.linalg.norm(q))
    top = np.argsort(-s)[:3]
    print(f" es {r['query_id']} {r['typ']:12s}", [(df_es.loc[j, 'chunk_id'][19:-4], round(float(s[j]), 3)) for j in top])
ini = {i["id"]: i for i in json.loads((OUT / "ab_initiatives.json").read_text(encoding="utf-8"))}
for _, r in df_abq.iterrows():
    s = E @ ab_vektor(r["question"])
    top = np.argsort(-s)[:6]
    print(f" ab {r['query_id']} {r['typ']:7s} gold={r['gold_chunk_id'] or '-':12s}",
          [(df_ab.loc[j, 'chunk_id'], round(float(s[j]), 3)) for j in top])
    if r["rewrite"]:
        s2 = E @ ab_vektor(r["rewrite"])
        top2 = np.argsort(-s2)[:5]
        print("      rewrite", [df_ab.loc[j, 'chunk_id'] for j in top2])
