"""Erzeugt die Daten der AP02-Probeprüfung P3 «Graph und Evaluation» (Abstimmungsbüchlein).

Grundlage: die vier Büchlein und initiatives.json aus RAG-graphs-and-eval. Chunks wie im
Original (1000/150). Andere Fragen, andere Gold-Chunks und andere Antworten als in den
Offline-Übungen. Simuliert: Embeddings, Rewrites, Tokens, Chat- und Decision-Antworten.

Aufruf (aus dem Repository-Stamm): python tools/generate_ap02_p3_data.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from w12_daten import AB_DATA, AB_DIMS, STAMM, ab_chunks, ab_vektor  # noqa: E402

ORDNER = STAMM / "Probepruefungen" / "AP02_P3_Graph_Eval"
OUT = ORDNER / "data"
OUT.mkdir(parents=True, exist_ok=True)
shutil.copy(STAMM / "04_W12_RAG_Eval" / "Uebungen_offline" / "attrappen.py", ORDNER / "attrappen.py")
shutil.copy(AB_DATA / "initiatives.json", OUT / "initiatives.json")

df = pd.DataFrame(ab_chunks())
df["n_chars"] = df["chunk_text"].str.len()
df.to_csv(OUT / "chunks.csv", index=False)
E = np.array([ab_vektor(t) for t in df["chunk_text"]])
pd.DataFrame(E.round(6), columns=AB_DIMS).assign(chunk_id=df["chunk_id"])[
    ["chunk_id"] + AB_DIMS].to_csv(OUT / "embeddings_chunks.csv", index=False)

# typ: eval (Gold = Chunk, aus dem die Frage erzeugt wurde) | graph | vage | negativ
Q = [
    ("P1", "eval", "Sind Ehepaare bei den Sozialversicherungen benachteiligt?",
     "Heiratsstrafe Initiative 2016 Sozialversicherungen AHV Plafonierung Ehepaare Benachteiligung",
     "H2016-p13-0", "H2016"),
    ("P2", "eval", "Wie hoch ist die maximale AHV-Altersrente pro Monat?",
     "13. AHV-Rente Initiative 2024 maximale AHV-Altersrente Franken pro Monat Ehepaare",
     "A2024-p9-0", "A2024"),
    ("P3", "eval", "Bis wann sind die Finanzen der AHV stabilisiert?",
     "Renteninitiative 2024 AHV Finanzen stabilisiert 2030 Reformen Rentenalter Frauen",
     "R2024-p21-0", "R2024"),
    ("P4", "eval", "Seit wann gibt es die obligatorische Krankenversicherung?",
     "Kostenbremse-Initiative Gesundheitswesen obligatorische Krankenversicherung Einführung 1996 Kosten Prämien",
     "K2024-p22-0", "K2024"),
    ("P5", "eval", "Wie viele Menschen liessen sich impfen?",
     "Initiative Freiheit und körperliche Unversehrtheit Corona Impfung Bevölkerung Prozent geimpft",
     "U2024-p33-0", "U2024"),
    ("P6", "eval", "Warum empfehlen Bundesrat und Parlament ein Nein?",
     "Ehepaarbesteuerung Initiative 2026 faire Bundessteuern Ehepaare Bundesrat Parlament Nein Individualbesteuerung",
     "C2026-p9-0", "C2026"),
    ("P7", "eval", "Wie hat das Parlament die Ausschaffungsinitiative umgesetzt?",
     "Durchsetzungsinitiative 2016 Umsetzung Ausschaffungsinitiative Gesetz Parlament Härtefallklausel Landesverweisung",
     "D2016-p19-0", "D2016"),
    ("P8", "eval", "Wie stimmte der Ständerat über die Initiative gegen Spekulation mit Nahrungsmitteln ab?",
     "Keine Spekulation mit Nahrungsmitteln Initiative 2016 Ständerat Nationalrat Stimmen Abstimmung",
     "S2016-p28-0", "S2016"),
    ("G4", "graph", "Welche Grundrechte sind von der Initiative betroffen?", "", "", ""),
    ("N3", "negativ", "Wie wird das Wetter morgen in Bern?", "", "", ""),
    ("N4", "negativ", "Welche Ferienregelung gilt für Lehrpersonen im Kanton Zürich?", "", "", ""),
    ("N5", "negativ", "Wer gewann die Fussball-Weltmeisterschaft 2022?", "", "", ""),
]
dq = pd.DataFrame(Q, columns=["query_id", "typ", "question", "rewrite", "gold_chunk_id", "initiative"])
dq.to_csv(OUT / "queries.csv", index=False)
zeilen = []
for r in dq.itertuples():
    for variante in ("question", "rewrite"):
        t = getattr(r, variante)
        if t:
            zeilen.append({"query_id": r.query_id, "variante": variante,
                           **dict(zip(AB_DIMS, ab_vektor(t).round(6)))})
pd.DataFrame(zeilen).to_csv(OUT / "embeddings_queries.csv", index=False)

# Tokens (illustrativ, nach dem Muster der Tokenizer)
pd.DataFrame([
    ("T1", "Prämienverbilligung", "all-MiniLM-L6-v2", "[CLS]|pr|##am|##ien|##ver|##bill|##ig|##ung|[SEP]"),
    ("T1", "Prämienverbilligung", "paraphrase-multilingual-MiniLM-L12-v2", "<s>|▁Prämien|verbilligung|</s>"),
    ("T2", "Krankenkassenprämien", "all-MiniLM-L6-v2", "[CLS]|krank|##en|##kas|##sen|##pr|##am|##ien|[SEP]"),
    ("T2", "Krankenkassenprämien", "paraphrase-multilingual-MiniLM-L12-v2", "<s>|▁Kranken|kassen|prämien|</s>"),
    ("T3", "health insurance premiums", "all-MiniLM-L6-v2", "[CLS]|health|insurance|premiums|[SEP]"),
    ("T3", "health insurance premiums", "paraphrase-multilingual-MiniLM-L12-v2", "<s>|▁health|▁insurance|▁premium|s|</s>"),
], columns=["text_id", "text", "model", "tokens"]).assign(
    n_tokens=lambda d: d["tokens"].str.split("|").str.len()).to_csv(OUT / "tokens.csv", index=False)

# Chat-Attrappe
(OUT / "chat.json").write_text(json.dumps({
    "regeln": [
        {"wenn": "Gegenvorschlag", "antwort": (
            "Der indirekte Gegenvorschlag von Bundesrat und Parlament berücksichtigt nachvollziehbare "
            "Gründe für höhere Gesundheitskosten wie die Alterung der Bevölkerung [K2024-p7-0].")},
        {"wenn": "Kostenbremse", "antwort": (
            "Für Bundesrat und Parlament ist die Kostenbremse zu starr: Nachvollziehbare Gründe für "
            "höhere Gesundheitskosten, etwa die Alterung der Bevölkerung, würden nicht berücksichtigt "
            "[K2024-p7-0].")},
    ],
    "sonst": "Dazu steht nichts in den Quellen.",
}, ensure_ascii=False, indent=1), encoding="utf-8")

# Decision Model (choice)
DEC = [
    ("Q1", "K2024-p7-0", "Bundesrat und Parlament halten die Kostenbremse für zu starr.",
     "SUPPORTED", "SUPPORTED", (0.94, 0.02, 0.04)),
    ("Q2", "K2024-p7-0", "Das Komitee will die Kostenbremse abschaffen.",
     "CONTRADICTED", "CONTRADICTED", (0.05, 0.88, 0.07)),
    ("Q3", "K2024-p7-0", "Die Initiative wurde am 9. Juni 2024 abgelehnt.",
     "INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE", (0.31, 0.04, 0.65)),
    ("Q4", "A2024-p9-0", "Die maximale AHV-Rente beträgt 2450 Franken pro Monat.",
     "SUPPORTED", "SUPPORTED", (0.97, 0.01, 0.02)),
    ("Q5", "A2024-p9-0", "Die minimale AHV-Rente beträgt 2450 Franken pro Monat.",
     "CONTRADICTED", "SUPPORTED", (0.58, 0.33, 0.09)),
    ("Q6", "A2024-p9-0", "Mit der 13. AHV-Rente sind alle Pensionierten finanziell abgesichert.",
     "INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE", (0.12, 0.10, 0.78)),
    ("Q7", "D2016-p19-0", "Das Parlament hat die Ausschaffungsinitiative bereits umgesetzt.",
     "SUPPORTED", "SUPPORTED", (0.92, 0.03, 0.05)),
    ("Q8", "D2016-p19-0", "Man sollte die Durchsetzungsinitiative annehmen.",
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
pd.DataFrame(zeilen).to_csv(OUT / "ab_decisions.csv", index=False)   # Name wie von fake_post erwartet

(OUT / "meta.json").write_text(json.dumps({"ab_dims": AB_DIMS, "chunk_size": 1000, "chunk_overlap": 150},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
print("P3:", df.shape, dq.shape, "->", OUT)
