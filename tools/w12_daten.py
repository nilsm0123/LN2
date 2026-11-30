"""Gemeinsame Bausteine für die W12-Daten (Offline-Übungen und Probeprüfung P3).

- Chunking der Originalquellen wie in den ZHAW-Übungen
- simulierte Embeddings (Stichwortzählung + kleiner Zufallsanteil)
- grobe Token-Schätzung

Die Embeddings sind **simuliert**: wenige lesbare Dimensionen statt 384 bzw. 3072. Die
Rechnungen (Normierung, Skalarprodukt, Top-k, FAISS) sind dieselben wie mit echten Vektoren.
"""
import json
import re
import zlib
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

STAMM = Path(__file__).resolve().parents[1]
ORIG = STAMM / "04_W12_RAG_Eval" / "Original_ZHAW"
ES_PDFS = ORIG / "RAG_and_embeddings" / "data"
AB_DATA = ORIG / "RAG_graphs_and_eval" / "data"

# ------------------------------------------------------------------ Esports
# Vokabular eines simulierten *mehrsprachigen* Modells: englische und deutsche Wörter
# derselben Bedeutung zählen für dieselbe Dimension.
ES_VOKABULAR = {
    "team_phantom": ["phantom"],
    "team_iron": ["iron tide"],
    "team_neon": ["neon"],
    "team_vector": ["praetorian", "vector"],
    "team_midnight": ["midnight", "orbit"],
    "kommunikation": ["communicat", "comms", "callout", "calling", "protocol", "voice",
                      "kommunikation", "absprache", "talk"],
    "draft_map": ["draft", "veto", "map"],
    "coaching": ["coach", "review", "film", "trainer", "staff"],
    "training": ["practice", "scrim", "drill", "training"],
    "economy": ["economy", "eco ", "buy"],
    "leadership": ["leader", "igl", "captain"],
    "recovery": ["comeback", "deficit", "reset", "early loss", "bounce", "recover",
                 "bad start", "collapse", "niederlage"],
    "struktur": ["playbook", "strateg", "structure", "system", "simplif"],
    "vertrauen": ["trust", "confidence", "integrat", "new player", "initiator", "finch",
                  "vertrauen", "neuen spieler"],
    "geld_preis": ["prize", "money", "salary", "sponsor", "dollar", "preisgeld"],
}
# Vier Dimensionen «rest_1» bis «rest_4»: stehen für alles, was das Vokabular nicht erfasst.
# Ihr Gewicht ist gross, wenn ein Text kaum Stichwörter enthält (themenfremde Fragen), und
# klein bei Fachtexten; die Richtung ist je Text zufällig. Zwei themenfremde Texte sind sich
# darum nicht automatisch ähnlich.
REST = ["rest_1", "rest_2", "rest_3", "rest_4"]
ES_DIMS = list(ES_VOKABULAR) + REST


def _rest(text, treffer):
    rng = np.random.default_rng(zlib.crc32(("rest:" + text.strip().lower()).encode()))
    r = rng.normal(0, 1, len(REST))
    return 3.0 / (1.0 + treffer) * r / np.linalg.norm(r)


def _rauschen(text, n, sd):
    rng = np.random.default_rng(zlib.crc32(text.strip().lower().encode()))
    return rng.normal(0, sd, n)


def es_roh(text):
    """Roher (nicht normierter) Vektor: Stichwortzählung + 0.3 + Rauschen.

    Längere Texte haben mehr Treffer und damit längere Vektoren, wie bei echten Modellen
    ohne Normierung. Erst normiert entspricht das Skalarprodukt der Cosine-Similarity.
    """
    low = text.lower()
    v = np.array([sum(low.count(w) for w in ES_VOKABULAR[d]) for d in ES_VOKABULAR], dtype=float)
    v = np.concatenate([v + 0.1, _rest(text, v.sum())])
    return v + _rauschen(text, len(ES_DIMS), 0.3)


def es_dokumente():
    docs = []
    for p in sorted(ES_PDFS.glob("*.pdf")):
        text = "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages)
        docs.append({"source": p.name, "text": text})
    return docs


def es_chunks(chunk_size=500, chunk_overlap=75):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    zeilen = []
    for doc in es_dokumente():
        for i, c in enumerate(splitter.split_text(doc["text"])):
            zeilen.append({"chunk_id": f"{doc['source']}_chunk_{i}", "source": doc["source"],
                           "chunk_index": i, "chunk_text": c})
    return zeilen


# ---------------------------------------------------------------- Abstimmung
AB_VOKABULAR = {
    "steuern": [r"steuer", r"besteuer", r"veranlag"],
    "ehe_familie": [r"\behe", r"heirat", r"familie", r"verheirat", r"\bpaar"],
    "altersvorsorge": [r"\bahv", r"rente", r"pension", r"altersvorsorge", r"rentenalter"],
    "gesundheit": [r"gesundheit", r"krank", r"prämie", r"medizin", r"spital", r"spitäl", r"ärzt"],
    "kosten": [r"kosten", r"franken", r"milliard", r"finanzier", r"mehrkosten"],
    "migration": [r"ausländer", r"ausschaffung", r"landesverweis", r"migra", r"krimin"],
    "grundrechte": [r"grundrecht", r"freiheit", r"unversehrt", r"impf", r"menschenrecht",
                    r"verhältnismäss", r"zustimmung"],
    "finanzmarkt": [r"spekulation", r"nahrungsmittel", r"finanzmärkt", r"rohstoff", r"derivat",
                    r"agrar"],
    "umwelt_feuerwerk": [r"feuerwerk", r"lärm", r"umwelt", r"\btier", r"brand"],
    "parlament_stimmen": [r"nationalrat", r"ständerat", r"stimmen", r"enthaltung"],
    "empfehlung": [r"empfehl", r"empfiehlt", r"ablehn", r"abzulehnen", r"annehmen", r"\bnein\b"],
    "bundesrat": [r"bundesrat"],
    "komitee": [r"initiativkomitee", r"komitee", r"argument"],
    "verfassung": [r"verfassung", r"gesetz", r"umsetz"],
}
AB_DIMS = list(AB_VOKABULAR) + REST


def ab_vektor(text):
    """Normierter Vektor (wie im Original: embed_texts normiert die Vektoren)."""
    low = text.lower()
    v = np.array([sum(len(re.findall(m, low)) for m in AB_VOKABULAR[d]) for d in AB_VOKABULAR],
                 dtype=float)
    v = np.concatenate([v + 0.05, _rest(text, v.sum())])
    v = v + _rauschen(text, len(AB_DIMS), 0.25)
    return v / np.linalg.norm(v)


def ab_initiativen():
    return json.loads((AB_DATA / "initiatives.json").read_text(encoding="utf-8"))


def ab_chunks(chunk_size=1000, chunk_overlap=150):
    """Wie Schritt 2 im Original: nur die eigenen Seiten, ID = Initiative-Seite-Nummer."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    zeilen = []
    for ini in ab_initiativen():
        reader = PdfReader(str(AB_DATA / ini["booklet"]))
        for page in ini["pages"]:
            text = reader.pages[page - 1].extract_text() or ""
            for i, c in enumerate(splitter.split_text(text)):
                zeilen.append({"chunk_id": f"{ini['id']}-p{page}-{i}", "initiative": ini["id"],
                               "page": page, "chunk_text": " ".join(c.split())})
    return zeilen
