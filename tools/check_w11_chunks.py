"""Rechnet die Chunk-Zahlen für die Lösung von TODO 1 (RAG-Übung) offline nach.

Belegt die Tabelle im Lösungs-Notebook. Aufruf aus dem Repository-Stamm:
    python tools/check_w11_chunks.py
"""
from collections import Counter
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

DATA = Path(__file__).resolve().parents[1] / "03_W11_LLM_RAG" / "Original_ZHAW" / "RAG_with_vector" / "data"

docs = []
for p in sorted(DATA.glob("*.pdf")):
    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages).strip()
    docs.append({"source": p.name, "text": text})
print("Berichte:", len(docs), "| Zeichen total:", sum(len(d["text"]) for d in docs))

print(f"\n{'chunk_size':>10} {'overlap':>8} {'Chunks':>7} {'je Bericht':>12} {'min/median/max':>18}")
for cs, co in [(400, 50), (800, 150), (1200, 200), (2000, 200)]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=cs, chunk_overlap=co)
    recs = [(d["source"], c) for d in docs for c in splitter.split_text(d["text"])]
    je = sorted(Counter(s for s, _ in recs).values())
    laengen = sorted(len(c) for _, c in recs)
    spanne = f"{laengen[0]}/{laengen[len(laengen) // 2]}/{laengen[-1]}"
    print(f"{cs:>10} {co:>8} {len(recs):>7} {f'{je[0]}-{je[-1]}':>12} {spanne:>18}")

# Wo kommt «communication protocol» wörtlich vor? (Begründung der Beobachtung zu TODO 2)
print("\n«communication protocol» wörtlich in:")
for d in docs:
    n = d["text"].lower().count("communication protocol")
    if n:
        print(f"- {d['source']}: {n}x")
