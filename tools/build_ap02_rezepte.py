"""Baut tools/spick_teile/AP02_4_Code_Rezepte.ipynb: W11- und W12-Rezepte, lauffähig ohne Keys.

Quelle sind die fertigen Notebooks W11_Rezepte (W01-W17) und W12_Rezepte (R01-R25, hier V01-V25,
damit sich die Nummern nicht mit AP01 überschneiden). Daten und Attrappen werden nach data_AP02/ kopiert.
Aufruf: python tools/build_ap02_rezepte.py
"""
import os
import re
import shutil
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

WURZEL = Path(__file__).resolve().parents[1]
ORDNER = WURZEL / "PRUEFUNG_Nachschlagen"
KERNEL = os.environ.get("LN2_KERNEL", "python3")
OHNE = shutil.ignore_patterns("__pycache__")

for quelle, ziel in [("03_W11_LLM_RAG", "w11"), ("04_W12_RAG_Eval", "w12")]:
    shutil.copytree(WURZEL / quelle / "Uebungen_offline" / "data", ORDNER / "data_AP02" / ziel / "data",
                    dirs_exist_ok=True, ignore=OHNE)
shutil.copy(WURZEL / "04_W12_RAG_Eval/Uebungen_offline/attrappen.py", ORDNER / "data_AP02/w12/attrappen.py")


def lade(pfad, w12):
    """Übersichtszeilen, Setup-Code und Rezeptzellen eines Rezept-Notebooks."""
    zellen = nbformat.read(WURZEL / pfad, as_version=4).cells
    if w12:
        for z in zellen:
            z.source = re.sub(r"\bR(\d\d)\b", r"V\1", z.source)
    uebersicht = [x for x in zellen[1].source.splitlines() if re.match(r"\| [VW]\d\d ", x)]
    start = next(i for i, z in enumerate(zellen) if z.cell_type == "code")
    return uebersicht, zellen[start].source, zellen[start + 1:]


def pfad_setzen(setup, ordner, datei):
    """Ersetzt die drei DATA-Zeilen der Quelle durch den Pfad im Spick-Ordner."""
    neu = (f'DATA = Path.cwd() / "data_AP02" / "{ordner}" / "data"\n'
           f'if not (DATA / "{datei}").exists():\n'
           f'    DATA = Path.cwd() / "PRUEFUNG_Nachschlagen" / "data_AP02" / "{ordner}" / "data"')
    setup, n = re.subn(r'DATA = Path\.cwd\(\).*\nif not .*\n    DATA = .*', lambda _: neu, setup)
    assert n == 1
    return setup


u11, s11, z11 = lade("03_W11_LLM_RAG/W11_Rezepte.ipynb", False)
u12, s12, z12 = lade("04_W12_RAG_Eval/W12_Rezepte.ipynb", True)

zellen = [new_markdown_cell("""# AP02 · Code-Rezepte zum Ausführen (W01–W17, V01–V25)

**Läuft ohne API-Key.** Für Teil C: Rezept suchen (Ctrl+F), Zelle kopieren, **Namen anpassen**, ausführen.
Den Original-Code der ZHAW-Übungen mit API-Aufrufen enthält `AP02_3_Code_Sammlung.ipynb` (K01–K41).

**Vor einem W-Rezept das Setup W11 ausführen, vor einem V-Rezept das Setup W12.** Benötigt `faiss-cpu`, `networkx`,
`langchain-text-splitters` und `pypdf` (Einrichtung: `00_START_HIER.md`).

| Hier (Attrappe) | Im Original |
|---|---|
| `df_chunks`, `text` | `chunk_records`, `chunk_text` |
| `embedding_model` (`SimEmbedder`) | `SentenceTransformer(model_name)` |
| `deepinfra_client` (`FakeChatClient`) | `OpenAI(api_key=..., base_url=...)` |
| `fake_post(..., data_dir=DATA)` | `requests.post(...)` |
| `embed_question(text)` | `embed_texts([text], "RETRIEVAL_QUERY")[0]` |
"""),
    new_markdown_cell("## Übersicht\n\n| Nr. | Rezept | Stichwörter |\n|---|---|---|\n" + "\n".join(u11 + u12)),
    new_markdown_cell("---\n# Woche 11\n\n## Setup W11"),
    new_code_cell(pfad_setzen(s11, "w11", "chunks.csv"))]


def kopie(quelle):
    return [(new_code_cell if z.cell_type == "code" else new_markdown_cell)(z.source) for z in quelle]


zellen += kopie(z11)
zellen += [new_markdown_cell("---\n# Woche 12\n\n## Setup W12"),
           new_code_cell(pfad_setzen(s12, "w12", "es_chunks.csv"))]
zellen += kopie(z12)

nb = new_notebook(cells=zellen)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": KERNEL}
NotebookClient(nb, timeout=300, kernel_name=KERNEL, resources={"metadata": {"path": str(ORDNER)}}).execute()
nb.metadata["kernelspec"]["name"] = "python3"
nbformat.write(nb, Path(__file__).parent / "spick_teile" / "AP02_4_Code_Rezepte.ipynb")
print(len(u11) + len(u12), "Rezepte geschrieben")
