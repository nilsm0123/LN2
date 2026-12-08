"""Baut das Spick-Set: pro AP genau ein Notebook und ein md mit demselben Inhalt.

PRUEFUNG_Nachschlagen/AP01_Alles.ipynb + .md, AP02_Alles.ipynb + .md (Daten in data_AP01/, data_AP02/).
Texte und Code-Teile liegen in tools/spick_teile/, die Musterlösungen in Probepruefungen/ und 02_W10_*/.
Aufruf: python tools/build_spickset.py
"""
import os
import re
import shutil
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

WURZEL = Path(__file__).resolve().parents[1]
TEILE = WURZEL / "tools" / "spick_teile"
ZIEL = WURZEL / "PRUEFUNG_Nachschlagen"
KERNEL = os.environ.get("LN2_KERNEL", "python3")
WEG = re.compile(r"Persönliche Angaben|footer info|Notebook-Footer|## Selbstbewertung|\*\*Your answers:\*\*|"
                 r"## Submission Checklist|\*\*Lösungsfassung\.\*\*")
FOOTER = re.compile(r"python_version\(\)\)|platform\.python_version\(\)")


def sauber(t):
    """Aufgeklappte Lösungen (sonst findet die Suche sie nicht) und Verweise auf die neuen Dateien."""
    t = re.sub(r"<details>\s*<summary[^>]*>(.*?)</summary>", r"**\1**", t, flags=re.S)
    t = t.replace("</details>", "")
    for ap in ("AP01", "AP02"):
        t = re.sub(rf"`{ap}_1_Theorie\.md`", "TEIL 2", t)
        t = re.sub(rf"`{ap}_2_Fehler_TypB\.md`", "TEIL 3", t)
        t = re.sub(rf"`{ap}_[34]_Code_(Rezepte|Sammlung)\.ipynb`", "TEIL 4", t)
    return t.strip()


def md(t):
    return new_markdown_cell(sauber(t))


def text_teile(datei):
    """md-Datei an Überschriften (# bis ###) in Zellen teilen, Codeblöcke nicht zerschneiden."""
    stuecke, block, im_code = [], [], False
    for zeile in (TEILE / datei).read_text(encoding="utf-8").splitlines():
        im_code ^= zeile.startswith("```")
        if re.match(r"#{1,3} ", zeile) and not im_code and block:
            stuecke.append("\n".join(block))
            block = []
        block.append(zeile)
    stuecke.append("\n".join(block))
    return [md(s) for s in stuecke if s.strip(" -\n")]


def notebook(pfad, titel, lauf, marke="", pfade=None):
    """Zellen eines Notebooks. lauf=False: Code als Text. marke: steht vor jeder Aufgabe (Suche)."""
    out = [md(f"---\n# {titel}")]
    ersetzt = False
    for z in nbformat.read(pfad, as_version=4).cells:
        s = z.source.strip()
        if not s or WEG.search(s) or (
                z.cell_type == "code" and (FOOTER.search(s) or re.match(r"# Your code here\.$|check_\w+\(", s))):
            continue
        if z.cell_type == "markdown":
            s = re.sub(r"^# ", "## ", s)
            if marke:
                s = re.sub(r"(?m)^### ([ABC]\d) ", rf"### {marke} \1 ", s)
            out.append(md(s))
        elif lauf:
            if pfade:
                s, n = re.subn(pfade[0], lambda _: pfade[1], s)
                ersetzt |= n > 0
            out.append(new_code_cell(s))
        else:
            out.append(md(f"```python\n{s}\n```"))
    assert ersetzt or not pfade, pfad
    return out


def rezepte(datei, lauf=True):
    """Code-Teil ohne das alte Deckblatt."""
    return [(new_code_cell(z.source) if z.cell_type == "code" and lauf
             else md(f"```python\n{z.source}\n```") if z.cell_type == "code" else md(z.source))
            for z in nbformat.read(TEILE / datei, as_version=4).cells[1:]]


def daten(quelle, ziel):
    shutil.copytree(WURZEL / quelle, ZIEL / ziel, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))


def pfad(name, ordner, datei):
    """Ersetzung der drei Pfadzeilen im Setup einer Prüfung."""
    return (rf"{name} = Path\.cwd\(\).*\nif not .*\n    {name} = .*",
            f'{name} = Path.cwd() / "{ordner}"\nif not ({name} / "{datei}").exists():\n'
            f'    {name} = Path.cwd() / "PRUEFUNG_Nachschlagen" / "{ordner}"')


START = """# {ap} · Alles in einem Dokument ({wochen})

**Suchen:** Ctrl+F. Die Teile sind nach Wichtigkeit geordnet, der **erste Treffer ist meist der beste**.
`{ap}_Alles.ipynb` und `{ap}_Alles.md` haben **denselben Inhalt**: Notebook zum Ausführen, md zum schnellen Suchen.

| Teil | Inhalt | Hilft bei |
|---|---|---|
| **TEIL 1** | Musterlösungen: {pruefungen} | zuerst hier schauen |
| **TEIL 2** | Theorie mit Musterantworten | Teil A (Konzeptfragen) |
| **TEIL 3** | Fehlerkatalog: Symptom → Fehler | Teil B (Fehler finden) |
| **TEIL 4** | Code: {code} | Teil C (Code ergänzen) |
| **TEIL 5** | ZHAW-Übungen mit Lösungen: {originale} | wenn oben nichts passt |

**Vorgehen (60 Minuten pro AP):** Stichwort suchen → ähnlichste Aufgabe ansehen → **Werte, Spaltennamen und Begründung
anpassen** → Ergebnis auf Plausibilität prüfen. Antwort: beurteilen → **Fachbegriff** → mit den Zahlen der Aufgabe
begründen. Nach 20 Minuten auf einer Teilaufgabe weitergehen.

**Code ausführen:** zuerst das **Setup des jeweiligen Abschnitts** ausführen, denn jeder Abschnitt hat eigene Daten.
`KeyError` oder `NameError`? Dann ist das falsche Setup aktiv. «Run All» läuft ohne API-Key durch.

**Einrichten (einmal, vor der Prüfung):** Ordner `PRUEFUNG_Nachschlagen` in VS Code öffnen, im Terminal:
`pip install pandas scikit-learn faiss-cpu networkx langchain-text-splitters pypdf ipykernel`

**Erlaubt:** eigene Unterlagen. **Verboten:** generative KI (auch Copilot)."""


def schreibe(ap, zellen):
    nb = new_notebook(cells=zellen)
    for i, z in enumerate(nb.cells):
        z["id"] = f"{ap.lower()}-{i:04d}"
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": KERNEL}
    NotebookClient(nb, timeout=300, kernel_name=KERNEL, resources={"metadata": {"path": str(ZIEL)}}).execute()
    nb.metadata["kernelspec"]["name"] = "python3"
    nbformat.write(nb, ZIEL / f"{ap}_Alles.ipynb")
    text = "\n\n".join(f"```python\n{z.source}\n```" if z.cell_type == "code" else z.source for z in zellen)
    (ZIEL / f"{ap}_Alles.md").write_text(text + "\n", encoding="utf-8")
    print(ap, len(zellen), "Zellen,", len(text) // 1000, "KB Text")


def teil(nr, titel):
    return [md(f"---\n# TEIL {nr} · {titel}")]


# ---------------------------------------------------------------- AP01
OFFIZIELL = WURZEL / "Probepruefungen/AP1_Large_Language_Models"
HR = WURZEL / "02_W10_LLM_Prompting/Uebungspruefung_HR"
daten("Probepruefungen/AP1_Large_Language_Models", "data_AP01/offiziell")
daten("02_W10_LLM_Prompting/Uebungspruefung_HR", "data_AP01/hr")

z = [md(START.format(ap="AP01", wochen="Woche 10 + 13", pruefungen="offizielle Probeprüfung «WohnWerk», Konzeptfragen, HR-Übungsprüfung",
                     code="R01–R40 (W10), M01–M18 (W13)", originale="W10 (7 Übungen), W13 (4 Übungen)"))]
z += teil(1, "Musterlösungen AP01")
z += notebook(OFFIZIELL / "AP01_Large_Language_Models_Musterloesung.ipynb", "OFFIZIELLE Musterlösung «WohnWerk»", True,
              "OFFIZIELL", pfad("EXAM_DIR", "data_AP01/offiziell", "reviews.csv"))
z += notebook(OFFIZIELL / "Lecture_Concept_Fragen_und_Antworten.ipynb", "OFFIZIELLE Konzeptfragen mit Antworten", True)
z += notebook(HR / "AP01_LLM_Uebungspruefung_HR_Musterloesung.ipynb", "HR-Übungsprüfung, Musterlösung", True,
              "HR-PRÜFUNG", pfad("EXAM_DIR", "data_AP01/hr", "kommentare.csv"))
z += teil(2, "Theorie AP01") + text_teile("AP01_1_Theorie.md")
z += teil(3, "Fehlerkatalog AP01") + text_teile("AP01_2_Fehler_TypB.md")
z += teil(4, "Code AP01 (R01–R40 Woche 10, M01–M18 Woche 13)") + rezepte("AP01_3_Code_Rezepte.ipynb")
z += teil(5, "ZHAW-Übungen mit Lösungen (nur lesen)")
for name in ["explore_yelp_data", "chat_loop_tokens", "classify_reviews", "extract_information", "local_model",
             "train_language_model", "multimodal_prompting"]:
    z += notebook(TEILE / f"originale/W10/{name}.ipynb", f"ZHAW W10 · {name}", False)
for name in ["image_extraction", "video_extraction", "image_generation", "video_generation"]:
    for art in ["example", "tasks"]:
        z += notebook(TEILE / f"originale/W13/{name}_{art}.ipynb", f"ZHAW W13 · {name} ({art})", False)
schreibe("AP01", z)

# ---------------------------------------------------------------- AP02
P1, P3 = WURZEL / "Probepruefungen/AP02_P1_Esports", WURZEL / "Probepruefungen/AP02_P3_Graph_Eval"
daten("Probepruefungen/AP02_P1_Esports", "data_AP02/p1")
daten("Probepruefungen/AP02_P3_Graph_Eval", "data_AP02/p3")

z = [md(START.format(ap="AP02", wochen="Woche 11 + 12", pruefungen="eigene Probeprüfungen P1 «Esports» und P3 «Graph & Eval» (keine offizielle vorhanden)",
                     code="W01–W17 und V01–V25 (ausführen), K01–K41 (API-Code, nur lesen)", originale="alle TODOs der 4 Übungen"))]
z += teil(1, "Musterlösungen AP02")
z += notebook(P1 / "AP02_RAG_Esports_Musterloesung.ipynb", "Probeprüfung P1 «Esports», Musterlösung", True,
              "PROBE P1", pfad("DATA", "data_AP02/p1/data", "chunks.csv"))
z += notebook(P3 / "AP02_Graph_Eval_Musterloesung.ipynb", "Probeprüfung P3 «Graph & Eval», Musterlösung", True,
              "PROBE P3", pfad("DATA", "data_AP02/p3/data", "chunks.csv"))
z += teil(2, "Theorie AP02") + text_teile("AP02_1_Theorie.md")
z += teil(3, "Fehlerkatalog AP02") + text_teile("AP02_2_Fehler_TypB.md")
z += teil("4a", "Code zum Ausführen (W01–W17, V01–V25)") + rezepte("AP02_4_Code_Rezepte.ipynb")
z += teil("4b", "API-Code zum Lesen und Vergleichen (K01–K41)") + rezepte("AP02_3_Code_Sammlung.ipynb", lauf=False)
z += teil(5, "ZHAW-Übungen, alle TODOs gelöst (nur lesen)")
for ordner, name in [("03_W11_LLM_RAG/Original_ZHAW/LLM_Intro", "llm_intro"),
                     ("03_W11_LLM_RAG/Original_ZHAW/RAG_with_vector", "ml2_exercise2"),
                     ("04_W12_RAG_Eval/Original_ZHAW/RAG_and_embeddings", "RAG-and-embeddings"),
                     ("04_W12_RAG_Eval/Original_ZHAW/RAG_graphs_and_eval", "RAG-graphs-and-eval")]:
    z += notebook(WURZEL / ordner / f"{name}_Loesung.ipynb", f"ZHAW · {name}", False)
schreibe("AP02", z)
