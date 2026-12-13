"""Baut das Spick-Set: pro AP ein md (Theorie, Textfragen) und ein Notebook (Code, Code-Aufgaben).

PRUEFUNG_Nachschlagen/AP01_Theorie.md + AP01_Code.ipynb, AP02 gleich (Daten in data_AP01/, data_AP02/).
Jeder Inhalt steht nur an einem Ort; einzig die Hinweise zu den Prüfungsdaten stehen in beiden.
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
TEXTFRAGE = re.compile(r"## Check your understanding|## Quick self-check|## Final [Rr]eflection|## Pause and compare|"
                       r"\*\*(Musterreflexion|Musterantwort \(Schlussreflexion|Musterbeobachtung|Musterinterpretation|"
                       r"Your observation|Observations|Interpretation)|"
                       r"<details>\s*<summary[^>]*>(Hints for self-check|Self-check hints)")
FOOTER = re.compile(r"python_version\(\)\)|platform\.python_version\(\)")


def sauber(t):
    """Aufgeklappte Lösungen (sonst findet die Suche sie nicht) und Verweise auf die neuen Dateien."""
    t = re.sub(r"<details>\s*<summary[^>]*>(.*?)</summary>", r"**\1**", t, flags=re.S)
    t = t.replace("</details>", "")
    for ap in ("AP01", "AP02"):
        t = re.sub(rf"`{ap}_1_Theorie\.md`", f"`{ap}_Theorie.md`", t)
        t = re.sub(rf"`{ap}_2_Fehler_TypB\.md`", f"`{ap}_Code.ipynb` (Fehlerkatalog)", t)
        t = re.sub(rf"`{ap}_[34]_Code_(Rezepte|Sammlung)\.ipynb`", f"`{ap}_Code.ipynb`", t)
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


def zeilen(code):
    """Codezeilen ohne Leerraum und Kommentare, zum Vergleichen."""
    return {re.sub(r"\s+", "", x.split("  #")[0]) for x in code.splitlines() if x.strip() and not x.strip().startswith("#")}


def notebook(pfad, titel, lauf, pfade=None, pruefung="", schon_da=None):
    """Gibt (Textteil fürs md, Codeteil fürs Notebook) zurück.

    pruefung: Teil A geht ins md, Setup und Teile B und C ins Notebook; der Name steht vor jeder Aufgabe.
    schon_da: {"K01": Zeilen}; Code, der dort vollständig steht, wird nur verwiesen.
    """
    text, code, ersetzt, in_a = [], [], False, False
    for z in nbformat.read(pfad, as_version=4).cells:
        s = z.source.strip()
        if not s or WEG.search(s) and not TEXTFRAGE.match(s) or (
                z.cell_type == "code" and (FOOTER.search(s) or re.match(r"# Your code here\.$|check_\w+\(", s))):
            continue
        if z.cell_type == "markdown":
            if pruefung:
                if re.search(r"(?m)^### A\d ", s):
                    in_a = True
                if re.search(r"(?m)^## Teil B", s):
                    in_a = False
                s = re.sub(r"(?m)^### ([ABC]\d) ", rf"### {pruefung} \1 ", s)
            s = re.sub(r"^# ", "## ", s)
            if s.startswith("## Hinweise zu den Daten"):
                text.append(md(s))
                code.append(md(s))
            elif in_a or TEXTFRAGE.match(s):
                text.append(md(re.split(r"\n\*\*Your answers:\*\*", s)[0]))
            elif s != "---\n## Teil A – Konzeptfragen (12 Punkte)":
                code.append(md(s))
            continue
        assert not in_a, pfad
        if lauf:
            if pfade:
                s, n = re.subn(pfade[0], lambda _: pfade[1], s)
                ersetzt |= n > 0
            code.append(new_code_cell(s))
            continue
        ort = next((k for k, v in (schon_da or {}).items() if zeilen(s) and zeilen(s) <= v and "# TODO" not in s), None)
        code.append(md(f"*Code: siehe **{ort}***" if ort else f"```python\n{s}\n```"))
    assert ersetzt or not pfade, pfad
    kopf = f"---\n# {titel}"
    return ([md(kopf)] + text if text else []), ([md(kopf)] + code if code else [])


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


START_MD = """# {ap} · Theorie und Textfragen ({wochen})

**Für Teil A (Konzeptfragen).** Code, Fehlerkatalog und Code-Aufgaben stehen in `{ap}_Code.ipynb`.

| Teil | Inhalt |
|---|---|
| **TEIL 1** | Gelöste Konzeptfragen aus den Prüfungen: {pruefungen} |
| **TEIL 2** | Theorie mit Musterantworten{w13} |
| **TEIL 3** | Textfragen aus den ZHAW-Übungen mit Antworten |

**Suchen:** Ctrl+F, der erste Treffer ist meist der beste. Begriff unbekannt? Ctrl+F «{index}» → Begriff → Frage.
**Antworten:** beurteilen → **Fachbegriff** → mit den Zahlen
der Aufgabe begründen. Nie wörtlich übernehmen, sondern an die Aufgabe anpassen.

**Erlaubt:** eigene Unterlagen. **Verboten:** generative KI (auch Copilot)."""

START_NB = """# {ap} · Code und Code-Aufgaben ({wochen})

**Für Teil B (Fehler finden) und Teil C (Code ergänzen).** Theorie und Textfragen stehen in `{ap}_Theorie.md`.

| Teil | Inhalt | Hilft bei |
|---|---|---|
| **TEIL 1** | Musterlösungen B und C: {pruefungen} | zuerst hier schauen |
| **TEIL 2** | Fehlerkatalog: Symptom → Fehler → Korrektur | Teil B |
| **TEIL 3** | Code: {code} | Teil C |
| **TEIL 4** | ZHAW-Übungen mit gelöstem Code (nur lesen) | wenn oben nichts passt |

{schnell}

**Suchen:** Ctrl+F; findet er keinen Text, im Suchfeld beim Filter-Symbol «Markdown» aktivieren.

**Ausführen:** zuerst das **Setup des jeweiligen Abschnitts**, denn jeder Abschnitt hat eigene Daten. `KeyError` oder
`NameError`? Dann ist meist das falsche Setup aktiv. «Run All» läuft ohne API-Key durch.

**Einrichten (einmal, vor der Prüfung):** Ordner `PRUEFUNG_Nachschlagen` in VS Code öffnen, im Terminal:
`pip install pandas scikit-learn matplotlib faiss-cpu networkx langchain-text-splitters pypdf ipykernel`"""


def schreibe(ap, text, code):
    nb = new_notebook(cells=code)
    for i, z in enumerate(nb.cells):
        z["id"] = f"{ap.lower()}-{i:04d}"
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": KERNEL}
    NotebookClient(nb, timeout=300, kernel_name=KERNEL, resources={"metadata": {"path": str(ZIEL)}}).execute()
    nb.metadata["kernelspec"]["name"] = "python3"
    nbformat.write(nb, ZIEL / f"{ap}_Code.ipynb")
    inhalt = "\n\n".join(z.source for z in text)
    (ZIEL / f"{ap}_Theorie.md").write_text(inhalt + "\n", encoding="utf-8")
    print(ap, "| md:", len(inhalt) // 1000, "KB | Notebook:", len(code), "Zellen,",
          sum(len(z.source) for z in code) // 1000, "KB")


def fehlerkatalog(ap):
    """Code-Fehler fürs Notebook, reine Denkfehler (W13) fürs md."""
    zellen = text_teile(f"{ap}_2_Fehler_TypB.md")
    denk = [z for z in zellen if z.source.startswith("## Denkfehler")]
    return denk, [z for z in zellen if z not in denk]


def sammeln(paare):
    paare = list(paare)
    return [z for t, _ in paare for z in t], [z for _, c in paare for z in c]


def teil(nr, titel):
    return [md(f"---\n# TEIL {nr} · {titel}")]


SCH1 = '''## Schnellsuche: typische Aufgabe → Nummer (mit Ctrl+F «## R16» usw. springen)

| Aufgabe | Nr. | Aufgabe | Nr. |
|---|---|---|---|
| Input-Tokens, Prompt × Aufrufe | R01 | Kosten pro Million, Input/Output | R02, R03 |
| Prompt länger → Kosten? | R04 | Chat-Verlauf, Tokens je Turn | R05 |
| Tokens zählen (tiktoken) | R06 | Bild-Tokens, Speicher (GB) | R07, M03 |
| Temperatur, Top-p, Softmax | R08 | Label aus Sternen/Skala | R09 |
| Accuracy gegen Gold Label | R11, R12 | Basisrate | R13 |
| Confusion Matrix, Precision, Recall, F1 | R14, R41 | Cohen's Kappa | R15 |
| Konsistenz, `nunique(axis=1) > 1` | R16 | Robustheit, schwierige Fälle | R17 |
| Few-Shot, Test Set, Data Leakage | R18 | Belegzitat `evidence in text` | R19 |
| JSON → Tabelle, `json.loads` | R20, R41 | JSON Schema (enum, required, null) | R21, R22 |
| Prompt-Fehler finden | R23 | Prompt Injection finden/testen | R24, R36 |
| Freitext → Label | R25 | Baseline mit Regex | R26 |
| Antwortzeit, Median, Modellvergleich | R27 | Anonymisieren | R32 |
| Gewichteter Mittelwert | R33 | Extraktion auswerten | R35 |
| Function Calling | R38 | LLM-as-a-Judge prüfen | R40 |
| sortieren, filtern, gruppieren, merge, Regex, explode, Diagramm | **R41** | W13: Kosten Bild/Video | M02, M13 |
| W13: CER, F1 für Listen | M07, M08 | W13: Zeit-Merge `inclusive="left"` | M10 |
| W13: Änderungen `shift()`, Ereignisse | M11, M12 | **Fehler finden (Teil B)** | TEIL 2 «Symptom → Fehler» |'''
SCH2 = '''## Schnellsuche: typische Aufgabe → Nummer (mit Ctrl+F «## V13» usw. springen)

| Aufgabe | Nr. | Aufgabe | Nr. |
|---|---|---|---|
| Dokumente/PDF einlesen | W01, K11 | Chunking, Overlap, chunk_id | W02, K12, K13 |
| Cosine, Normierung, L1/L2 | W03, V04, V26 | Top-k, `argsort` | W04, V26 |
| FAISS bauen, speichern, suchen | V05–V07 | Retriever reparieren (-1, k > ntotal) | V07, K20 |
| Tokenizer, `##`, `▁`, Truncation | V01, V02 | One-Hot vs. Embedding | V03 |
| Schwelle «weiss nicht» | W07, V09 | Kontext mit Quelle, Grounding-Prompt | W08, W09 |
| Verweigerungsquote | W10 | Belegzitat, erfundene Zahlen | W11, W12 |
| Vage Frage, Rewrite, Verlauf | W13, V15, V20 | Modelle mit/ohne Quelle vergleichen | W14 |
| Decision Model, Schwelle, Refusal | W15, V21 | API-Aufrufe der 4 Anbieter | W16, K01–K10 |
| Knowledge Graph bauen, Kanten folgen | V10, V11, V27 | Graph-Filter + Vektorsuche | V12 |
| hit@k, precision@k, recall@k | V13, V14 | Hybrid, HyDE, Reranking | V16–V18 |
| System-/User-/Assistant-Message | V19, V20 | Modell vs. Mensch, Kappa | V22, V26 |
| Evidence Log, vier Verdicts | V23 | Welche Verbesserung wofür? | V25 |
| pandas/NumPy allgemein | **V26** | **Fehler finden (Teil B)** | TEIL 2 «Symptom → Fehler» |'''

# ---------------------------------------------------------------- AP01
OFFIZIELL = WURZEL / "Probepruefungen/AP1_Large_Language_Models"
HR = WURZEL / "02_W10_LLM_Prompting/Uebungspruefung_HR"
daten("Probepruefungen/AP1_Large_Language_Models", "data_AP01/offiziell")
daten("02_W10_LLM_Prompting/Uebungspruefung_HR", "data_AP01/hr")

info = dict(ap="AP01", wochen="Woche 10 + 13", schnell=SCH1, index="Stichwortverzeichnis", pruefungen="offizielle Probeprüfung «WohnWerk», HR-Übungsprüfung",
            code="R01–R41 (W10), M01–M18 (W13, nur zum Verstehen)", w13=", danach Denkfehler aus W13")
p_text, p_code = sammeln([
    notebook(OFFIZIELL / "AP01_Large_Language_Models_Musterloesung.ipynb", "OFFIZIELLE Musterlösung «WohnWerk»", True,
             pfad("EXAM_DIR", "data_AP01/offiziell", "reviews.csv"), "OFFIZIELL"),
    ([md("---\n# OFFIZIELLE Konzeptfragen mit Antworten")] + [md(re.sub(r"^# ", "## ", z.source)) for z in nbformat.read(
        OFFIZIELL / "Lecture_Concept_Fragen_und_Antworten.ipynb", as_version=4).cells], []),
    notebook(HR / "AP01_LLM_Uebungspruefung_HR_Musterloesung.ipynb", "HR-Übungsprüfung, Musterlösung", True,
             pfad("EXAM_DIR", "data_AP01/hr", "kommentare.csv"), "HR-PRÜFUNG")])
# Die W13-Beispiele stecken in M01-M18, darum hier nur die Tasks.
o_text, o_code = sammeln(
    [notebook(TEILE / f"originale/W10/{n}.ipynb", f"ZHAW W10 · {n}", False) for n in [
        "explore_yelp_data", "chat_loop_tokens", "classify_reviews", "extract_information", "local_model",
        "train_language_model", "multimodal_prompting"]]
    + [notebook(TEILE / f"originale/W13/{n}_tasks.ipynb", f"ZHAW W13 · {n}", False) for n in [
        "image_extraction", "video_extraction", "image_generation", "video_generation"]])
denkfehler, fehler = fehlerkatalog("AP01")
schreibe("AP01",
         [md(START_MD.format(**info))] + teil(1, "Gelöste Konzeptfragen AP01") + p_text
         + teil(2, "Theorie AP01") + text_teile("AP01_1_Theorie.md") + denkfehler
         + teil(3, "Textfragen aus den ZHAW-Übungen") + o_text,
         [md(START_NB.format(**info))] + teil(1, "Musterlösungen mit Code AP01") + p_code
         + teil(2, "Fehlerkatalog AP01") + fehler
         + teil(3, "Code AP01 (R01–R41, M01–M18)") + rezepte("AP01_3_Code_Rezepte.ipynb")
         + teil(4, "ZHAW-Übungen mit gelöstem Code (nur lesen)") + o_code)

# ---------------------------------------------------------------- AP02
P1, P3 = WURZEL / "Probepruefungen/AP02_P1_Esports", WURZEL / "Probepruefungen/AP02_P3_Graph_Eval"
daten("Probepruefungen/AP02_P1_Esports", "data_AP02/p1")
daten("Probepruefungen/AP02_P3_Graph_Eval", "data_AP02/p3")

info = dict(ap="AP02", wochen="Woche 11 + 12", w13="", schnell=SCH2, index="Glossar A–Z",
            pruefungen="eigene Probeprüfungen P1 «Esports» und P3 «Graph & Eval» (keine offizielle vorhanden)",
            code="W01–W17 und V01–V27 (ausführen), K01–K41 (API-Code, nur lesen)")
p_text, p_code = sammeln([
    notebook(P1 / "AP02_RAG_Esports_Musterloesung.ipynb", "Probeprüfung P1 «Esports», Musterlösung", True,
             pfad("DATA", "data_AP02/p1/data", "chunks.csv"), "PROBE P1"),
    notebook(P3 / "AP02_Graph_Eval_Musterloesung.ipynb", "Probeprüfung P3 «Graph & Eval», Musterlösung", True,
             pfad("DATA", "data_AP02/p3/data", "chunks.csv"), "PROBE P3")])

k_zeilen, nr = {}, None
for z in nbformat.read(TEILE / "AP02_3_Code_Sammlung.ipynb", as_version=4).cells:
    treffer = re.search(r"(?m)^#+ (K\d\d)\b", z.source)
    nr = treffer[1] if treffer else nr
    if z.cell_type == "code" and nr:
        k_zeilen.setdefault(nr, set()).update(zeilen(z.source))
assert len(k_zeilen) > 30, len(k_zeilen)

o_text, o_code = sammeln(notebook(WURZEL / o / f"{n}_Loesung.ipynb", f"ZHAW · {n}", False, schon_da=k_zeilen) for o, n in [
    ("03_W11_LLM_RAG/Original_ZHAW/LLM_Intro", "llm_intro"),
    ("03_W11_LLM_RAG/Original_ZHAW/RAG_with_vector", "ml2_exercise2"),
    ("04_W12_RAG_Eval/Original_ZHAW/RAG_and_embeddings", "RAG-and-embeddings"),
    ("04_W12_RAG_Eval/Original_ZHAW/RAG_graphs_and_eval", "RAG-graphs-and-eval")])
denkfehler, fehler = fehlerkatalog("AP02")
schreibe("AP02",
         [md(START_MD.format(**info))] + teil(1, "Gelöste Konzeptfragen AP02") + p_text
         + teil(2, "Theorie AP02") + text_teile("AP02_1_Theorie.md") + denkfehler
         + teil(3, "Textfragen aus den ZHAW-Übungen") + o_text,
         [md(START_NB.format(**info))] + teil(1, "Musterlösungen mit Code AP02") + p_code
         + teil(2, "Fehlerkatalog AP02") + fehler
         + teil("3a", "Code zum Ausführen (W01–W17, V01–V27)") + rezepte("AP02_4_Code_Rezepte.ipynb")
         + teil("3b", "API-Code zum Lesen und Vergleichen (K01–K41)") + rezepte("AP02_3_Code_Sammlung.ipynb", lauf=False)
         + teil(4, "ZHAW-Übungen mit gelöstem Code (nur lesen)") + o_code)
