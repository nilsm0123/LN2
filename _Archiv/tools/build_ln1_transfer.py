"""Baut die beiden Notebooks von 00_LN1_Transfer aus einer gemeinsamen Vorlage.

    00_LN1_Transfer_Uebungen.ipynb   Aufgaben mit # TODO und erwarteter Ausgabe
    00_LN1_Transfer_Loesungen.ipynb  Lösungen, ausgeführt, mit Musterantworten

Die erwarteten Ausgaben im Übungs-Notebook stammen aus dem ausgeführten
Lösungs-Notebook, die «Ausgabe des fehlerhaften Codes» aus dem tatsächlich
ausgeführten fehlerhaften Code. So stimmen Aufgaben und Lösungen immer überein.

Aufruf (aus dem Repository-Stamm):
    python tools/build_ln1_transfer.py
"""

import contextlib
import io
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

sys.path.insert(0, str(Path(__file__).parent))
from ln1_transfer_inhalt import INHALT, SETUP  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "00_LN1_Transfer"
KERNEL = os.environ.get("LN2_KERNEL", "python3")
PLATZHALTER = "**Deine Antwort / Begründung:**\n\n> [Hier eintragen]"


def fehlerausgabe(code):
    """Führt fehlerhaften Code im Setup-Kontext aus und liefert seine Ausgabe."""
    alt = os.getcwd()
    os.chdir(ORDNER)
    try:
        ns = {}
        exec(SETUP, ns)
        puffer = io.StringIO()
        with contextlib.redirect_stdout(puffer):
            exec(code, ns)
        return puffer.getvalue().rstrip()
    finally:
        os.chdir(alt)


def aufgabentext(e):
    text = e["md"]
    if "faulty" in e:
        for name, code in e["faulty"].items():
            block = f"```python\n{code.strip()}\n```"
            aus = fehlerausgabe(code)
            if aus:
                block += (
                    "\n\nAusgabe des fehlerhaften Codes (nicht das gesuchte "
                    f"Ergebnis):\n\n```text\n{aus}\n```"
                )
            text = text.replace("{{" + name + "}}", block)
    return text


def baue(loesung):
    zellen = []
    for e in INHALT:
        art = e["art"]
        if art == "md":
            zellen.append(new_markdown_cell(e["md"]))
        elif art == "titel":
            zusatz = " (Lösungen)" if loesung else " (Übungen)"
            zellen.append(new_markdown_cell(e["md"].replace("{{ZUSATZ}}", zusatz)))
        elif art == "setup":
            zellen.append(new_code_cell(SETUP))
        elif art == "aufgabe":
            zellen.append(new_markdown_cell(aufgabentext(e)))
            if "ans" in e:
                zellen.append(
                    new_markdown_cell(
                        "**Musterantwort / Begründung:**\n\n" + e["ans"]
                        if loesung
                        else PLATZHALTER
                    )
                )
            codes = e.get("sol" if loesung else "ex", [])
            if isinstance(codes, str):
                codes = [codes]
            for i, c in enumerate(codes):
                zelle = new_code_cell(c.strip())
                zelle.metadata["ln2"] = {"id": e["id"], "nr": i, "exp": e.get("exp", True)}
                zellen.append(zelle)
    nb = new_notebook(cells=zellen)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def ausgabe_text(zelle):
    teile = []
    for o in zelle.get("outputs", []):
        if o["output_type"] == "stream":
            teile.append(o["text"])
        elif o["output_type"] in ("execute_result", "display_data"):
            teile.append(o["data"].get("text/plain", ""))
    return "".join(teile).rstrip()


# 1) Lösungen bauen und ausführen
nb_l = baue(loesung=True)
NotebookClient(
    nb_l, timeout=300, kernel_name=KERNEL, resources={"metadata": {"path": str(ORDNER)}}
).execute()
erwartet = {}
for z in nb_l.cells:
    if z.cell_type == "code" and "ln2" in z.metadata:
        m = z.metadata["ln2"]
        erwartet[(m["id"], m["nr"])] = ausgabe_text(z)

# 2) Übungen bauen und erwartete Ausgaben einsetzen
nb_u = baue(loesung=False)
neu = []
for z in nb_u.cells:
    neu.append(z)
    if z.cell_type == "code" and "ln2" in z.metadata:
        m = z.metadata["ln2"]
        aus = erwartet.get((m["id"], m["nr"]), "")
        if m["exp"] and aus:
            neu.append(
                new_markdown_cell(
                    "<details><summary>Kontrolle: erwartete Ausgabe</summary>\n\n"
                    f"```text\n{aus}\n```\n\n</details>"
                )
            )
nb_u.cells = neu

for nb in (nb_l, nb_u):
    for z in nb.cells:
        z.metadata.pop("ln2", None)
    nb.metadata["kernelspec"]["name"] = "python3"

nbformat.write(nb_l, ORDNER / "00_LN1_Transfer_Loesungen.ipynb")
nbformat.write(nb_u, ORDNER / "00_LN1_Transfer_Uebungen.ipynb")
n = sum(1 for e in INHALT if e["art"] == "aufgabe")
print(f"{n} Aufgaben geschrieben nach {ORDNER}")
