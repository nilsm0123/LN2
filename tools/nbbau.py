"""Gemeinsamer Baukasten: erzeugt aus einer Inhaltsliste ein Übungs- und ein Lösungs-Notebook.

- Die erwarteten Ausgaben im Übungs-Notebook stammen aus dem ausgeführten Lösungs-Notebook.
- {{NAME}} im Aufgabentext wird durch fehlerhaften Code samt seiner echten Ausgabe ersetzt.
- {{=ausdruck}} wird im Kontext von Setup (+ Hilfscode) ausgewertet: Zahlen im Text stimmen immer.
"""
import contextlib
import io
import os
import re

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

KERNEL = os.environ.get("LN2_KERNEL", "python3")


class Inhalt:
    def __init__(self):
        self.liste = []

    def md(self, text):
        self.liste.append({"art": "md", "md": text.strip()})

    def setup(self):
        self.liste.append({"art": "setup"})

    def aufgabe(self, id, md, ex=None, sol=None, ans=None, faulty=None, exp=True):
        e = {"art": "aufgabe", "id": id, "md": md.strip(), "exp": exp}
        for k, v in (("ex", ex), ("sol", sol), ("faulty", faulty)):
            if v is not None:
                e[k] = v
        if ans is not None:
            e["ans"] = ans.strip()
        self.liste.append(e)


def baue_paar(inhalt, setup, ordner, datei_ueb, datei_loes, hilfscode="",
              platzhalter="**Deine Antwort / Begründung:**\n\n> [Hier eintragen]",
              kopf_loesung="**Musterantwort / Begründung:**\n\n"):
    alt = os.getcwd()
    os.chdir(ordner)
    try:
        ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(setup, ns)
            exec(hilfscode, ns)

        def werte(text):
            return re.sub(r"\{\{=(.+?)\}\}", lambda m: str(eval(m.group(1), ns)), text)

        def fehlerausgabe(code):
            puffer = io.StringIO()
            with contextlib.redirect_stdout(puffer):
                try:
                    exec(code, dict(ns))
                except Exception as fehler:  # Absturz zeigen statt den Build abzubrechen
                    print(f"{type(fehler).__name__}: {fehler}")
            return puffer.getvalue().rstrip()

        def aufgabentext(e):
            text = e["md"]
            for name, code in e.get("faulty", {}).items():
                block = f"```python\n{code.strip()}\n```"
                aus = fehlerausgabe(code)
                if aus:
                    block += ("\n\nAusgabe des fehlerhaften Codes (nicht das gesuchte "
                              f"Ergebnis):\n\n```text\n{aus}\n```")
                text = text.replace("{{" + name + "}}", block)
            return werte(text)

        def baue(loesung):
            zellen = []
            for e in inhalt.liste:
                if e["art"] == "md":
                    zusatz = " (Lösungen)" if loesung else " (Übungen)"
                    zellen.append(new_markdown_cell(werte(e["md"]).replace("{{ZUSATZ}}", zusatz)))
                elif e["art"] == "setup":
                    zellen.append(new_code_cell(setup))
                else:
                    zellen.append(new_markdown_cell(aufgabentext(e)))
                    if "ans" in e:
                        zellen.append(new_markdown_cell(
                            kopf_loesung + werte(e["ans"]) if loesung else platzhalter))
                    codes = e.get("sol" if loesung else "ex", [])
                    if isinstance(codes, str):
                        codes = [codes]
                    for i, c in enumerate(codes):
                        z = new_code_cell(c.strip())
                        z.metadata["ln2"] = {"id": e["id"], "nr": i, "exp": e["exp"]}
                        zellen.append(z)
            nb = new_notebook(cells=zellen)
            nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                                         "name": "python3"}
            return nb

        def ausgabe(z):
            t = []
            for o in z.get("outputs", []):
                if o["output_type"] == "stream":
                    t.append(o["text"])
                elif o["output_type"] in ("execute_result", "display_data"):
                    t.append(o["data"].get("text/plain", ""))
            return "".join(t).rstrip()

        nb_l = baue(True)
        NotebookClient(nb_l, timeout=300, kernel_name=KERNEL,
                       resources={"metadata": {"path": str(ordner)}}).execute()
        erwartet = {(z.metadata["ln2"]["id"], z.metadata["ln2"]["nr"]): ausgabe(z)
                    for z in nb_l.cells if z.cell_type == "code" and "ln2" in z.metadata}
        nb_u = baue(False)
        neu = []
        for z in nb_u.cells:
            neu.append(z)
            if z.cell_type == "code" and "ln2" in z.metadata:
                m = z.metadata["ln2"]
                aus = erwartet.get((m["id"], m["nr"]), "")
                if m["exp"] and aus:
                    neu.append(new_markdown_cell(
                        "<details><summary>Kontrolle: erwartete Ausgabe</summary>\n\n"
                        f"```text\n{aus}\n```\n\n</details>"))
        nb_u.cells = neu
        for nb in (nb_l, nb_u):
            for z in nb.cells:
                z.metadata.pop("ln2", None)
        nbformat.write(nb_l, os.path.join(ordner, datei_loes))
        nbformat.write(nb_u, os.path.join(ordner, datei_ueb))
        n = sum(1 for e in inhalt.liste if e["art"] == "aufgabe")
        print(f"{n} Aufgaben -> {ordner}")
        return nb_l
    finally:
        os.chdir(alt)
