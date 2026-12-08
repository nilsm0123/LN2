"""Baut PRUEFUNG_ohne_Musterloesungen/: das Spick-Set ohne TEIL 1 (Musterlösungen der Probeprüfungen).

Zum Üben bis zur Prüfung, damit man beim Lösen der Probeprüfungen nicht die Lösungen sieht.
Quelle bleibt PRUEFUNG_Nachschlagen/; nach jeder Änderung dort neu ausführen:
    python tools/build_spickset_ohne_loesungen.py
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "PRUEFUNG_Nachschlagen"
DST = ROOT / "PRUEFUNG_ohne_Musterloesungen"

HINWEIS = ("> **Übungsversion ohne Musterlösungen** (bis Sonntag 13.12. zum Lösen der Probeprüfungen). "
           "TEIL 1 mit den Musterlösungen fehlt absichtlich, sonst ist alles identisch mit `PRUEFUNG_Nachschlagen/`. "
           "**An der Prüfung die vollständige Version verwenden.**\n\n")


def md_ohne_teil1(name):
    zeilen = (SRC / name).read_text(encoding="utf-8").splitlines(keepends=True)
    start = next(i for i, z in enumerate(zeilen) if z.startswith("# TEIL 1"))
    ende = next(i for i, z in enumerate(zeilen) if z.startswith("# TEIL 2"))
    # den Trennstrich "---" vor TEIL 1 behalten, TEIL 1 bis vor TEIL 2 (inkl. dessen "---") entfernen
    while ende > start and zeilen[ende - 1].strip() in ("", "---"):
        ende -= 1
    kopf, rest = zeilen[:start], zeilen[ende:]
    while kopf and kopf[-1].strip() in ("", "---"):
        kopf.pop()
    kopf.append("\n")
    text = "".join(kopf).replace("PRUEFUNG_Nachschlagen", "PRUEFUNG_ohne_Musterloesungen")
    text = "\n".join(z for z in text.split("\n") if not z.startswith("| **TEIL 1**"))
    titel, _, body = text.partition("\n")
    return titel + "\n\n" + HINWEIS + body.lstrip("\n") + "".join(rest).lstrip("\n")


def nb_ohne_teil1(name):
    nb = json.loads((SRC / name).read_text(encoding="utf-8"))
    zellen = nb["cells"]
    quelle = lambda c: "".join(c["source"])
    start = next(i for i, c in enumerate(zellen) if "# TEIL 1" in quelle(c))
    ende = next(i for i, c in enumerate(zellen) if "# TEIL 2" in quelle(c))
    kopf = zellen[0]
    text = quelle(kopf).replace("PRUEFUNG_Nachschlagen", "PRUEFUNG_ohne_Musterloesungen")
    text = "\n".join(z for z in text.split("\n") if not z.startswith("| **TEIL 1**"))
    titel, _, body = text.partition("\n")
    kopf["source"] = titel + "\n\n" + HINWEIS + body.lstrip("\n")
    nb["cells"] = [kopf] + zellen[1:start] + zellen[ende:]
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["source"] = quelle(c).replace('"PRUEFUNG_Nachschlagen"', '"PRUEFUNG_ohne_Musterloesungen"')
    return nb, len(zellen[start:ende])


if DST.exists():
    shutil.rmtree(DST)
DST.mkdir()

for name in ["AP01_Theorie.md", "AP02_Theorie.md"]:
    (DST / name).write_text(md_ohne_teil1(name), encoding="utf-8")
for name in ["AP01_Code.ipynb", "AP02_Code.ipynb"]:
    nb, weg = nb_ohne_teil1(name)
    (DST / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(name, "-", weg, "Zellen Musterlösung entfernt")

# Daten: nur was TEIL 2–4 brauchen (ohne Prüfungsdaten offiziell/hr/p1/p3).
shutil.copytree(SRC / "data_AP01", DST / "data_AP01", ignore=shutil.ignore_patterns("offiziell", "hr"))
shutil.copytree(SRC / "data_AP02", DST / "data_AP02", ignore=shutil.ignore_patterns("p1", "p3"))

(DST / "README.md").write_text(
    "# Spick-Set ohne Musterlösungen (Übungsversion)\n\n"
    "Gleicher Inhalt wie `PRUEFUNG_Nachschlagen/`, aber **ohne TEIL 1** (Musterlösungen der Probeprüfungen\n"
    "«WohnWerk», HR-Übungsprüfung, P1 «Esports», P3 «Graph & Eval»).\n\n"
    "- **Bis Sonntag 13.12.:** diesen Ordner öffnen, wenn du eine Probeprüfung löst.\n"
    "- **Nach dem eigenen Versuch:** Lösung im Ordner der Probeprüfung (`Probepruefungen/…_Musterloesung.ipynb`).\n"
    "- **An der Prüfung (14.12.):** `PRUEFUNG_Nachschlagen/` verwenden, dort sind die Musterlösungen als Vorlage dabei.\n\n"
    "Die Teile heissen weiterhin TEIL 2–4, damit die Verweise mit der vollständigen Version übereinstimmen.\n"
    "Neu erzeugen: `python tools/build_spickset_ohne_loesungen.py`\n",
    encoding="utf-8")
print("fertig:", sorted(p.name for p in DST.iterdir()))
