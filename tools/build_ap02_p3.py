"""Baut die AP02-Probeprüfung P3 «Graph und Evaluation» (Aufgaben und Musterlösung).

Daten zuerst erzeugen: python tools/generate_ap02_p3_data.py
Dann: python tools/build_ap02_p3.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ap02_p3_inhalt import HILFE, I, SETUP  # noqa: E402
from nbbau import baue_paar  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "Probepruefungen" / "AP02_P3_Graph_Eval"
baue_paar(I, SETUP, ORDNER,
          "AP02_Graph_Eval_Aufgaben.ipynb", "AP02_Graph_Eval_Musterloesung.ipynb",
          hilfscode=HILFE,
          platzhalter="**Ihre Antwort / Begründung:**\n\n> [Hier eintragen]")
