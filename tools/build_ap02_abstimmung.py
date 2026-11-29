"""Baut die AP02-Probeprüfung «Abstimmung» (Aufgaben und Musterlösung).

Daten zuerst erzeugen: python tools/generate_ap02_abstimmung_data.py
Dann: python tools/build_ap02_abstimmung.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ap02_abstimmung_inhalt import HILFE, I, SETUP  # noqa: E402
from nbbau import baue_paar  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "Probepruefungen" / "AP02_P2_Abstimmung"
baue_paar(I, SETUP, ORDNER,
          "AP02_LLM_Abstimmung_Aufgaben.ipynb", "AP02_LLM_Abstimmung_Musterloesung.ipynb",
          hilfscode=HILFE,
          platzhalter="**Ihre Antwort / Begründung:**\n\n> [Hier eintragen]")
