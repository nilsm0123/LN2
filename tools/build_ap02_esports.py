"""Baut die AP02-Probeprüfung «Esports» (Aufgaben und Musterlösung).

Daten zuerst erzeugen: python tools/generate_ap02_esports_data.py
Dann: python tools/build_ap02_esports.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ap02_esports_inhalt import HILFE, I, SETUP  # noqa: E402
from nbbau import baue_paar  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "Probepruefungen" / "AP02_P1_Esports"
baue_paar(I, SETUP, ORDNER,
          "AP02_RAG_Esports_Aufgaben.ipynb", "AP02_RAG_Esports_Musterloesung.ipynb",
          hilfscode=HILFE,
          platzhalter="**Ihre Antwort / Begründung:**\n\n> [Hier eintragen]")
