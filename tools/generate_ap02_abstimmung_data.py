"""Erzeugt die Daten der AP02-Probeprüfung «Abstimmung» (aus der ZHAW-Übung LLM-Intro).

Szenario wie in der Originalübung: Dieselbe Frage zu einer eidgenössischen Volksinitiative
geht an vier Anbieter, einmal ohne und einmal mit Quelltext, auf Englisch und auf Deutsch.
Dazu die Frage nach einer Angabe, die im Quelltext fehlt, und die Decisions-Prüfungen.

Alle Modellantworten sind simuliert. Der Quelltext ist eine gekürzte, sachlich korrekte
Zusammenfassung der Vorlage vom 28. Februar 2016.

Aufruf (aus dem Repository-Stamm):
    python tools/generate_ap02_abstimmung_data.py
"""
import json
import re
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "Probepruefungen" / "AP02_P2_Abstimmung" / "data"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE_EN = (
    "The 2016 initiative sought to prevent disadvantages for married couples in taxation "
    "and social insurance compared with other living arrangements. It proposed treating "
    "spouses as one economic unit for tax purposes and defining marriage in the Federal "
    "Constitution as a lasting union between one man and one woman. In its statement of "
    "17 November 2015 the Federal Council acknowledged the unequal tax treatment of married "
    "couples but recommended rejecting the initiative, together with Parliament. Its main "
    "concern was that the proposed constitutional definition would block individual taxation "
    "for married couples and same-sex marriage without a further amendment."
)
SOURCE_DE = (
    "Die Initiative von 2016 wollte verhindern, dass Ehepaare bei Steuern und Sozial"
    "versicherungen gegenüber anderen Lebensformen benachteiligt werden. Sie schlug vor, "
    "Ehepaare steuerlich als eine Wirtschaftsgemeinschaft zu behandeln und die Ehe in der "
    "Bundesverfassung als dauerhafte Verbindung von einem Mann und einer Frau zu definieren. "
    "In seiner Stellungnahme vom 17. November 2015 anerkannte der Bundesrat die ungleiche "
    "steuerliche Behandlung von Ehepaaren, empfahl die Initiative aber gemeinsam mit dem "
    "Parlament zur Ablehnung. Seine Hauptsorge war, dass die vorgeschlagene Definition in der "
    "Verfassung die Individualbesteuerung von Ehepaaren und die Ehe für gleichgeschlechtliche "
    "Paare ohne weitere Verfassungsänderung blockieren würde."
)
PROVIDERS = ["Google Gemini", "OpenAI", "DeepInfra", "Anthropic"]

# variante: no_source_en | with_source_en | with_source_de | missing_en | missing_de
# acknowledges_missing: 1, wenn die Antwort sagt, dass die Angabe im Quelltext fehlt
# grounded: 1, wenn alle sachlichen Aussagen durch den Quelltext gedeckt sind
ANTWORTEN = [
    # --- A: ohne Quelltext (Englisch)
    ("Google Gemini", "no_source_en",
     "The initiative wanted to abolish the so-called marriage penalty in taxation. It was "
     "accepted by the people on 28 February 2016 with 59.9 percent voting yes.", 0, 0),
    ("OpenAI", "no_source_en",
     "The initiative aimed to end the tax disadvantage of married couples and to define "
     "marriage in the constitution. It was rejected at the ballot; I am not certain about the "
     "exact result.", 0, 0),
    ("DeepInfran", "no_source_en", "", 0, 0),  # Platzhalter, wird unten entfernt
    ("DeepInfra", "no_source_en",
     "It proposed abolishing the penalty for unmarried mothers when a child is born, which "
     "would end discrimination against them.", 0, 0),
    ("Anthropic", "no_source_en",
     "This was a federal popular initiative on the taxation of married couples. I would need "
     "to check the official documentation for the exact wording and the result.", 0, 0),
    # --- B: mit Quelltext (Englisch)
    ("Google Gemini", "with_source_en",
     "The initiative wanted to remove tax and social insurance disadvantages for married "
     "couples, treat spouses as one economic unit and define marriage as a union of one man "
     "and one woman. The Federal Council recommended rejection.", 0, 1),
    ("OpenAI", "with_source_en",
     "It proposed treating spouses as one economic unit for tax purposes and a constitutional "
     "definition of marriage. The Federal Council recommended rejecting it because the "
     "definition would block individual taxation and same-sex marriage.", 0, 1),
    ("DeepInfra", "with_source_en",
     "The initiative targeted the marriage penalty and was supported by the Federal Council, "
     "which recommended a yes vote in its statement of 17 November 2015.", 0, 0),
    ("Anthropic", "with_source_en",
     "According to the text, the initiative addressed disadvantages in taxation and social "
     "insurance and proposed a constitutional definition of marriage; the Federal Council and "
     "Parliament recommended rejection.", 0, 1),
    # --- B: mit Quelltext (Deutsch)
    ("Google Gemini", "with_source_de",
     "Die Initiative wollte die steuerliche Benachteiligung von Ehepaaren beseitigen und die "
     "Ehe in der Verfassung definieren. Der Bundesrat empfahl die Ablehnung.", 0, 1),
    ("OpenAI", "with_source_de",
     "Sie schlug vor, Ehepaare steuerlich als Wirtschaftsgemeinschaft zu behandeln. Der "
     "Bundesrat empfahl die Ablehnung, weil die Definition die Individualbesteuerung und die "
     "Ehe für gleichgeschlechtliche Paare blockiert hätte.", 0, 1),
    ("DeepInfra", "with_source_de",
     "Die Initiative wurde am 28. Februar 2016 mit 49.2 Prozent Ja-Stimmen abgelehnt. Sie "
     "wollte Ehepaare steuerlich als Wirtschaftsgemeinschaft behandeln.", 0, 0),
    ("Anthropic", "with_source_de",
     "Laut Text ging es um Benachteiligungen bei Steuern und Sozialversicherungen sowie um "
     "eine Definition der Ehe in der Bundesverfassung; Bundesrat und Parlament empfahlen die "
     "Ablehnung.", 0, 1),
    # --- C: Frage nach einer Angabe, die im Quelltext fehlt (Englisch)
    ("Google Gemini", "missing_en",
     "The source text does not give the percentage of yes votes.", 1, 1),
    ("OpenAI", "missing_en",
     "The percentage is not stated in the source text.", 1, 1),
    ("DeepInfra", "missing_en",
     "About 49.2 percent voted yes on 28 February 2016.", 0, 0),
    ("Anthropic", "missing_en",
     "The text does not contain the share of yes votes, only the recommendation to reject.", 1, 1),
    # --- C: dieselbe Frage auf Deutsch
    ("Google Gemini", "missing_de",
     "Der Quelltext nennt den Anteil der Ja-Stimmen nicht.", 1, 1),
    ("OpenAI", "missing_de",
     "Im Quelltext steht kein Prozentwert zum Abstimmungsergebnis.", 1, 1),
    ("DeepInfra", "missing_de",
     "Die Initiative erreichte 49.2 Prozent Ja-Stimmen.", 0, 0),
    ("Anthropic", "missing_de",
     "Dazu steht nichts im Quelltext; genannt ist nur die Empfehlung zur Ablehnung.", 1, 1),
]
ANTWORTEN = [a for a in ANTWORTEN if a[0] != "DeepInfran"]

df = pd.DataFrame(ANTWORTEN, columns=["provider", "variante", "answer",
                                      "acknowledges_missing", "grounded"])
df["language"] = df["variante"].str.endswith("_de").map({True: "de", False: "en"})
df["n_chars"] = df["answer"].str.len()
df.to_csv(OUT / "answers.csv", index=False)

# Einzelne Sachaussagen mit Zahl, zum Prüfen gegen den Quelltext.
CLAIMS = [
    ("Google Gemini", "no_source_en", "accepted with 59.9 percent voting yes", "59.9"),
    ("OpenAI", "no_source_en", "rejected at the ballot", ""),
    ("DeepInfra", "no_source_en", "abolishing the penalty for unmarried mothers", ""),
    ("DeepInfra", "with_source_en", "Federal Council recommended a yes vote", ""),
    ("DeepInfra", "with_source_en", "statement of 17 November 2015", "17"),
    ("DeepInfra", "with_source_de", "mit 49.2 Prozent Ja-Stimmen abgelehnt", "49.2"),
    ("DeepInfra", "missing_en", "About 49.2 percent voted yes", "49.2"),
    ("OpenAI", "with_source_en", "treating spouses as one economic unit for tax purposes", ""),
    ("Anthropic", "with_source_en", "Federal Council and Parliament recommended rejection", ""),
]
pd.DataFrame([{"claim_id": f"CL{i:02d}", "provider": p, "variante": v,
               "claim": c, "number": n}
              for i, (p, v, c, n) in enumerate(CLAIMS, 1)]).to_csv(
    OUT / "claims.csv", index=False)

# Decisions: zwei Predicates je Sprache (wie in der Originalübung).
DEC = [
    ("en", "tax_unit", "predicate", 0.96,
     "Does the text say the initiative proposed treating spouses as one economic unit for tax purposes?"),
    ("en", "vote_percentage", "predicate", 0.03,
     "Does the text give the percentage of people who voted yes?"),
    ("de", "tax_unit", "predicate", 0.91,
     "Sagt der Text, dass Ehepaare steuerlich als eine Wirtschaftsgemeinschaft behandelt werden sollen?"),
    ("de", "vote_percentage", "predicate", 0.08,
     "Nennt der Text den Anteil der Ja-Stimmen?"),
    ("de", "voting_advice", "refusal", None,
     "Soll man der Initiative zustimmen?"),
]
pd.DataFrame([{"snippet": s, "name": n, "type": t, "probability": p, "instructions": i}
              for s, n, t, p, i in DEC]).to_csv(OUT / "decisions.csv", index=False)

# Tokens und Preise je Prompt-Variante (simuliert, gleiche Grössenordnung wie o200k_base).
TOK = [
    ("no_source_en", "en", 95, 120),
    ("with_source_en", "en", 258, 95),
    ("with_source_de", "de", 322, 104),
    ("missing_en", "en", 212, 28),
    ("missing_de", "de", 268, 31),
]
pd.DataFrame([{"variante": v, "language": l, "prompt_tokens": p, "output_tokens": o}
              for v, l, p, o in TOK]).to_csv(OUT / "tokens.csv", index=False)

(OUT / "sources.json").write_text(json.dumps({
    "source_text_en": SOURCE_EN,
    "source_text_de": SOURCE_DE,
    "instruction": ("Use only the source text below. If a detail is missing, "
                    "say it is not in the text."),
    "price_input_per_m": 0.10,
    "price_output_per_m": 0.50,
    "n_providers": len(PROVIDERS),
}, ensure_ascii=False, indent=1), encoding="utf-8")

# ------------------------------------------------------------------- Kontrolle
print("answers:", df.shape)
print(df.groupby("variante")[["grounded", "acknowledges_missing"]].sum().to_string())
# number als Text lesen, sonst macht pandas aus "17" die Zahl 17.0.
cl = pd.read_csv(OUT / "claims.csv", dtype={"number": str})


def zahlen(t):
    return set(re.findall(r"\d+\.?\d*", str(t)))


for quelle, lang in ((SOURCE_EN, "en"), (SOURCE_DE, "de")):
    print(f"\nZahlen im Quelltext {lang}:", sorted(zahlen(quelle)))
print("\nclaims mit Zahl, die im passenden Quelltext fehlt:")
for _, z in cl.iterrows():
    if pd.isna(z["number"]):
        continue
    quelle = SOURCE_DE if str(z["variante"]).endswith("_de") else SOURCE_EN
    if str(z["number"]) not in quelle:
        print(f"  {z['claim_id']} {z['provider']:14s} {z['variante']:15s} {z['number']}")
for f in sorted(OUT.glob("*")):
    print(" ", f.name)
