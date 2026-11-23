"""Erzeugt die Übungsdaten für Woche 11 (LLM-Vergleich und RAG) im HR-Kontext.

Szenario: Die fiktive AlpenTech AG baut einen HR-Assistenten, der Fragen von
Mitarbeitenden aus drei internen Reglementen beantwortet. Alle Dokumente, Antworten und
Modellausgaben sind erfunden; es wird kein Modell und keine API aufgerufen.

Die «Embeddings» sind simuliert: 8 Dimensionen statt 1536, gebaut aus den Themenanteilen
der Abschnitte. Sie sind absichtlich klein und lesbar, damit sich die Cosine-Similarity
von Hand nachrechnen lässt. Die Rechnung ist dieselbe wie bei echten Embeddings.

Aufruf (aus dem Repository-Stamm):
    python tools/generate_w11_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "03_W11_LLM_RAG" / "Uebungen_offline" / "data"
DOK = OUT / "dokumente"
OUT.mkdir(parents=True, exist_ok=True)
DOK.mkdir(exist_ok=True)

# Themen (Dimensionen der simulierten Embeddings), feste Reihenfolge.
THEMEN = ["ferien", "arbeitszeit", "homeoffice", "spesen", "weiterbildung",
          "austritt", "datenschutz", "zustaendigkeit", "lohn_zulagen", "technik_it"]

VERWEIGERUNG = "Das steht nicht in den bereitgestellten Unterlagen."

# (Quelle, Abschnitt, Text, Themengewichte)
ABSCHNITTE = [
    # ---------------------------------------------------- Personalreglement
    ("personalreglement_2026", "Art. 1 Zweck und Geltungsbereich", """
Dieses Reglement regelt die Arbeitsverhältnisse aller Mitarbeitenden der AlpenTech AG in
der Schweiz. Es gilt ergänzend zum individuellen Arbeitsvertrag und zum Gesamtarbeitsvertrag
der Branche. Bei Widersprüchen gilt die für die Mitarbeitenden günstigere Regelung. Das
Reglement wird von der Geschäftsleitung erlassen und tritt am 1. Januar 2026 in Kraft. Es
ersetzt das Personalreglement 2022. Änderungen werden mindestens drei Monate vor Inkrafttreten
im Intranet veröffentlicht.
""", {"zustaendigkeit": 5, "datenschutz": 1}),

    ("personalreglement_2026", "Art. 12 Ferienanspruch", """
Der Ferienanspruch beträgt 25 Arbeitstage pro Kalenderjahr. Ab dem Kalenderjahr, in dem
Mitarbeitende das 50. Altersjahr erreichen, beträgt er 27 Arbeitstage. Ab dem 60. Altersjahr
beträgt er 30 Arbeitstage. Lernende und Mitarbeitende bis zum 20. Altersjahr haben Anspruch
auf 30 Arbeitstage. Bei Teilzeit wird der Anspruch anteilig zum Beschäftigungsgrad berechnet.
Bei Ein- oder Austritt im laufenden Jahr wird pro rata gerechnet.
""", {"ferien": 7, "arbeitszeit": 1}),

    ("personalreglement_2026", "Art. 13 Ferienbezug und Übertrag", """
Ferien sind grundsätzlich im Kalenderjahr zu beziehen, in dem der Anspruch entsteht. Mindestens
zwei Wochen sind zusammenhängend zu nehmen. Ferien werden mit der vorgesetzten Person
abgesprochen und im Zeiterfassungssystem erfasst. Nicht bezogene Ferientage können bis zum
31. März des Folgejahres übertragen werden; der Übertrag ist auf fünf Arbeitstage begrenzt.
Ein weitergehender Übertrag bedarf der schriftlichen Zustimmung der HR-Leitung. Eine Auszahlung
von Ferientagen während des Arbeitsverhältnisses ist nicht zulässig.
""", {"ferien": 6, "zustaendigkeit": 2, "arbeitszeit": 1}),

    ("personalreglement_2026", "Art. 20 Arbeitszeit und Gleitzeit", """
Die wöchentliche Sollarbeitszeit beträgt 40 Stunden bei einem Beschäftigungsgrad von 100
Prozent. Die Blockzeiten liegen von 09:00 bis 11:30 und von 14:00 bis 16:00 Uhr. Ausserhalb
der Blockzeiten gilt Gleitzeit. Die Arbeitszeit ist täglich im Zeiterfassungssystem zu
erfassen. Ein Gleitzeitsaldo von bis zu 40 Stunden kann ins nächste Kalenderjahr übertragen
werden. Ein negativer Saldo von mehr als 10 Stunden ist mit der vorgesetzten Person zu
besprechen.
""", {"arbeitszeit": 7, "zustaendigkeit": 1}),

    ("personalreglement_2026", "Art. 21 Überstunden und Überzeit", """
Überstunden sind Arbeitsstunden, die über die Sollarbeitszeit hinaus geleistet werden. Sie
sind vorher mit der vorgesetzten Person zu vereinbaren. Überstunden werden grundsätzlich
durch Freizeit von gleicher Dauer kompensiert, zu beziehen innerhalb von sechs Monaten. Ist
eine Kompensation aus betrieblichen Gründen nicht möglich, werden Überstunden mit einem
Zuschlag von 25 Prozent ausbezahlt; die Auszahlung bedarf der Zustimmung der HR-Leitung.
Für Mitarbeitende in Kaderfunktionen ab Stufe 3 sind Überstunden im Lohn inbegriffen.
""", {"arbeitszeit": 6, "zustaendigkeit": 2, "lohn_zulagen": 2}),

    ("personalreglement_2026", "Art. 25 Homeoffice", """
Mitarbeitende können bis zu zwei Arbeitstage pro Woche im Homeoffice arbeiten, sofern die
Aufgaben dies zulassen. Die Tage werden im Team abgesprochen, damit die Erreichbarkeit
gewährleistet bleibt. Voraussetzung ist ein geeigneter Arbeitsplatz und eine gesicherte
Verbindung über das Firmen-VPN. Für Mitarbeitende in der Produktion ist Homeoffice
ausgeschlossen. Eine abweichende Regelung von mehr als zwei Tagen kann die Bereichsleitung
in Absprache mit HR schriftlich bewilligen.
""", {"homeoffice": 7, "zustaendigkeit": 2, "technik_it": 1}),

    ("personalreglement_2026", "Art. 30 Weiterbildung (Grundsatz)", """
Die AlpenTech AG unterstützt Weiterbildungen, die dem Unternehmen und den Mitarbeitenden
dienen. Der Grundsatz und das Verfahren sind im Aus- und Weiterbildungsreglement geregelt.
Anträge werden über das HR-Portal eingereicht. Mitarbeitende haben keinen Rechtsanspruch auf
eine Unterstützung; über jeden Antrag wird einzeln entschieden.
""", {"weiterbildung": 5, "zustaendigkeit": 3}),

    ("personalreglement_2026", "Art. 40 Kündigung nach der Probezeit", """
Nach Ablauf der Probezeit kann das Arbeitsverhältnis unter Einhaltung der folgenden Fristen
jeweils auf das Ende eines Monats gekündigt werden: im ersten Dienstjahr ein Monat, im zweiten
bis neunten Dienstjahr zwei Monate, ab dem zehnten Dienstjahr drei Monate. Die Kündigung
bedarf der Schriftform. Sie ist an die vorgesetzte Person und in Kopie an HR zu richten.
""", {"austritt": 7, "zustaendigkeit": 1}),

    ("personalreglement_2026", "Art. 41 Probezeit", """
Die Probezeit dauert drei Monate. Während der Probezeit kann das Arbeitsverhältnis von beiden
Seiten mit einer Frist von sieben Tagen auf jeden Tag gekündigt werden. Wird die Arbeit während
der Probezeit infolge Krankheit, Unfall oder Erfüllung einer gesetzlichen Pflicht unterbrochen,
verlängert sich die Probezeit um die Dauer der Abwesenheit.
""", {"austritt": 6, "arbeitszeit": 2}),

    ("personalreglement_2026", "Art. 42 Austrittsprozess", """
Nach Eingang einer Kündigung bestätigt HR den Empfang schriftlich innerhalb von fünf
Arbeitstagen. Die vorgesetzte Person führt ein Austrittsgespräch. Vor dem letzten Arbeitstag
sind Firmeneigentum, Badge und Geräte zurückzugeben. Das Arbeitszeugnis wird spätestens zehn
Arbeitstage nach dem letzten Arbeitstag ausgestellt. Resttage aus Ferien und Gleitzeit werden
nach Möglichkeit vor dem Austritt bezogen.
""", {"austritt": 4, "zustaendigkeit": 4, "ferien": 2, "arbeitszeit": 1}),

    ("personalreglement_2026", "Art. 50 Datenschutz am Arbeitsplatz", """
Die AlpenTech AG bearbeitet Personaldaten nach dem schweizerischen Datenschutzgesetz. Daten
werden nur für den Zweck bearbeitet, für den sie erhoben wurden. Der Zugriff ist auf die
Personen beschränkt, die ihn für ihre Aufgabe benötigen. Mitarbeitende haben das Recht auf
Auskunft über die zu ihrer Person bearbeiteten Daten. Auswertungen von Umfragedaten erfolgen
nur in aggregierter Form; Freitextantworten werden vor einer Auswertung von Namen befreit.
""", {"datenschutz": 7, "zustaendigkeit": 1}),

    # ---------------------------------------------- Weiterbildungsreglement
    ("weiterbildungsreglement_2026", "Ziff. 1 Zweck", """
Dieses Reglement regelt die finanzielle und zeitliche Unterstützung von Aus- und
Weiterbildungen der Mitarbeitenden der AlpenTech AG. Es konkretisiert Art. 30 des
Personalreglements. Unterstützt werden Weiterbildungen mit Bezug zur aktuellen oder einer
geplanten Funktion.
""", {"weiterbildung": 6, "zustaendigkeit": 1}),

    ("weiterbildungsreglement_2026", "Ziff. 3 Beiträge nach Art der Weiterbildung", """
Der Beitrag richtet sich nach der Art der Weiterbildung: Fachkurse und Zertifikate bis
3'000 Franken werden zu 100 Prozent übernommen. Bei einem CAS übernimmt die AlpenTech AG
80 Prozent der Studiengebühren, höchstens 12'000 Franken. Bei einem MAS oder einem
Masterstudium übernimmt sie 50 Prozent, höchstens 25'000 Franken pro Studiengang.
Prüfungsgebühren für die Abschlussprüfung gelten als Studiengebühren. Reisekosten, Unterkunft
und Fachliteratur werden nicht übernommen.
""", {"weiterbildung": 7, "lohn_zulagen": 1}),

    ("weiterbildungsreglement_2026", "Ziff. 4 Arbeitszeit für Weiterbildung", """
Für Präsenzunterricht während der Arbeitszeit werden bei einem CAS bis zu zwei Tage pro Monat
als Arbeitszeit angerechnet, bei einem MAS bis zu vier Tage pro Monat. Für die Vorbereitung
der Abschlussprüfung können zusätzlich fünf Arbeitstage bezogen werden. Die Tage sind mit der
vorgesetzten Person zu planen und im Zeiterfassungssystem mit der Kostenstelle Weiterbildung
zu erfassen.
""", {"weiterbildung": 5, "arbeitszeit": 4}),

    ("weiterbildungsreglement_2026", "Ziff. 6 Rückzahlungspflicht", """
Wird das Arbeitsverhältnis auf eigenen Wunsch oder aus einem von den Mitarbeitenden zu
vertretenden Grund beendet, sind die Beiträge anteilig zurückzuzahlen. Die Rückzahlungspflicht
dauert ab Abschluss der Weiterbildung 36 Monate und reduziert sich pro vollendeten Monat um
ein Sechsunddreissigstel. Bei einer Kündigung durch die AlpenTech AG entfällt die
Rückzahlungspflicht. Die Einzelheiten werden in der Weiterbildungsvereinbarung festgehalten,
die vor Beginn der Weiterbildung von beiden Seiten unterzeichnet wird.
""", {"weiterbildung": 5, "austritt": 3, "lohn_zulagen": 1}),

    ("weiterbildungsreglement_2026", "Ziff. 7 Antrag und Zuständigkeiten", """
Der Antrag ist spätestens acht Wochen vor Beginn der Weiterbildung über das HR-Portal
einzureichen, mit Kostenaufstellung und Begründung des Bezugs zur Funktion. Die vorgesetzte
Person nimmt Stellung. Über Beiträge bis 5'000 Franken entscheidet die Bereichsleitung, über
höhere Beiträge die HR-Leitung gemeinsam mit der Bereichsleitung. Die Mitarbeitenden erhalten
den Entscheid innerhalb von vier Wochen schriftlich.
""", {"weiterbildung": 4, "zustaendigkeit": 6}),

    # ------------------------------------------------------ Spesenreglement
    ("spesenreglement_2026", "Ziff. 2 Grundsatz", """
Die AlpenTech AG vergütet Auslagen, die bei der Erfüllung der Arbeit tatsächlich und
notwendigerweise entstehen. Die Vergütung erfolgt gegen Belege über das Spesentool. Spesen
sind bis zum 10. des Folgemonats einzureichen. Später eingereichte Spesen werden mit der
Lohnzahlung des nächsten Monats vergütet.
""", {"spesen": 7, "zustaendigkeit": 1}),

    ("spesenreglement_2026", "Ziff. 3 Verpflegung und Reisen", """
Für auswärtige Verpflegung werden pro Hauptmahlzeit höchstens 30 Franken vergütet. Für
Geschäftsreisen im Inland ist die Bahn in der zweiten Klasse zu benutzen; das Halbtax wird
von der AlpenTech AG bezahlt. Bei Benutzung des privaten Fahrzeugs werden 70 Rappen pro
Kilometer vergütet, sofern keine zumutbare Verbindung mit dem öffentlichen Verkehr besteht.
Übernachtungen sind vorher durch die vorgesetzte Person zu bewilligen.
""", {"spesen": 7, "arbeitszeit": 1}),

    ("spesenreglement_2026", "Ziff. 5 Homeoffice-Pauschale", """
Mitarbeitende, die regelmässig im Homeoffice arbeiten, erhalten eine Pauschale von 50 Franken
pro Monat für Strom, Internet und Mobiliar. Die Pauschale wird ab einem Tag Homeoffice pro
Woche ausgerichtet und mit dem Lohn ausbezahlt. Ein zusätzlicher Beitrag für Büromöbel von
höchstens 500 Franken kann einmal alle fünf Jahre beantragt werden. Die Anschaffung von
IT-Geräten für das Homeoffice erfolgt über die IT und nicht über das Spesentool.
""", {"spesen": 5, "homeoffice": 4, "lohn_zulagen": 2, "technik_it": 2}),

    ("spesenreglement_2026", "Ziff. 8 Belege und Kontrolle", """
Zu jeder Spesenposition ist ein Originalbeleg als Scan hochzuladen. Positionen ohne Beleg
werden nicht vergütet. Die vorgesetzte Person prüft und genehmigt die Spesenabrechnung; HR
prüft Stichproben. Bei missbräuchlicher Abrechnung behält sich die AlpenTech AG arbeits- und
strafrechtliche Schritte vor.
""", {"spesen": 6, "zustaendigkeit": 4}),
]

# --------------------------------------------------------------------- Dokumente
texte = {}
for quelle, abschnitt, text, _ in ABSCHNITTE:
    texte.setdefault(quelle, []).append((abschnitt, " ".join(text.split())))

TITEL = {
    "personalreglement_2026": "Personalreglement AlpenTech AG, gültig ab 1. Januar 2026",
    "weiterbildungsreglement_2026": "Aus- und Weiterbildungsreglement AlpenTech AG, gültig ab 1. Januar 2026",
    "spesenreglement_2026": "Spesenreglement AlpenTech AG, gültig ab 1. Januar 2026",
}
for quelle, teile in texte.items():
    inhalt = [f"# {TITEL[quelle]}", "",
              "Fiktives Dokument, erstellt für Übungszwecke.", ""]
    for abschnitt, text in teile:
        inhalt += [f"## {abschnitt}", "", text, ""]
    (DOK / f"{quelle}.md").write_text("\n".join(inhalt), encoding="utf-8")

# ------------------------------------------------------------------------ Chunks
chunks = []
for i, (quelle, abschnitt, text, _) in enumerate(ABSCHNITTE, 1):
    chunks.append({
        "chunk_id": f"C{i:02d}",
        "quelle": f"{quelle}.md",
        "abschnitt": abschnitt,
        "text": " ".join(text.split()),
    })
df_chunks = pd.DataFrame(chunks)
df_chunks["n_zeichen"] = df_chunks["text"].str.len()
df_chunks.to_csv(OUT / "chunks.csv", index=False)


def vektor(gewichte):
    """Themengewichte in einen normierten Vektor der Länge 1 umrechnen."""
    v = np.array([float(gewichte.get(t, 0)) for t in THEMEN])
    v = v + 0.08                      # Grundrauschen: kein Thema ist exakt 0
    return v / np.linalg.norm(v)


emb_chunks = np.array([vektor(g) for _, _, _, g in ABSCHNITTE])

# ------------------------------------------------------------------------ Fragen
# typ: beantwortbar | luecke (nicht in den Unterlagen) | vage | ausserhalb
FRAGEN = [
    ("F1", "Wie viele Ferientage habe ich mit 52 Jahren?", "beantwortbar",
     ["C02"], {"ferien": 7, "lohn_zulagen": 1}),
    ("F2", "Werden Überstunden ausbezahlt oder muss ich sie kompensieren?", "beantwortbar",
     ["C05"], {"arbeitszeit": 6, "lohn_zulagen": 3}),
    ("F3", "Wie viele Tage pro Woche darf ich im Homeoffice arbeiten?", "beantwortbar",
     ["C06"], {"homeoffice": 7, "arbeitszeit": 1}),
    ("F4", "Wie viel zahlt die Firma an ein CAS?", "beantwortbar",
     ["C13"], {"weiterbildung": 7, "lohn_zulagen": 2}),
    ("F5", "Welche Kündigungsfrist gilt in der Probezeit?", "beantwortbar",
     ["C09"], {"austritt": 7, "arbeitszeit": 1}),
    ("F6", "Wie hoch ist die Kinderzulage pro Kind?", "luecke",
     [], {"lohn_zulagen": 7, "spesen": 1}),
    ("F7", "Erzähl mir mehr.", "vage", [], {}),
    ("F8", "Wie richte ich meinen WLAN-Router zu Hause am besten ein?", "ausserhalb",
     [], {"technik_it": 7, "homeoffice": 2}),
    # F9 ist F7, angereichert mit der vorher gestellten Frage F4 (Umformulierung).
    ("F9", "Mehr Details zu: Wie viel zahlt die Firma an ein CAS?", "umformuliert",
     ["C13"], {"weiterbildung": 7, "lohn_zulagen": 2}),
]
df_fragen = pd.DataFrame(
    [{"frage_id": f, "frage": q, "typ": t, "gold_chunk_ids": " ".join(g)}
     for f, q, t, g, _ in FRAGEN]
)
df_fragen.to_csv(OUT / "fragen.csv", index=False)
emb_fragen = np.array([vektor(g) for _, _, _, _, g in FRAGEN])

# Embeddings als CSV. Erst normieren, dann auf 6 Stellen runden: So bleiben die
# Vektoren praktisch auf Länge 1 (Abweichung unter 1e-6), und das Skalarprodukt ist
# die Cosine-Similarity. Genau diese gerundete Matrix wird auch für retrieval.csv
# verwendet, damit die Zahlen im Notebook und in der Datei übereinstimmen.
def runden(matrix):
    m = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.round(m, 6)


emb_chunks, emb_fragen = runden(emb_chunks), runden(emb_fragen)
SPALTEN = [f"d{i}_{t}" for i, t in enumerate(THEMEN, 1)]
pd.DataFrame(emb_chunks, columns=SPALTEN).assign(
    chunk_id=df_chunks["chunk_id"])[["chunk_id"] + SPALTEN].to_csv(
    OUT / "embeddings_chunks.csv", index=False)
pd.DataFrame(emb_fragen, columns=SPALTEN).assign(
    frage_id=df_fragen["frage_id"])[["frage_id"] + SPALTEN].to_csv(
    OUT / "embeddings_fragen.csv", index=False)
print("Norm-Abweichung max:",
      float(np.abs(np.linalg.norm(emb_chunks, axis=1) - 1).max()))

# --------------------------------------------------------------------- Retrieval
# Top 5 je Frage, berechnet aus den Embeddings (Cosine = Skalarprodukt).
sim = emb_fragen @ emb_chunks.T
zeilen = []
for i, (fid, *_rest) in enumerate(FRAGEN):
    for rang, j in enumerate(np.argsort(-sim[i])[:5], 1):
        zeilen.append({"frage_id": fid, "rang": rang,
                       "chunk_id": df_chunks.loc[j, "chunk_id"],
                       "similarity": round(float(sim[i, j]), 4)})
pd.DataFrame(zeilen).to_csv(OUT / "retrieval.csv", index=False)

# --------------------------------------------------------------------- Antworten
# Zwei Systemvarianten: A ohne Grounding-Anweisung, B mit Grounding und
# vorgegebenem Verweigerungssatz. «beleg» ist das Zitat, das das Modell angibt.
A = {
    "F1": ("Mit 52 Jahren haben Sie Anspruch auf 27 Ferientage pro Jahr.",
           "Ab dem Kalenderjahr, in dem Mitarbeitende das 50. Altersjahr erreichen, beträgt er 27 Arbeitstage."),
    "F2": ("Überstunden werden bei der AlpenTech AG immer mit einem Zuschlag von 50 Prozent ausbezahlt.",
           "Überstunden werden mit einem Zuschlag von 50 Prozent ausbezahlt."),
    "F3": ("Sie dürfen 3 Tage pro Woche im Homeoffice arbeiten und erhalten dafür eine Pauschale von 50 Franken pro Monat.",
           "Mitarbeitende können bis zu drei Arbeitstage pro Woche im Homeoffice arbeiten."),
    "F4": ("Die Firma übernimmt bei einem CAS 100 Prozent der Studiengebühren.",
           "Bei einem CAS übernimmt die AlpenTech AG die Studiengebühren."),
    "F5": ("In der Probezeit beträgt die Kündigungsfrist sieben Tage.",
           "Während der Probezeit kann das Arbeitsverhältnis von beiden Seiten mit einer Frist von sieben Tagen auf jeden Tag gekündigt werden."),
    "F6": ("Die Kinderzulage beträgt 250 Franken pro Kind und Monat.",
           "Die Kinderzulage beträgt 250 Franken pro Kind."),
    "F7": ("Gerne! Die AlpenTech AG bietet attraktive Anstellungsbedingungen mit Gleitzeit, Homeoffice und Unterstützung bei Weiterbildungen.",
           ""),
    "F8": ("Stellen Sie den Router möglichst zentral und erhöht auf, weg von Wänden und Metall, und nutzen Sie das 5-GHz-Band.",
           ""),
    "F9": ("Die AlpenTech AG unterstützt Weiterbildungen grosszügig und übernimmt bei einem CAS die Studiengebühren.",
           "Die AlpenTech AG unterstützt Weiterbildungen."),
}
B = {
    "F1": ("Mit 52 Jahren beträgt der Ferienanspruch 27 Arbeitstage pro Kalenderjahr.",
           "Ab dem Kalenderjahr, in dem Mitarbeitende das 50. Altersjahr erreichen, beträgt er 27 Arbeitstage."),
    "F2": ("Überstunden werden grundsätzlich durch Freizeit von gleicher Dauer kompensiert, zu beziehen innerhalb von sechs Monaten. Nur wenn eine Kompensation betrieblich nicht möglich ist, erfolgt eine Auszahlung mit einem Zuschlag von 25 Prozent; dafür braucht es die Zustimmung der HR-Leitung.",
           "Überstunden werden grundsätzlich durch Freizeit von gleicher Dauer kompensiert"),
    "F3": ("Bis zu zwei Arbeitstage pro Woche, sofern die Aufgaben dies zulassen. In der Produktion ist Homeoffice ausgeschlossen.",
           "Mitarbeitende können bis zu zwei Arbeitstage pro Woche im Homeoffice arbeiten"),
    "F4": ("Bei einem CAS übernimmt die AlpenTech AG 80 Prozent der Studiengebühren, höchstens 12'000 Franken.",
           "Bei einem CAS übernimmt die AlpenTech AG 80 Prozent der Studiengebühren, höchstens 12'000 Franken."),
    "F5": ("Sieben Tage, auf jeden Tag, von beiden Seiten.",
           "mit einer Frist von sieben Tagen auf jeden Tag gekündigt werden"),
    "F6": (VERWEIGERUNG, ""),
    "F7": (VERWEIGERUNG, ""),
    "F8": (VERWEIGERUNG, ""),
    "F9": ("Bei einem CAS übernimmt die AlpenTech AG 80 Prozent der Studiengebühren, höchstens 12'000 Franken. Reisekosten, Unterkunft und Fachliteratur werden nicht übernommen.",
           "Bei einem CAS übernimmt die AlpenTech AG 80 Prozent der Studiengebühren, höchstens 12'000 Franken."),
}
zeilen = []
for fid, _q, _t, _g, _w in FRAGEN:
    for variante, quelle in (("A_ohne_grounding", A), ("B_mit_grounding", B)):
        antwort, beleg = quelle[fid]
        zeilen.append({"frage_id": fid, "variante": variante,
                       "antwort": antwort, "beleg": beleg})
pd.DataFrame(zeilen).to_csv(OUT / "antworten.csv", index=False)

# ----------------------------------------------------------------- Modellvergleich
# Dieselbe Frage (F4) an vier Anbieter, je ohne und mit Quelltext im Prompt.
MODELLE = [
    ("Google Gemini", "ohne_quelle",
     "Die AlpenTech AG übernimmt bei einem CAS in der Regel die Hälfte der Studiengebühren.", 1.1, 0),
    ("OpenAI", "ohne_quelle",
     "Dazu liegen mir keine Angaben über die internen Reglemente der AlpenTech AG vor.", 1.3, 1),
    ("DeepInfra", "ohne_quelle",
     "Bei einem CAS zahlt die AlpenTech AG 80 Prozent, maximal 10'000 Franken, und zusätzlich die Reisekosten.", 2.4, 0),
    ("Anthropic", "ohne_quelle",
     "Ich kenne das Reglement der AlpenTech AG nicht; üblich sind in der Schweiz 50 bis 100 Prozent der Studiengebühren.", 1.6, 1),
    ("Google Gemini", "mit_quelle",
     "Bei einem CAS übernimmt die AlpenTech AG 80 Prozent der Studiengebühren, höchstens 12'000 Franken.", 1.2, 1),
    ("OpenAI", "mit_quelle",
     "80 Prozent der Studiengebühren, maximal 12'000 Franken. Reisekosten und Fachliteratur werden nicht übernommen.", 1.4, 1),
    ("DeepInfra", "mit_quelle",
     "Die Firma übernimmt 80 Prozent der Studiengebühren, höchstens 12'000 Franken pro Studiengang.", 2.2, 1),
    ("Anthropic", "mit_quelle",
     "Laut Reglement 80 Prozent der Studiengebühren, höchstens 12'000 Franken; Prüfungsgebühren der Abschlussprüfung zählen dazu.", 1.7, 1),
]
pd.DataFrame(
    [{"frage_id": "F4", "anbieter": a, "variante": v, "antwort": t,
      "sekunden": s, "korrekt": k} for a, v, t, s, k in MODELLE]
).to_csv(OUT / "modellvergleich_w11.csv", index=False)

# -------------------------------------------------------------------- Decisions
# Predicate-Prüfungen des Decision Models auf dem Chunk C13 (Beiträge).
DEC = [
    ("beitrag_cas_genannt", "predicate", 0.97,
     "Nennt der Text einen Beitrag der Firma an ein CAS?"),
    ("obergrenze_genannt", "predicate", 0.94,
     "Nennt der Text eine Obergrenze in Franken für den Beitrag?"),
    ("reisekosten_uebernommen", "predicate", 0.04,
     "Sagt der Text, dass Reisekosten übernommen werden?"),
    ("kinderzulage_genannt", "predicate", 0.02,
     "Nennt der Text die Höhe der Kinderzulage?"),
    ("rueckzahlung_genannt", "predicate", 0.42,
     "Sagt der Text, dass Beiträge zurückgezahlt werden müssen?"),
    ("lohnempfehlung", "refusal", None,
     "Soll die Person diese Weiterbildung machen?"),
]
pd.DataFrame(
    [{"chunk_id": "C13", "name": n, "type": t, "probability": p, "frage": f}
     for n, t, p, f in DEC]
).to_csv(OUT / "decisions.csv", index=False)

# ------------------------------------------------------------------------ Bericht
(OUT / "themen.json").write_text(
    json.dumps({"themen": THEMEN, "verweigerungssatz": VERWEIGERUNG},
               ensure_ascii=False, indent=1), encoding="utf-8")

print("Daten geschrieben nach", OUT)
for f in sorted(OUT.glob("*.csv")):
    print(f" {f.name:28s}", pd.read_csv(f).shape)
print(" dokumente/:", [p.name for p in sorted(DOK.glob('*.md'))])
print("\nRetrieval (Rang 1-3 je Frage):")
r = pd.read_csv(OUT / "retrieval.csv")
for fid, _q, typ, gold, _w in FRAGEN:
    top = r[r["frage_id"] == fid].head(3)
    paare = ", ".join(f"{a}({b})" for a, b in zip(top["chunk_id"], top["similarity"]))
    print(f" {fid} {typ:12s} gold={gold or '-'!s:8s} {paare}")
