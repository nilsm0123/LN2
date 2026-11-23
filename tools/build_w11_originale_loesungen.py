"""Erzeugt die Lösungs-Notebooks zu den beiden Original-Übungen von Woche 11.

Die Original-Notebooks bleiben unverändert; die Lösungen entstehen daraus, indem die
TODO-Zellen ersetzt und Erklärungen eingefügt werden.

    Original_ZHAW/LLM_Intro/llm_intro_Loesung.ipynb
    Original_ZHAW/RAG_with_vector/ml2_exercise2_Loesung.ipynb

Hinweis: Diese Notebooks rufen APIs auf und lassen sich hier nicht ausführen (kein
API-Key). Der Lösungscode folgt den Anleitungen in den Markdown-Zellen der Originale.
Die Zahlen in den Erklärungen zum Chunking wurden offline mit den PDFs in data/
nachgerechnet (siehe tools/check_w11_chunks.py).

Aufruf: python tools/build_w11_originale_loesungen.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_markdown_cell

BASIS = Path(__file__).resolve().parents[1] / "03_W11_LLM_RAG" / "Original_ZHAW"

HINWEIS = """> **Lösungsfassung.** Die `TODO`-Zellen sind ausgefüllt, mit einer Erklärung
> darunter. Zuerst selbst versuchen: Die Anleitung über jeder Zelle beschreibt den Code
> Schritt für Schritt.
>
> **Dieses Notebook ist nicht ausgeführt**, weil es API-Keys braucht. Der Code folgt den
> Anleitungen im Notebook, die Ausgaben hängen vom Modell ab. Für die Prüfung zählt, dass
> du das Muster liest und erklären kannst: Im LNW II wird im Notebook kein Modell
> aufgerufen (siehe `../../Uebungen_offline/`).
"""

# ======================================================================= LLM-Intro
LLM = {}

LLM['Implement ask_google")'] = ('''
def ask_google(prompt):
    # 1. Client mit dem API-Key erstellen.
    client = genai.Client(api_key=google_api_key)

    # 2. Prompt an das Modell senden: hier heisst der Parameter contents.
    response = client.models.generate_content(
        model=google_model,
        contents=prompt,
    )

    # 3. Antworttext zurückgeben.
    return response.text
''', """
**Erklärung.** Jeder der vier Anbieter hat eine eigene Schreibweise für dasselbe Muster:
Client erstellen, Prompt senden, Text zurückgeben. Bei Google heisst der Parameter
`contents`, der Text steht in `response.text`.
""")

LLM['Implement ask_openai")'] = ('''
def ask_openai(prompt):
    # 1. Client mit dem API-Key erstellen.
    client = OpenAI(api_key=openai_api_key)

    # 2. Prompt an das Modell senden: bei der Responses API heisst der Parameter input.
    response = client.responses.create(
        model=openai_model,
        input=prompt,
    )

    # 3. Antworttext zurückgeben.
    return response.output_text
''', """
**Erklärung.** Die Responses API von OpenAI nimmt den Prompt als `input` und liefert den
fertigen Text in `response.output_text`. Das ist dasselbe Muster wie in Woche 10; dort kam
zusätzlich `instructions=` (die stabilen Regeln) und `text=` (das JSON Schema) dazu.
""")

LLM['Implement ask_deepinfra")'] = ('''
def ask_deepinfra(prompt):
    # 1. OpenAI-Client mit DeepInfra-Key und DeepInfra-Adresse erstellen.
    client = OpenAI(
        api_key=deepinfra_api_key,
        base_url="https://api.deepinfra.com/v1/openai",
    )

    # 2. Prompt als User-Nachricht senden (Chat Completions).
    response = client.chat.completions.create(
        model=deepinfra_model,
        messages=[{"role": "user", "content": prompt}],
    )

    # 3. Text der ersten Antwort zurückgeben.
    return response.choices[0].message.content
''', """
**Erklärung.** Entscheidend ist `base_url`: Dieselbe Bibliothek spricht damit einen anderen
Anbieter an. Genau so läuft auch ein lokales Modell mit Ollama
(`base_url="http://localhost:11434/v1"`). `choices[0]` ist nötig, weil die Chat
Completions API mehrere Antworten zurückgeben könnte.
""")

LLM['Implement ask_anthropic")'] = ('''
def ask_anthropic(prompt):
    # 1. Client mit dem API-Key erstellen.
    client = anthropic.Anthropic(api_key=anthropic_api_key)

    # 2. Prompt als User-Nachricht senden; max_tokens begrenzt die Ausgabe.
    response = client.messages.create(
        model=anthropic_model,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    # 3. Nur die Blöcke vom Typ "text" behalten und ihren Text sammeln.
    texte = []
    for block in response.content:
        if block.type == "text":
            texte.append(block.text)

    # 4. Mit Zeilenumbruch verbinden und zurückgeben.
    return "\\n".join(texte)
''', """
**Erklärung.** Die Antwort besteht hier aus einer **Liste von Blöcken** statt aus einem
Textfeld. Blöcke anderen Typs (z.B. Denkschritte) werden weggelassen, weil `block.text`
dort nicht sinnvoll ist. Kurzform mit List Comprehension:

```python
return "\\n".join(b.text for b in response.content if b.type == "text")
```

`max_tokens=4096` ist ein **Budget für die Ausgabe**, keine Zielgrösse: Die Länge der
Antwort steuert der Prompt («at most 120 words»). Wird das Budget zu klein gewählt, bricht
die Antwort mitten im Satz ab, und bei JSON-Antworten ist das Ergebnis dann kein gültiges
JSON mehr (vgl. `try`/`except` in Woche 10).
""")

LLM['Implement ask_openai_decisions")'] = ('''
def ask_openai_decisions(source_text):
    # Anfrage direkt als JSON an den Endpunkt senden.
    response = requests.post(
        "https://api.openai.com/v1/decisions",
        headers={"Authorization": f"Bearer {openai_api_key}"},
        timeout=60,
        json={
            "model": "gpt-6-luna",
            "input": source_text,
            "questions": decision_questions,
        },
    )

    # 1. Bei einem Fehler (z.B. falscher Key) eine Fehlermeldung auslösen.
    response.raise_for_status()

    # 2. Liste der Antworten aus der JSON-Antwort zurückgeben.
    return response.json()["answers"]
''', """
**Erklärung.** `requests.post` schickt die Anfrage direkt als JSON, ohne SDK. Der Key steht
im Header (`Bearer`), nie im Code oder im Notebook.

**Was zurückkommt**, ist keine Textantwort, sondern je Frage ein Dictionary mit `name`,
`type` und `probability`. Erwartung für die beiden Fragen:

| Frage | Erwartete Wahrscheinlichkeit | Warum |
|---|---|---|
| `tax_unit` | nahe 1 | Der Quelltext nennt die Ehepaare als eine Wirtschaftsgemeinschaft. |
| `vote_percentage` | nahe 0 | Der Ja-Stimmenanteil steht nicht im Quelltext. |

**Warum das für die Prüfung wichtig ist** (Folien «Generative LLM vs Decision Model»): Ein
generatives Modell schreibt Text und formuliert seine Unsicherheit in Worten («ich bin 90 %
sicher»), ohne dass diese Zahl kalibriert ist. Ein Decision Model vergibt
**Wahrscheinlichkeiten über eine feste Menge erlaubter Antworten**. Das taugt für
Schwellenwerte (z.B. «ab 0.8 automatisch, darunter durch eine Person prüfen»), für
Routing und für Guardrails. Eine Wahrscheinlichkeit ist aber immer noch eine Schätzung des
Modells und kein Beweis: Gegenprüfen am Quelltext bleibt nötig.

Beim Typ `refusal` hat die API die Prüfung abgelehnt und **keine** Wahrscheinlichkeit
geliefert; der Code muss diesen Fall abfangen, statt `answer["probability"]` zu lesen.
""")

# =================================================================== RAG with vector
RAG = {}

RAG["CHUNK_SIZE = None"] = ('''
# TODO 1 gelöst: Chunk-Grösse und Überlappung in Zeichen.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Warum diese Werte?
# Die fünf Berichte haben je rund 4'500 Zeichen und sind in Absätzen von 400 bis 900
# Zeichen geschrieben. Mit 800 Zeichen umfasst ein Chunk meist einen ganzen Absatz, also
# eine zusammenhängende Aussage, und bleibt klein genug, dass bei top_k=3 nicht der halbe
# Bericht in den Prompt kommt. Die Überlappung von 150 Zeichen (rund 19 %) sorgt dafür,
# dass ein Satz an der Schnittstelle in einem der beiden Chunks vollständig steht.
''', """
**Erklärung.** Es gibt keinen einzig richtigen Wert; verlangt ist eine **begründete** Wahl.
Offline nachgerechnet mit den fünf PDFs in `data` (22'678 Zeichen):

| chunk_size | overlap | Chunks total | je Bericht | Länge min/median/max |
|---:|---:|---:|---|---|
| 400 | 50 | 66 | 12–14 | 32 / 363 / 398 |
| **800** | **150** | **36** | **7–8** | **165 / 746 / 798** |
| 1200 | 200 | 26 | 5–6 | 296 / 1134 / 1197 |
| 2000 | 200 | 15 | 3 | 716 / 1933 / 1996 |

**Die Abwägung:**

- **Zu klein** (400): Mehr Chunks, feinere Treffer, aber ein Chunk enthält oft nur den
  halben Gedanken. Dem Modell fehlt Kontext, und bei `top_k=3` reicht der Text nicht für
  eine Antwort.
- **Zu gross** (2000): Jeder Treffer bringt viel Text mit, auch Unpassendes. Das kostet
  Tokens, und Information in der Mitte eines langen Kontexts wird weniger zuverlässig
  genutzt (Woche 10).
- **Überlappung**: Ohne Überlappung kann genau der entscheidende Satz zerschnitten werden.
  Üblich sind 10–20 % der Chunk-Grösse. Die Überlappung muss kleiner als die Chunk-Grösse
  sein, sonst wiederholt sich der Text.

`RecursiveCharacterTextSplitter` schneidet nicht blind nach n Zeichen, sondern versucht
zuerst an Absätzen (`\\n\\n`), dann an Zeilen, dann an Leerzeichen zu trennen. Darum sind
die Chunks unterschiedlich lang und manche deutlich kürzer als das Maximum.
""")

RAG["# TODO 2: run the two retrieval examples"] = ('''
# TODO 2 gelöst: zwei Beispielfragen abfragen und Beobachtung notieren.
TOP_K = 3

q1 = "How did Phantom Signal improve after early losses?"
q2 = "What role did communication protocols play in Neon Assembly's turnaround?"

for query in [q1, q2]:
    print("=" * 80)
    print("Query:", query)
    results = retrieve_chunks(query, top_k=TOP_K)
    for r in results:
        print(f"- {r['chunk_id']} | similarity={r['similarity']:.4f}")
        print(f"  {r['chunk_text'][:180]}...")

# Beobachtung:
# Frage 1 trifft gut: Die Chunks stammen aus phantom_signal und behandeln genau das Thema
# der Frage (Kommunikationsdisziplin, umgebautes Calling, Umgang mit verlorenen Runden).
# Frage 2 trifft nur teilweise: Die Berichte zu Neon Assembly UND zu Midnight Orbit
# sprechen beide von "communication protocols". Weil die Suche nach Bedeutung und nicht
# nach dem Teamnamen sucht, landet mindestens ein Chunk zum falschen Team unter den
# ersten drei, teils mit hoher Ähnlichkeit. Der Wert sagt also, wie ähnlich ein Chunk der
# Frage ist, nicht, ob er sie beantwortet.
''', """
**Erklärung.** Das ist der Kern der Folie «Search for humans is not the same as retrieval
for generation». Bei einer Suche für Menschen genügt ein brauchbares Dokument; die Person
sortiert den Rest selbst aus. Bei RAG wandert **jeder** abgerufene Chunk in den Prompt:
Ein Chunk zum falschen Team ist nicht nur unnütz, er kann die Antwort in die Irre führen.

**Prüfbare Begründung:** «communication protocol» kommt wörtlich in den Berichten 03
(Neon Assembly) und 05 (Midnight Orbit) vor. Ein Embedding stellt Bedeutung dar, nicht
Identität: Für die Frage sind beide Stellen semantisch ähnlich.

**Was dagegen hilft** (zwei genügen als Antwort):

- `top_k` erhöhen und die Chunks vor dem Prompt nach dem Dateinamen filtern (Metadaten).
- Den Teamnamen in die Frage aufnehmen bzw. die Suche auf die passende Quelle einschränken.
- Im Prompt die Quelle je Chunk mitgeben und ein Belegzitat mit Quellenangabe verlangen
  (dann fällt eine Antwort aus dem falschen Bericht auf).
- Einen Mindestwert für die Ähnlichkeit setzen und bei zu dünner Grundlage nicht antworten.
""")

RAG['PROMPT_TEMPLATE = """'] = ('''
# TODO 3 gelöst: Anweisung oberhalb von Context.
PROMPT_TEMPLATE = """
You are a tournament prep assistant for an esports coaching staff.
Give concise, practical advice for coaches. Focus on strategy: communication,
leadership and preparation.

Use only the context below. Do not use outside knowledge and do not invent details.
If the context is insufficient, answer exactly: I don't know based on the provided context.

Context:
{context}

Question:
{question}
"""
''', """
**Erklärung.** Der Grounding-Prompt hat vier Teile, die alle verlangt sind:

| Teil | Im Prompt | Warum |
|---|---|---|
| Rolle | «tournament prep assistant for an esports coaching staff» | legt Zielgruppe und Tonfall fest |
| Aufgabe und Fokus | «concise, practical advice … communication, leadership and preparation» | sonst entscheidet das Modell selbst über Länge und Blickwinkel |
| Grounding | «Use only the context below.» | bindet die Antwort an die freigegebenen Quellen |
| Verweigern | wörtlich «I don't know based on the provided context.» | macht die Antwort maschinell prüfbar |

**Warum der Satz wörtlich vorgegeben wird:** Nur so lässt sich im Code zählen, wie oft das
System verweigert hat (`answer.strip() == "I don't know based on the provided context."`).
Formuliert das Modell jedes Mal anders («Dazu finde ich nichts …»), braucht es wieder eine
Auswertung des freien Texts, genau wie bei den Labels ohne JSON Schema in Woche 10.

`{context}` und `{question}` müssen stehen bleiben, weil `generate_answer()` sie mit
`PROMPT_TEMPLATE.format(context=..., question=...)` füllt. Fehlt eine der beiden Klammern,
kommt die Frage oder der Kontext nie beim Modell an; ein Tippfehler darin löst einen
`KeyError` aus.
""")

RAG["# TODO 4: explain what happened and why."] = ('''
# TODO 4 gelöst: Erklärung der beiden Fehlerfälle.
#
# Vage Frage ("Tell me more."):
#   Die Frage nennt kein Thema, also gibt es nichts Sinnvolles zu suchen. Das Embedding der
#   Frage ist unspezifisch, und die Suche liefert trotzdem drei Chunks: irgendwelche, weil
#   FAISS immer die nächsten Nachbarn zurückgibt und nie "nichts gefunden" meldet. Die
#   Ähnlichkeitswerte sind tief. Antwortet das Modell auf dieser Grundlage, fasst es
#   zufällige Passagen zusammen; richtig wäre der Verweigerungssatz oder eine Rückfrage.
#
# Unpassende Frage ("How can I optimize my home Wi-Fi router placement?"):
#   Zum Thema steht in den fünf Berichten nichts. Auch hier kommen drei Chunks zurück, mit
#   tiefen Werten. Hier zeigt sich, ob der Grounding-Prompt wirkt: Mit der Anweisung
#   "use only the context" und dem vorgegebenen Verweigerungssatz sollte das Modell
#   "I don't know based on the provided context." antworten. Ohne diese Anweisung würde es
#   die Frage aus seinem Trainingswissen beantworten, ganz plausibel und ganz ohne Quelle.
''', """
**Erklärung.** Beide Fälle zeigen dieselbe Eigenschaft: **Die Suche verweigert nie.**
`faiss_index.search()` liefert immer `k` Treffer, auch wenn kein einziger passt. Die
Entscheidung «dafür habe ich keine Grundlage» muss das System selbst treffen, an zwei
Stellen:

1. **Vor dem Prompt, im Code:** Liegt der höchste Ähnlichkeitswert unter einer Schwelle,
   wird gar nicht generiert.

   ```python
   retrieved = retrieve_chunks(frage, top_k=3)
   if not retrieved or retrieved[0]["similarity"] < 0.30:
       antwort = "I don't know based on the provided context."
   ```

   Die Schwelle ist ein Erfahrungswert und muss an eigenen Fragen geprüft werden.

2. **Im Prompt:** der vorgegebene Verweigerungssatz aus TODO 3.

**Der Unterschied zwischen den beiden Fällen:** Die vage Frage ist ein Problem der
**Frage** und wird durch Rückfrage oder Umformulieren gelöst (TODO 5). Die unpassende
Frage ist ein Problem der **Abdeckung**: Die Antwort steht in keiner freigegebenen Quelle,
und die einzige richtige Antwort ist die Verweigerung.
""")

RAG["# TODO 5: implement this function."] = ('''
# TODO 5 gelöst: vage Fragen mit der vorherigen Frage anreichern.
def rewrite_query_if_vague(query: str, last_user_query: str):
    vague_patterns = ["tell me more", "more", "what about that", "and this"]

    # 1. Vereinheitlichen: klein, ohne Rand-Leerzeichen, ohne Satzzeichen am Ende.
    normalisiert = query.lower().strip().rstrip(".?!")

    # 2. Passt die Frage auf ein Muster, die vorherige Frage als Thema mitgeben.
    if normalisiert in vague_patterns:
        return f"Provide more details about: {last_user_query}"

    # 3. Sonst die Frage unverändert zurückgeben.
    return query
''', """
**Erklärung.** `"Tell me more."` wird zu `"tell me more"` und passt damit auf das Muster.
Ohne `.lower()`, `.strip()` und `.rstrip(".?!")` schlägt der Vergleich fehl, obwohl die
Frage gemeint ist: genau die Bereinigung von Labels aus Woche 10.

Für `"And this?"` → `"and this"` greift ebenfalls ein Muster, und die Suche erhält statt
einer leeren Frage den Satz `Provide more details about: Why did Vector Praetorians
simplify their strategy book?`. Damit findet sie die Chunks zum richtigen Team, und die
Antwort wird konkret statt beliebig.

**Grenze des Verfahrens** (gehört in die Antwort): Der Vergleich prüft auf **genaue**
Übereinstimmung mit einer kurzen Liste. `"Tell me a bit more"`, `"Und sonst?"` oder
`"What else?"` fallen durch und bleiben unverändert. Ausserdem ist «mehr zum letzten
Thema» nur eine Vermutung: Wer nach `"Tell me more."` eigentlich etwas anderes meint,
bekommt eine Antwort zur falschen Frage, ohne dass das auffällt. Robuster wären
Teilstring-Prüfungen (`any(p in normalisiert for p in vague_patterns)`), eine Rückfrage an
die Person oder ein Modellaufruf, der aus Verlauf und Frage eine eigenständige Frage
formuliert.
""")

RAG["# TODO 5: compare the previews above."] = ('''
# TODO 5 gelöst: Vergleich der beiden Antworten.
#
# Vergleich: Ohne Umformulierung sucht das System mit "Tell me more." bzw. "And this?" und
# bekommt Chunks mit tiefer Ähnlichkeit, aus beliebigen Berichten; die Antwort ist
# allgemein oder der Verweigerungssatz. Mit Umformulierung steht das Thema der vorherigen
# Frage in der Suche, die Chunks stammen aus dem richtigen Bericht (Midnight Orbit bzw.
# Vector Praetorians), und die Antwort nennt konkrete Massnahmen dieses Teams.
#
# Verbleibende Grenze: Erkannt werden nur die vier Formulierungen in vague_patterns, und
# zwar nur bei genauer Übereinstimmung. Zudem wird unterstellt, dass sich die Nachfrage auf
# die letzte Frage bezieht; bei einem Themenwechsel führt das zu einer Antwort zum falschen
# Thema. Die Umformulierung verbessert die Suche, nicht die Qualität der Quellen.
''', "")

RAG["Your reflection: ..."] = (None, """
**Musterantwort (Schlussreflexion).**

1. **Was hat am besten funktioniert?** Die Kombination aus Chunks von rund 800 Zeichen und
   einem Grounding-Prompt mit vorgegebenem Verweigerungssatz. Bei klar formulierten Fragen
   zu einem genannten Team waren die abgerufenen Passagen passend und die Antworten durch
   den Text gedeckt.
2. **Der grösste Fehlerfall:** Treffer aus dem falschen Bericht. Weil die Suche nach
   Bedeutung geht, liefert sie bei «communication protocols» auch Passagen des Teams mit
   demselben Thema. Ein hoher Ähnlichkeitswert bedeutet nicht, dass die Passage die Frage
   beantwortet.
3. **Die wichtigste Entscheidung:** das Grounding, also die Anweisung, nur den Kontext zu
   verwenden, und der wörtliche Verweigerungssatz. Erst damit wird aus einer flüssigen
   Antwort eine überprüfbare. Gleich dahinter die Chunk-Grösse, weil sie bestimmt, ob eine
   gefundene Passage genug Zusammenhang enthält.
4. **Grenze bei lückenhaften oder einseitigen Berichten:** RAG antwortet aus den
   bereitgestellten Quellen. Fehlt ein Thema, kann die Antwort nur verweigern; sind die
   Berichte einseitig geschrieben, gibt das System diese Einseitigkeit flüssig und mit
   Quellenangabe wieder und wirkt dadurch belegt. Grounding macht Antworten
   nachvollziehbar, nicht wahr: Die Qualität der Quellen bleibt eine inhaltliche Frage, die
   nur Menschen beurteilen können.
""")


def patch(pfad, ziel, ersetzungen, titel_zusatz):
    nb = nbformat.read(pfad, as_version=4)
    neu = []
    getroffen = set()
    for z in nb.cells:
        s = "".join(z.source)
        passend = [k for k in ersetzungen if k in s]
        treffer = max(passend, key=len) if passend else None
        if treffer is None:
            neu.append(z)
        else:
            getroffen.add(treffer)
            code, erklaerung = ersetzungen[treffer]
            if code is not None:
                z.source = code.strip()
                z.outputs, z.execution_count = [], None
                neu.append(z)
            else:
                neu.append(z)
            if erklaerung:
                neu.append(new_markdown_cell(erklaerung.strip()))
        if z is nb.cells[0]:
            neu.append(new_markdown_cell(HINWEIS.strip() + titel_zusatz))
    fehlt = set(ersetzungen) - getroffen
    if fehlt:
        raise SystemExit(f"Nicht gefunden in {pfad.name}: {fehlt}")
    nb.cells = neu
    nbformat.write(nb, ziel)
    print(f"{len(ersetzungen)} Lösungen -> {ziel.relative_to(BASIS.parents[1])}")


patch(BASIS / "LLM_Intro" / "llm_intro.ipynb",
      BASIS / "LLM_Intro" / "llm_intro_Loesung.ipynb", LLM,
      "\n>\n> Gelöst: die vier API-Funktionen und `ask_openai_decisions`.")
patch(BASIS / "RAG_with_vector" / "ml2_exercise2.ipynb",
      BASIS / "RAG_with_vector" / "ml2_exercise2_Loesung.ipynb", RAG,
      "\n>\n> Gelöst: alle fünf TODOs und die Schlussreflexion. Die Schritte 1 und 2 "
      "(PDFs lesen, Chunking) laufen **ohne** API-Key; ab Schritt 3 braucht es einen Key.")
