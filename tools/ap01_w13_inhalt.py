"""Teil W13 (M01-M18) für PRUEFUNG_Nachschlagen/AP01_3_Code_Rezepte.ipynb.

Wird von build_ap1_rezepte.py importiert. lauf() = lauffähige Zelle ohne Key,
code() = Code mit API, erscheint als Text zum Lesen.
"""
import nbformat as nbf

Z = []


def md(t):
    Z.append(nbf.v4.new_markdown_cell(t.strip()))


def lauf(t):
    Z.append(nbf.v4.new_code_cell(t.strip()))


def code(t):
    md("*Nur lesen (API):*\n\n```python\n" + t.strip() + "\n```")


UEBERSICHT = [
    ('M01', 'Ein Bild an das VLM schicken', 'input_text, image_to_input, responses.create, content'),
    ('M02', 'Kosten eines Aufrufs (OFFLINE)', 'usage, input_tokens, output_tokens, pro Million'),
    ('M03', 'Bild-Tokens aus Patches (OFFLINE)', 'Patches, 32 px, 16 px, ViT, detail low'),
    ('M04', 'Festes Antwortformat (Pydantic)', 'BaseModel, Literal, list[str], None, null, unreadable'),
    ('M05', 'Viele Bilder → Tabelle', 'Schleife, row["file"], DataFrame, JSONL'),
    ('M06', 'Bewerten gegen Handlabels', 'merge, suffixes, _pred, _ref, accuracy_score'),
    ('M07', 'CER für Text (OFFLINE)', 'jiwer, Character Error Rate, Levenshtein, fillna'),
    ('M08', 'F1 für Listen (OFFLINE)', 'Precision, Recall, Objekte, Set'),
    ('M09', 'Video: Frames und Beschreibung', 'video_info, extract_frames, fps, t'),
    ('M10', 'Video: Transkript und Zusammenführen', 'Whisper, Segmente, between, inclusive="left"'),
    ('M11', 'Änderungen erkennen (OFFLINE)', 'shift, Wechsel, changed'),
    ('M12', 'Frames → Ereignisse, Toleranz (OFFLINE)', 'Ereignis, Start, Ende, Toleranz, groupby'),
    ('M13', 'Kosten eines Videos schätzen (OFFLINE)', 'Frames, Tokens pro Frame, Audio'),
    ('M14', 'Robuste Aufrufe: Retry und Backoff', '429, RateLimitError, time.sleep, Logging'),
    ('M15', 'Bild-Embeddings: Duplikate, Ausreisser', 'CLIP, clip-ViT-B-32, cos_sim, 0.95'),
    ('M16', 'Prompt aus Bausteinen (Bildgenerierung)', 'Subjekt, Setting, Licht, Komposition, ein Baustein'),
    ('M17', 'Generierte Bilder bewerten', 'Rating, ja/nein, matches, reason'),
    ('M18', 'Szene planen und Figur prüfen (Video)', 'Storyboard, Character Sheet, match/differs/not visible'),
]

md("""
---
## M01 · Ein Bild an das VLM schicken (API)

Eine Anfrage ist eine **Message** mit einer **Liste von Teilen**: ein Textteil und ein Bildteil.
`image_to_input()` macht aus der Bilddatei so einen Teil (Base64).
""")
code("""
from openai import OpenAI

client = OpenAI()  # liest OPENAI_API_KEY

content = [
    {"type": "input_text", "text": "Describe this image in two sentences."},
    image_to_input(DATA / "images" / "lake.jpg"),
]
response = client.responses.create(
    model=MODEL,                                  # gpt-6-luna
    input=[{"role": "user", "content": content}],
    reasoning={"effort": "none"},                 # kein Extra-Denken: schneller, günstiger
)
print(response.output_text)
""")

md("""
---
## M02 · Kosten eines Aufrufs (OFFLINE)

Jede Antwort meldet ihre Tokens in `response.usage`. Bezahlt wird **pro 1 Million Tokens**, getrennt für Input
(Frage **und Bild**) und Output (Antwort, teurer).
""")
lauf("""
price_in, price_out = 0.10, 0.50          # USD pro 1 Mio. Tokens (gpt-6-luna)
tokens_in, tokens_out = 1_300, 60          # sonst: response.usage.input_tokens / .output_tokens

cost = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
print(f"{tokens_in} + {tokens_out} Tokens = USD {cost:.6f} – für 1'000 Bilder: USD {cost * 1000:.2f}")
""")

md("""
---
## M03 · Bild-Tokens aus Patches (OFFLINE)

W10: Patches à **32 × 32 px**, × 1.2 (gpt-6-astra); `detail="low"` ≈ 308 Tokens.
W13 (ViT): Bild **224 × 224**, Patches **16 × 16** → 14 × 14 = **196 Tokens**, jeder Patch 16·16·3 = 768 Zahlen.
""")
lauf("""
import math

def patches(breite, hoehe, patch=32):
    return math.ceil(breite / patch) * math.ceil(hoehe / patch)

p = patches(1024, 1024, 32)
print("W10: Patches", p, "→ Tokens ≈", round(p * 1.2))      # 1024 → 1229
print("ViT: Patches", patches(224, 224, 16))                 # 196
print("Zahlen pro Patch:", 16 * 16 * 3)                       # 768
print("Bildgrösse als Tensor:", (512, 512, 3), "→ Zahlen:", 512 * 512 * 3)
print("Video 8 s × 24 fps:", 8 * 24, "Frames")
""")

md("""
---
## M04 · Festes Antwortformat mit Pydantic (API)

Eine Python-Klasse legt die Felder fest (wie ein **JSON Schema**). `Literal[...]` = erlaubte Werte (`enum`),
`str | None` erlaubt `null`. Im Prompt: `null` = kein Text, `[unreadable]` = Text da, aber nicht lesbar.
""")
code("""
class ImageRecord(BaseModel):
    scene: Literal["lake", "parking lot", "alpine pasture", "city street"]
    people_count: int
    text_in_image: str | None          # None -> null


PROMPT = \"\"\"
Pick the scene from the list.
Count the visible people.
Copy the most prominent text. Use null if there is no text.
Use [unreadable] if the text cannot be read.
\"\"\"

answer = ask(PROMPT, ImageRecord, [DATA / "images" / "street.jpg"])   # -> dict
answer
""")

md("""
**Variante Beobachtung/Interpretation trennen** (Theorie H3): getrennte Felder, `unknown` erlauben.
""")
code("""
class Observation(BaseModel):
    observed: list[str]                               # sichtbar
    inferred: str | None                              # vom Modell gefolgert
    location: Literal["known", "unknown"]             # unbekanntes ehrlich angeben
""")

md("""
---
## M05 · Viele Bilder → Tabelle (API)

**Eine Zeile pro Bild.** Den Dateinamen setzt man **selbst** (das Modell könnte ihn falsch schreiben).
""")
code("""
files = ["parking.jpg", "sheep.jpg", "street.jpg"]

rows = []
for name in files:
    row = ask(PROMPT, ImageRecord, [DATA / "images" / name])
    row["file"] = name
    rows.append(row)

extracted = pd.DataFrame(rows)
extracted.to_json("extracted.jsonl", orient="records", lines=True)   # JSONL: eine Zeile pro Datensatz
""")

md("""
---
## M06 · Bewerten gegen Handlabels (OFFLINE mit Beispieldaten)

`merge` über `file`; gleiche Spaltennamen bekommen `_pred` (Modell) und `_ref` (Handlabel).
**Pro Feld** bewerten – der Durchschnitt versteckt das schwache Feld.
""")
lauf("""
extracted = pd.DataFrame({
    "file": ["parking.jpg", "sheep.jpg", "street.jpg"],
    "scene": ["parking lot", "alpine pasture", "city street"],
    "people_count": [2, 0, 3],
    "text_in_image": ["P Visitors", None, "Bäckerei Muller"],
})
labels = pd.DataFrame({
    "file": ["parking.jpg", "sheep.jpg", "street.jpg"],
    "scene": ["parking lot", "alpine pasture", "city street"],
    "people_count": [2, 1, 4],
    "text_in_image": ["P Visitors", None, "Bäckerei Müller"],
})

scores = extracted.merge(labels, on="file", suffixes=("_pred", "_ref"))
print("scene accuracy:", accuracy_score(scores["scene_ref"], scores["scene_pred"]))
print("people accuracy:", round(accuracy_score(scores["people_count_ref"], scores["people_count_pred"]), 2))
""")

md("""
---
## M07 · CER für Text (OFFLINE)

**CER = nötige Zeichenänderungen ÷ Zeichen der Referenz**, tiefer ist besser. Nur Bilder **mit Referenztext**;
fehlender Modelltext zählt als `""`. In der Übung: `jiwer.cer(referenzen, modelltexte)` – **Referenz zuerst**.
Hier ohne `jiwer` nachgerechnet (Levenshtein-Distanz).
""")
lauf("""
def levenshtein(a, b):
    zeile = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        neu = [i]
        for j, cb in enumerate(b, 1):
            neu.append(min(zeile[j] + 1, neu[j - 1] + 1, zeile[j - 1] + (ca != cb)))
        zeile = neu
    return zeile[-1]

scores = pd.DataFrame({"text_in_image_ref": ["P Visitors", None, "Bäckerei Müller"],
                       "text_in_image_pred": ["P Visitors", None, "Bäckerei Muller"]})
with_text = scores[scores["text_in_image_ref"].notna()]
refs = list(with_text["text_in_image_ref"])
preds = list(with_text["text_in_image_pred"].fillna(""))

cer = sum(levenshtein(r, p) for r, p in zip(refs, preds)) / sum(len(r) for r in refs)
print("CER:", round(cer, 3))
print("Muller vs. Müller:", round(levenshtein("Müller", "Muller") / len("Müller"), 2))

# In der Übung:
# import jiwer
# cer = jiwer.cer(refs, preds)
""")

md("""
---
## M08 · F1 für Listen (OFFLINE)

Für Felder wie `objects`: **Precision** = richtige ÷ genannte, **Recall** = richtige ÷ tatsächliche,
**F1** = harmonisches Mittel.
""")
lauf("""
def f1_liste(pred, ref):
    pred, ref = set(pred), set(ref)
    richtig = len(pred & ref)
    if richtig == 0:
        return 0.0
    precision = richtig / len(pred)
    recall = richtig / len(ref)
    return 2 * precision * recall / (precision + recall)

print(round(f1_liste(["helm", "weste", "brille"], ["helm", "weste", "handschuhe"]), 2))   # 0.67
""")

md("""
---
## M09 · Video: Frames und Beschreibung (API)

`extract_frames()` behält **einen Frame pro Sekunde**; `t` = Zeit in Sekunden.
""")
code("""
video_path = DATA / "videos" / "ueli_scene3_talk.mp4"
print(video_info(video_path))          # fps, Anzahl Frames, Dauer
paths = extract_frames(video_path)     # 1 Frame pro Sekunde

PROMPT = "Describe this video frame in one short sentence. Does Ueli look toward the camera?"
rows = []
for t in range(len(paths)):
    rows.append({"t": t, "description": describe(PROMPT, paths[t])})
frames = pd.DataFrame(rows)


# Variante der Übung (sky_change): feste Felder pro Frame statt freier Text
class FrameRecord(BaseModel):
    sky: Literal["pale", "light pink", "deep pink"]
    oars_in_water: bool


rows = []
for t in range(len(paths)):
    row = ask(PROMPT, FrameRecord, [paths[t]])
    row["t"] = t
    rows.append(row)
frames = pd.DataFrame(rows)

# So holt die Übung die Frames aus dem Video (OpenCV)
cap = cv2.VideoCapture("clip.mp4")
for t in range(8):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)     # zur Sekunde t springen (Millisekunden!)
    ok, frame = cap.read()
""")

md("""
---
## M10 · Video: Transkript und Zusammenführen (OFFLINE mit Beispieldaten)

**Whisper** liefert **Segmente** mit `start`, `end`, `text`. Ein Frame bekommt den Text, wenn
**`start ≤ t < end`** → `between(..., inclusive="left")`. Mit dem Standard (`"both"`) gehörte ein Frame an der
Grenze zu zwei Segmenten.
""")
lauf("""
frames = pd.DataFrame({"t": range(8)})
speech = pd.DataFrame({
    "start": [0.2, 1.9, 5.0],
    "end":   [0.8, 4.6, 7.0],
    "text":  ["Lueg, Bruno", "de Näbel gaht ewäg", "chumm, mir gönd"],
})

frames["said"] = ""
for segment in speech.itertuples():
    inside = frames["t"].between(segment.start, segment.end, inclusive="left")
    frames.loc[inside, "said"] = segment.text
print(frames)   # «Lueg, Bruno» (0.2–0.8 s) fällt zwischen Frame 0 und 1 → Transkript separat behalten

# Whisper-Aufruf in helper.transcribe():
# client.audio.transcriptions.create(model="whisper-1", file=audio,
#     response_format="verbose_json", timestamp_granularities=["segment"])
""")

md("""
---
## M11 · Änderungen erkennen (OFFLINE)

Jeden Wert mit dem **vorherigen** vergleichen: `.shift()` schiebt die Spalte um eine Zeile nach unten.
""")
lauf("""
frames = pd.DataFrame({"t": range(6),
                       "sky": ["pale", "pale", "light pink", "light pink", "deep pink", "deep pink"]})
changed = frames["sky"] != frames["sky"].shift()
changes = frames.loc[changed, ["t", "sky"]]
print(changes)      # erste Zeile ist immer True (kein Vorgänger)
""")

md("""
---
## M12 · Frames → Ereignisse, Bewertung mit Toleranz (OFFLINE)

Frame-Labels (0/1 pro Sekunde) zu **Ereignissen** `[start, end)` zusammenfassen; Treffer, wenn Start **und** Ende
innerhalb der **Toleranz** (±1 s) der Referenz liegen. **Ereignisse bewerten, nicht Frames.**
""")
lauf("""
frames = pd.DataFrame({"t": range(8), "faces_camera": [0, 0, 1, 1, 1, 0, 0, 0]})

block = (frames["faces_camera"] != frames["faces_camera"].shift()).cumsum()
events = (frames[frames["faces_camera"] == 1]
          .groupby(block)["t"].agg(start="min", end="max")
          .assign(end=lambda d: d["end"] + 1))          # Ende exklusiv
print(events)        # start 2, end 5 → [00:02, 00:05), Dauer 3 s

referenz = {"start": 2, "end": 6}
toleranz = 1
e = events.iloc[0]
treffer = abs(e["start"] - referenz["start"]) <= toleranz and abs(e["end"] - referenz["end"]) <= toleranz
print("Treffer:", treffer)
""")

md("""
---
## M13 · Kosten eines Videos schätzen (OFFLINE)

Folie W13: 8 Frames × 1'500 Tokens × 0.10 USD/Mio. ≈ 0.001 USD Bild-Input, plus Antworten und Audio.
Hebel: **Anzahl Frames**, **Bildgrösse/detail**, **Antwortlänge**.
""")
lauf("""
frames_n, tokens_pro_frame, tokens_antwort = 8, 1_500, 200
price_in, price_out = 0.10, 0.50
audio_minuten, price_audio = 8 / 60, 0.006

bild = frames_n * tokens_pro_frame * price_in / 1_000_000
antwort = frames_n * tokens_antwort * price_out / 1_000_000
audio = audio_minuten * price_audio
print(f"Bild {bild:.4f} + Antwort {antwort:.4f} + Audio {audio:.4f} = USD {bild + antwort + audio:.4f}")
print("10 Min. bei 25 fps:", 10 * 60 * 25, "Frames – darum auswählen")
""")

md("""
---
## M14 · Robuste Aufrufe: Retry mit Backoff (API)

Fehler einplanen: **429 Rate Limit**, Timeout, ungültiges JSON. Warten 1, 2, 4, 8, 16 s; **loggen** (Prompt, Modell,
Rohantwort), aber **keine Personendaten**.
""")
code("""
from openai import APITimeoutError, RateLimitError

for attempt in range(5):
    try:
        r = call_api(frame, timeout=30)
        break
    except (RateLimitError, APITimeoutError):
        time.sleep(2 ** attempt)          # 1, 2, 4, 8, 16 s
else:
    r = None                              # nach 5 Versuchen: Fehlschlag sichtbar machen
log.append(dict(prompt=p, model=m, raw=r))
""")

md("""
---
## M15 · Bild-Embeddings: Duplikate und Ausreisser (lokal, ohne API-Kosten)

**CLIP** bildet Bilder und Texte in **denselben Vektorraum** ab (`clip-ViT-B-32`: 512 Zahlen pro Bild).
Fast-Duplikate: Cosine **> 0.95** (Schwelle kalibrieren); Ausreisser: tiefe mittlere Ähnlichkeit.
""")
code("""
from PIL import Image
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("clip-ViT-B-32")
bilder = sorted((DATA / "images").glob("*.jpg"))
emb = model.encode([Image.open(p) for p in bilder])          # (Anzahl Bilder, 512)

sim = util.cos_sim(emb, emb)
for i in range(len(bilder)):
    for j in range(i + 1, len(bilder)):
        if sim[i, j] > 0.95:
            print("Fast-Duplikat:", bilder[i].name, bilder[j].name, round(float(sim[i, j]), 3))

mittel = (sim.sum(dim=1) - 1) / (len(bilder) - 1)            # ohne sich selbst
print("Ausreisser:", bilder[int(mittel.argmin())].name)

# Text-Suche im selben Raum (Zero-Shot):
# util.cos_sim(model.encode(["a team hiking in the mountains"]), emb)
""")

md("""
---
## M16 · Prompt aus Bausteinen (Bildgenerierung, OFFLINE)

**Nur ein Baustein ändert sich** zwischen A und B → man weiss, was den Unterschied verursacht.
Beschreiben, was sichtbar sein soll (keine Verneinungen).
""")
lauf("""
subject = "a small red wooden rowboat with two oars"
setting = "on a mountain lake"
light = "at dawn, soft light"
composition = "wide shot"
prompt_a = f"{subject}, {setting}, {light}, {composition}"

setting = "on a stormy ocean with high waves"      # nur EIN Baustein
prompt_b = f"{subject}, {setting}, {light}, {composition}"
print("A:", prompt_a)
print("B:", prompt_b)

# paths = create_pictures(["example_a", "example_b"], [prompt_a, prompt_b], "variants")  # API, ca. 0.006 USD/Bild
""")

md("""
---
## M17 · Generierte Bilder bewerten (API)

Dieselbe **Ja/Nein-Frage pro Merkmal** für jedes Bild, im festen Format (Quality Loop).
""")
code("""
class Rating(BaseModel):
    matches: bool
    reason: str


PROMPT = "Does the image show stormy water, with high waves or a dark storm sky? Give a short reason."
for path in paths:
    print(path.name, ask(PROMPT, Rating, [path]))
""")
md("""
**Task der Übung (OFFLINE):** zwei Bilder pro Version, eigenes Urteil (`me`) neben dem API-Urteil (`api`), Anteil je
Version. Mit zwei Bildern ist der Anteil nur 0, 0.5 oder 1 → **schwache Evidenz**, nur eine Tendenz.
""")
lauf("""
ratings = pd.DataFrame({
    "version": ["A", "A", "B", "B"],
    "me":  [False, False, True, True],      # eigenes Urteil = Referenz
    "api": [False, True, True, True],       # Urteil des Modells
})
print(ratings.groupby("version")[["me", "api"]].mean())
print("Übereinstimmung Mensch/Modell:", (ratings["me"] == ratings["api"]).mean())
""")

md("""
---
## M18 · Szene planen und Figur prüfen (Videogenerierung, API)

**Storyboard:** Das Modell schreibt die fünf Teile eines Video-Prompts (shot, camera, action, light, sound);
die **Figurenbeschreibung** wird **wörtlich** vorangestellt. **Konsistenz:** Merkmal pro Frame gegen das
**Character Sheet** (Referenzbild zuerst): `match` / `differs` / `not visible`.
""")
code("""
CHARACTER = "Ueli, red beanie, olive jacket"
DOG = "Bruno, Bernese, red collar"


class ScenePrompt(BaseModel):
    shot: str
    camera: str
    action: str
    light: str
    sound: str


plan = ask(f"Write one short video prompt ... {CHARACTER} with the dog {DOG} ...", ScenePrompt, [])
flow_prompt = f"{CHARACTER}. {DOG}. " + " ".join(plan.values())

Rating3 = Literal["match", "differs", "not visible"]


class Beanie(BaseModel):
    beanie: Rating3


sheet = DATA / "reference" / "ueli_sheet.jpg"
rows = []
for path in extract_frames(DATA / "videos" / "ueli_scene3_talk.mp4"):
    row = ask("Image 1 is the reference. Rate the beanie in image 2.", Beanie, [sheet, path])
    row["frame"] = path.name
    rows.append(row)
ratings = pd.DataFrame(rows)
print((ratings["beanie"] == "match").sum(), "of", len(ratings), "frames match")
""")
