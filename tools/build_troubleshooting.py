"""Erzeugt PRUEFUNG_Nachschlagen/Troubleshooting_Setup.ipynb.

Notebook für Setup- und Laufzeitprobleme an der Prüfung (AP01 und AP02):
Diagnose-Zellen, Installations- und .env-Anleitung, Übersicht pro Übung, Fehlerkatalog nach
Fehlermeldung, Code-Bausteine (Retry, Antwort sicher auslesen, Vektoren prüfen), Notfallplan.

Ausführen:  python tools/build_troubleshooting.py   (im Hauptordner des Repos)
Mit --test wird das Notebook zusätzlich ausgeführt (ohne API-Aufrufe, Schalter bleiben aus).
"""
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

WURZEL = Path(__file__).resolve().parent.parent
ZIEL = WURZEL / "PRUEFUNG_Nachschlagen" / "Troubleshooting_Setup.ipynb"

zellen = []


def md(text):
    zellen.append(new_markdown_cell(text.strip("\n")))


def code(text):
    zellen.append(new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------------------
md(r"""
# Troubleshooting · Setup und Fehler an der Prüfung (AP01 + AP02)

**Wofür:** Wenn ein Notebook an der Prüfung nicht startet oder mit einer Fehlermeldung abbricht.
Theorie steht in `AP0x_Theorie.md`, Code-Rezepte in `AP0x_Code.ipynb`. Hier geht es **nur** um
«Warum läuft es nicht?».

**So suchst du:** Die **erste und die letzte Zeile** der Fehlermeldung kopieren, hier mit **Ctrl+F**
suchen. Wird nichts gefunden: im Suchfeld beim Filter-Symbol «Markdown» aktivieren.
Die Wortlaute können leicht abweichen. Suche dann nach dem **Fehlertyp** (z. B. `AuthenticationError`)
oder nach dem **Statuscode** (z. B. `401`).

| Teil | Inhalt |
|---|---|
| **0** | Erste Hilfe: die 5-Minuten-Regel |
| **1** | Diagnose-Zellen: Umgebung, Pakete, `.env`/Keys, Keys online prüfen, Mini-Aufruf |
| **2** | Installieren und Kernel: Codespaces und lokal (Windows/macOS) |
| **3** | Übersicht pro Übung: Ordner, Keys, Besonderheiten |
| **4** | **Fehlerkatalog** nach Fehlermeldung (A–H) |
| **5** | Code-Bausteine: Retry bei 429, Antwort sicher auslesen, Vektoren prüfen |
| **6** | Notfallplan, wenn eine API nicht geht |

**Diagnose-Zellen in ein Prüfungs-Notebook kopieren** und dort ausführen, denn sie prüfen den **Ordner
und Kernel, in dem sie laufen**. Hier im Spick-Ordner zeigen sie nur die Spick-Umgebung.
**«Run All»** ist hier sicher: Online-Prüfungen sind standardmässig ausgeschaltet.
""")

# ---------------------------------------------------------------------------
md(r"""
---
# TEIL 0 · Erste Hilfe: die 5-Minuten-Regel

1. **Fehlermeldung von unten lesen.** Die letzte Zeile nennt Typ und Grund, z. B.
   `ModuleNotFoundError: No module named 'umap'`. Der Pfeil `---->` zeigt die Zeile im eigenen Code.
2. **Welche Kategorie?**

| Letzte Zeile enthält … | Kategorie | Teil 4 |
|---|---|---|
| `ModuleNotFoundError`, `ImportError` | Paket fehlt oder falscher Kernel | **A** |
| `FileNotFoundError`, `No such file`, `No PDFs found` | falscher Arbeitsordner | **B** |
| `Missing credentials`, `api_key`, `401`, `403`, `API_KEY_INVALID` | Key fehlt oder ist falsch | **C** |
| `400`, `404`, `unexpected keyword argument`, `429`, `Timeout`, `Connection` | Aufruf falsch, Limit oder Netz | **D** |
| `'list' object has no attribute`, `list indices must be integers`, `NoneType` | Antwort falsch ausgelesen | **E** |
| `AssertionError` (FAISS), `shape`, `float32`, `chunk_overlap` | Embeddings und Index | **F** |
| `NameError`, Werte «alt», Zelle hängt | Notebook-Zustand | **G** |
| `localhost:11434`, `Connection refused` | Ollama (lokales Modell) | **H** |

3. **Diagnose-Zellen (Teil 1)** ins Notebook kopieren und ausführen.
4. **Fix → Kernel neu starten → von oben ausführen.** Nach `pip install` oder einer `.env`-Änderung ist
   der Neustart Pflicht.
5. **Nach 5 Minuten ohne Fortschritt:** Teil 6 (Notfallplan). Code trotzdem fertig schreiben und
   kommentieren. Punkte gibt es für den Code und die Erklärung, nicht für die Ausgabe allein.
""")

# ---------------------------------------------------------------------------
md(r"""
---
# TEIL 1 · Diagnose-Zellen

## 1.1 Umgebung: Kernel, Arbeitsordner, Dateien

Beantwortet: *Welches Python läuft? In welchem Ordner? Liegen `.env`, `data/`, `requirements.txt` da?*
""")

code(r'''
# DIAGNOSE 1.1 · Umgebung (keine Netzwerkzugriffe)
import os
import sys
from pathlib import Path

print("Python-Version :", sys.version.split()[0])
print("Python (Kernel):", sys.executable)
print("Arbeitsordner  :", Path.cwd())
print()
for name in [".env", "../.env", ".env.example", "requirements.txt", "data", "../data",
             "helper.py", "../helper.py", "faiss"]:
    pfad = Path(name)
    if pfad.exists():
        art = "Ordner" if pfad.is_dir() else "Datei"
        print(f"  ✅ {name:16} ({art})")
    else:
        print(f"  –  {name:16} nicht vorhanden")

print("\nHinweis: '.venv' im Python-Pfad = virtuelle Umgebung aktiv.",
      "Steht dort ein anderer Pfad als erwartet: Kernel wechseln (Teil 2.3).")
''')

md(r"""
## 1.2 Pakete: Was fehlt, und welcher `pip`-Name gehört dazu?

**Importname ≠ pip-Name!** Die Zelle gibt am Schluss den passenden Installationsbefehl aus.
""")

code(r'''
# DIAGNOSE 1.2 · Pakete prüfen (Importname -> pip-Name)
import importlib

PAKETE = {
    # Importname                : pip-Name
    "dotenv"                    : "python-dotenv",
    "openai"                    : "openai",
    "anthropic"                 : "anthropic",
    "google.genai"              : "google-genai",
    "requests"                  : "requests",
    "pandas"                    : "pandas",
    "numpy"                     : "numpy",
    "matplotlib"                : "matplotlib",
    "sklearn"                   : "scikit-learn",
    "tiktoken"                  : "tiktoken",
    "pydantic"                  : "pydantic",
    "faiss"                     : "faiss-cpu",
    "langchain_text_splitters"  : "langchain-text-splitters",
    "pypdf"                     : "pypdf",
    "PyPDF2"                    : "PyPDF2",
    "sentence_transformers"     : "sentence-transformers",
    "umap"                      : "umap-learn",
    "networkx"                  : "networkx",
}

fehlend = []
for import_name, pip_name in PAKETE.items():
    try:
        modul = importlib.import_module(import_name)
        version = getattr(modul, "__version__", "")
        print(f"  ✅ {import_name:26} {version}")
    except Exception as e:                       # ModuleNotFoundError, ImportError, ...
        print(f"  ❌ {import_name:26} fehlt  ->  pip install {pip_name}   ({type(e).__name__})")
        fehlend.append(pip_name)

# Falsches Paket mit gleichem Importnamen erkennen (siehe Fehlerkatalog A)
try:
    import umap
    if not hasattr(umap, "UMAP"):
        print("\n⚠️  'umap' ist das FALSCHE Paket: pip uninstall umap  und  pip install umap-learn")
except Exception:
    pass

if fehlend:
    print("\nIn eine Notebook-Zelle kopieren, danach Kernel neu starten:")
    print("%pip install " + " ".join(sorted(set(fehlend))))
else:
    print("\nAlle Pakete vorhanden.")
print("\nNur installieren, was die aktuelle Übung braucht (Teil 3). Nicht jede Übung braucht alles.")
''')

md(r"""
## 1.3 `.env` und Keys: Ist der Key im Python-Prozess angekommen?

Zeigt **nie** den Key selbst, nur ob er da ist und ob er sauber geschrieben ist
(Leerzeichen und Anführungszeichen sind häufige Fehler).
""")

code(r'''
# DIAGNOSE 1.3 · .env laden und Keys prüfen (zeigt keine Keys)
import os
from pathlib import Path

KEY_NAMEN = ["OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY",
             "DEEPINFRA_API_KEY", "ANTHROPIC_API_KEY"]
MODELL_NAMEN = ["OPENAI_MODEL", "GOOGLE_MODEL", "DEEPINFRA_MODEL", "ANTHROPIC_MODEL",
                "EMBEDDING_MODEL"]

try:
    from dotenv import dotenv_values, find_dotenv, load_dotenv
except ModuleNotFoundError:
    print("❌ python-dotenv fehlt -> %pip install python-dotenv  (dann Kernel neu starten)")
else:
    print("find_dotenv (ab Arbeitsordner aufwärts):", find_dotenv(usecwd=True) or "KEINE gefunden")
    for kandidat in [".env", "../.env"]:
        if Path(kandidat).exists():
            load_dotenv(kandidat, override=True)      # override: neue Werte ersetzen alte
            print(f"geladen: {kandidat}  ->  enthält:", list(dotenv_values(kandidat).keys()))

print()
for name in KEY_NAMEN:
    wert = os.getenv(name)
    if not wert:
        print(f"  –  {name:18} nicht gesetzt")
        continue
    probleme = []
    if wert != wert.strip():
        probleme.append("Leerzeichen/Zeilenumbruch am Rand")
    if wert[:1] in "'\"" or wert[-1:] in "'\"":
        probleme.append("Anführungszeichen im Wert")
    if " " in wert.strip():
        probleme.append("Leerzeichen im Key")
    hinweis = "  ⚠️ " + ", ".join(probleme) if probleme else ""
    print(f"  ✅ {name:18} gesetzt (Länge {len(wert)}){hinweis}")

print()
for name in MODELL_NAMEN:
    print(f"  {name:18} = {os.getenv(name)!r}")
print("\nKey 'gesetzt', obwohl keine .env geladen wurde? Dann kommt er aus einem Codespaces-Secret",
      "oder aus der Umgebung. Das ist in Ordnung.")
''')

md(r"""
## 1.4 Keys online prüfen (kostet **keine** Tokens)

`models.list()` fragt nur die Modellliste ab. Das bestätigt, dass der **Key gültig** ist und der
**Modellname existiert**. Schalter auf `True` setzen, dann ausführen.
""")

code(r'''
# DIAGNOSE 1.4 · Keys gegen den Server prüfen (Schalter ONLINE_PRUEFEN)
import os

ONLINE_PRUEFEN = False          # <- auf True setzen

def pruefe(name, key_var, model_var, liste_holen):
    key = os.getenv(key_var) or (os.getenv("GEMINI_API_KEY") if key_var == "GOOGLE_API_KEY" else None)
    modell = os.getenv(model_var)
    if not key:
        print(f"{name:12} –  {key_var} nicht gesetzt (übersprungen)")
        return
    try:
        ids = liste_holen(key)
        gefunden = "–" if not modell else ("ja" if any(modell in i for i in ids) else "NEIN ⚠️")
        print(f"{name:12} ✅ Key gültig | {model_var}={modell} | Modell gefunden: {gefunden}")
    except Exception as e:
        print(f"{name:12} ❌ {type(e).__name__}: {str(e)[:150]}")

if ONLINE_PRUEFEN:
    try:
        from openai import OpenAI
        pruefe("OpenAI", "OPENAI_API_KEY", "OPENAI_MODEL",
               lambda k: [m.id for m in OpenAI(api_key=k).models.list()])
        pruefe("OpenAI-Emb", "OPENAI_API_KEY", "EMBEDDING_MODEL",
               lambda k: [m.id for m in OpenAI(api_key=k).models.list()])
        pruefe("DeepInfra", "DEEPINFRA_API_KEY", "DEEPINFRA_MODEL",
               lambda k: [m.id for m in OpenAI(api_key=k, base_url="https://api.deepinfra.com/v1/openai").models.list()])
    except ImportError:
        print("OpenAI/DeepInfra ❌ Paket openai fehlt -> %pip install openai")
    try:
        from google import genai
        pruefe("Google", "GOOGLE_API_KEY", "GOOGLE_MODEL",
               lambda k: [m.name for m in genai.Client(api_key=k).models.list()])
    except ImportError:
        print("Google       ❌ Paket google-genai fehlt -> %pip install google-genai")
    try:
        import anthropic
        pruefe("Anthropic", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL",
               lambda k: [m.id for m in anthropic.Anthropic(api_key=k).models.list(limit=100)])
    except ImportError:
        print("Anthropic    ❌ Paket anthropic fehlt -> %pip install anthropic")
else:
    print("Ausgeschaltet. ONLINE_PRUEFEN = True setzen, um die Keys zu prüfen.")
''')

md(r"""
## 1.5 Mini-Aufruf pro Anbieter (kostet **wenige** Tokens)

Erst, wenn 1.4 grün ist. Testet den **ganzen Weg**: Aufruf **und** Antwort auslesen.
Die Muster entsprechen `llm_intro` (W11). Bei Fehlern: Teil 4 D und E.
""")

code(r'''
# DIAGNOSE 1.5 · Ein kurzer echter Aufruf pro Anbieter (Schalter ECHT_AUFRUFEN)
import os

ECHT_AUFRUFEN = False           # <- auf True setzen
PROMPT = "Antworte nur mit: OK"

def teste(name, funktion):
    try:
        print(f"{name:10} ✅", repr(funktion(PROMPT))[:80])
    except Exception as e:
        print(f"{name:10} ❌ {type(e).__name__}: {str(e)[:150]}")

if ECHT_AUFRUFEN:
    if os.getenv("OPENAI_API_KEY"):
        def openai_responses(p):                      # Responses API: input / output_text
            from openai import OpenAI
            r = OpenAI().responses.create(model=os.getenv("OPENAI_MODEL", "gpt-6-luna"), input=p)
            return r.output_text
        teste("OpenAI", openai_responses)

    if os.getenv("DEEPINFRA_API_KEY"):
        def deepinfra_chat(p):                        # Chat Completions: messages / choices[0]
            from openai import OpenAI
            c = OpenAI(api_key=os.getenv("DEEPINFRA_API_KEY"),
                       base_url="https://api.deepinfra.com/v1/openai")
            r = c.chat.completions.create(
                model=os.getenv("DEEPINFRA_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash"),
                messages=[{"role": "user", "content": p}], max_tokens=200)
            return r.choices[0].message.content
        teste("DeepInfra", deepinfra_chat)

    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        def google_gen(p):                            # contents / response.text
            from google import genai
            c = genai.Client(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
            r = c.models.generate_content(model=os.getenv("GOOGLE_MODEL", "gemini-3.8-flash"), contents=p)
            return r.text
        teste("Google", google_gen)

    if os.getenv("ANTHROPIC_API_KEY"):
        def anthropic_msg(p):                         # max_tokens Pflicht / Text-Blöcke sammeln
            import anthropic
            r = anthropic.Anthropic().messages.create(
                model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"), max_tokens=4096,
                messages=[{"role": "user", "content": p}])
            return "\n".join(b.text for b in r.content if b.type == "text")
        teste("Anthropic", anthropic_msg)
else:
    print("Ausgeschaltet. ECHT_AUFRUFEN = True setzen (kostet wenige Tokens).")
''')

# ---------------------------------------------------------------------------
md(r"""
---
# TEIL 2 · Installieren und Kernel

## 2.1 Pakete installieren: `%pip` in der Zelle ist am sichersten

```python
%pip install -r requirements.txt        # requirements.txt im Ordner des Notebooks
%pip install umap-learn                 # einzelnes Paket
```

Danach **Kernel → Restart**. `%pip` installiert garantiert in den **Kernel**, der das Notebook ausführt.
`pip` im Terminal installiert in das Python, das im **Terminal** aktiv ist, und das kann ein anderes sein.

**Jeder ZHAW-Übungsordner hat eine eigene `requirements.txt`.** Die Datei im Hauptordner des Repos deckt
die ZHAW-Übungen **nicht** vollständig ab (es fehlen u. a. `google-genai`, `openai`, `anthropic`,
`python-dotenv`, `PyPDF2`, `sentence-transformers`, `umap-learn`).

Alle Übungen auf einmal (Terminal, im Hauptordner des Repos):

```sh
# macOS / Linux / Codespaces
for f in 0*_W1*/Original_ZHAW/*/requirements.txt; do python -m pip install -r "$f"; done
```
```powershell
# Windows PowerShell
Get-ChildItem -Recurse -Filter requirements.txt -Path . | ForEach-Object { python -m pip install -r $_.FullName }
```

## 2.2 Virtuelle Umgebung lokal (falls keine Codespaces)

```sh
python -m venv .venv                     # Windows: py -m venv .venv
source .venv/bin/activate                # macOS/Linux
.venv\Scripts\Activate.ps1               # Windows PowerShell
python -m pip install -r requirements.txt
```

| Problem | Lösung |
|---|---|
| Windows: `running scripts is disabled on this system` beim Aktivieren | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, dann erneut aktivieren |
| Windows: `python` öffnet den Microsoft Store / nicht gefunden | `py` statt `python` verwenden |
| `pip` nicht gefunden | `python -m pip ...` verwenden |
| Falsche Python-Version (Übung verlangt 3.11/3.12) | `python --version` prüfen; bei Codespaces Kernel «Python 3.11/3.12» wählen |
| `error: externally-managed-environment` | Du bist nicht in der `.venv`: zuerst aktivieren |

## 2.3 Kernel wählen und neu starten (VS Code)

- **Kernel wählen:** oben rechts im Notebook **«Select Kernel»** → **Python Environments** → `.venv`
  (lokal) bzw. die angegebene Version (Codespaces, z. B. «Python 3.11»).
- **Neu starten:** Notebook-Leiste **«Restart»**, danach von oben ausführen (**«Run All»** oder Zelle für Zelle).
- **Zelle hängt** (`[*]` bleibt stehen): **«Interrupt»**. Hilft das nicht: Restart.

## 2.4 `.env` richtig anlegen

```sh
cp .env.example .env            # macOS/Linux/Codespaces   (Windows: copy .env.example .env)
```

Dann in VS Code öffnen und den Key einsetzen. **Format:**

```
OPENAI_API_KEY=sk-...           # richtig: kein Leerzeichen um '=', keine Anführungszeichen nötig
OPENAI_API_KEY = "sk-..."       # riskant: Leerzeichen und Anführungszeichen vermeiden
```

- **Speichern** (Ctrl+S). Eine ungespeicherte `.env` ist leer für Python.
- `load_dotenv()` liest die Datei **einmal**, beim Ausführen der Zelle. Nach Änderungen
  `load_dotenv(override=True)` oder **Kernel neu starten**.
- `load_dotenv(".env")` sucht relativ zum **Arbeitsordner**. `load_dotenv()` ohne Pfad sucht im
  Arbeitsordner und **aufwärts** in den übergeordneten Ordnern.
- Bestehende Umgebungsvariablen (z. B. **Codespaces-Secrets**) werden **ohne** `override=True` **nicht**
  überschrieben. Ein altes Secret kann also einen neuen Key in der `.env` verdecken.
- Die `.env` **nie committen** (steht in `.gitignore`), nie Keys in Zellen oder Ausgaben schreiben.
""")

# ---------------------------------------------------------------------------
md(r"""
---
# TEIL 3 · Übersicht pro Übung

| AP | Übung (Ordner) | Keys / Modell | `.env` wo? | Besonderheiten |
|---|---|---|---|---|
| AP01 | W10 `classify_reviews`, `extract_information`, `chat_loop_tokens`, `multimodal_prompting` | `OPENAI_API_KEY`, Modell `gpt-6-luna` | Codespaces-Secret, sonst `../.env` (**eine Ebene höher**) | Notebooks liegen in Unterordnern, Daten unter `../data`; `OpenAI(max_retries=8)` ohne `api_key=` liest `OPENAI_API_KEY` |
| AP01 | W10 `local_model` | keiner (Ollama) | – | `base_url="http://localhost:11434/v1"`, `api_key="ollama"`; Ollama muss laufen → Teil 4 H |
| AP01 | W10 `explore_yelp_data` | keiner | – | `presidio-analyzer`, `presidio-anonymizer` und das spaCy-Modell `en_core_web_sm` |
| AP01 | W10 `train_language_model` | keiner | – | `torch`, `tiktoken`; Training dauert, also kleine Werte zum Testen |
| AP01 | W13 `image_*`, `video_*` | `OPENAI_API_KEY` (Secret) | Codespaces-Secret | `helper.py` / `checks.py` liegen **eine Ebene höher** (`sys.path.append("..")`); Kernel Python 3.11 |
| AP02 | W11 `LLM_Intro/llm_intro` | **alle vier**: OpenAI, Google, DeepInfra, Anthropic | **im selben Ordner** | Google-Key auch als `GEMINI_API_KEY` akzeptiert; Decisions-API mit `requests.post` |
| AP02 | W11 `RAG_with_vector/ml2_exercise2` | `OPENAI_API_KEY`, `EMBEDDING_MODEL=text-embedding-3-small` | im selben Ordner | **`pypdf`** (nicht PyPDF2); FAISS |
| AP02 | W12 `RAG_and_embeddings` | `DEEPINFRA_API_KEY` | im selben Ordner | `sentence-transformers` lädt Modelle von Hugging Face (Internet, erster Lauf langsam); `umap-learn`; **`PyPDF2`**; Ordner `faiss/` |
| AP02 | W12 `RAG_graphs_and_eval` | `OPENAI_API_KEY`, `GOOGLE_API_KEY` | im selben Ordner | Google-Embeddings `gemini-embedding-001` in Portionen zu 50; `networkx`; **`PyPDF2`**; Decisions-API |

**Faustregel AP02:** Notebook **aus seinem eigenen Ordner** starten (Arbeitsordner = Notebook-Ordner),
`.env` **in denselben Ordner**, `%pip install -r requirements.txt` **aus diesem Ordner**.

### Welche Bibliothek, welches Muster? (häufigste Verwechslungen)

| Anbieter | Client | Aufruf | Eingabe | Antwort auslesen |
|---|---|---|---|---|
| OpenAI Responses | `OpenAI(api_key=...)` | `client.responses.create(model=, input=)` | `input` | `response.output_text` |
| OpenAI/DeepInfra Chat | `OpenAI(api_key=..., base_url=...)` | `client.chat.completions.create(model=, messages=, max_tokens=)` | `messages` (Liste von Dicts) | `response.choices[0].message.content` |
| Google Gemini | `genai.Client(api_key=...)` | `client.models.generate_content(model=, contents=)` | `contents` | `response.text` |
| Anthropic | `anthropic.Anthropic(api_key=...)` | `client.messages.create(model=, max_tokens=, messages=)` | `messages`, **`max_tokens` Pflicht** | Text-Blöcke: `b.text for b in response.content if b.type == "text"` |
| OpenAI Decisions | – (`requests.post`) | `requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json={...}, timeout=60)` | `"input"`, `"questions": [ ... ]` (**Liste**) | `response.json()["answers"]` (Liste) bzw. `[0]` |
| OpenAI Embeddings | `OpenAI()` | `client.embeddings.create(model=, input=[...])` | Liste von Texten | `[d.embedding for d in response.data]` |
| Google Embeddings | `genai.Client()` | `client.models.embed_content(model=, contents=[...], config=types.EmbedContentConfig(task_type=...))` | Liste, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` | `[e.values for e in result.embeddings]` |
| Hugging Face lokal | `SentenceTransformer(name)` | `model.encode([...], convert_to_numpy=True, normalize_embeddings=True)` | Liste | NumPy-Array `(n, d)` |
""")

# ---------------------------------------------------------------------------
md(r"""
---
# TEIL 4 · Fehlerkatalog nach Fehlermeldung

Spalte **Suchtext** = Text aus der Fehlermeldung (für Ctrl+F). **Still** = Code läuft **ohne** Fehler, aber das
Resultat ist falsch (typisch für Teil B).

## A · Pakete, Import, Kernel

| Suchtext | Ursache | Lösung |
|---|---|---|
| `ModuleNotFoundError: No module named 'umap'` | `umap-learn` fehlt | `%pip install umap-learn`, Restart |
| `No module named 'google'` | `google-genai` fehlt **oder** Kernel nach Installation nicht neu gestartet | `%pip install google-genai`, **Restart** (bei `google` zwingend) |
| `cannot import name 'genai' from 'google'` | altes Paket `google-generativeai` statt `google-genai` | `%pip install google-genai`, Restart |
| `No module named 'dotenv'` | `python-dotenv` fehlt | `%pip install python-dotenv` |
| `No module named 'faiss'` | `faiss-cpu` fehlt | `%pip install faiss-cpu` |
| `No module named 'sklearn'` | `scikit-learn` fehlt | `%pip install scikit-learn` |
| `No module named 'PyPDF2'` / `No module named 'pypdf'` | Zwei **verschiedene** Pakete: W12 nutzt `PyPDF2`, W11 `pypdf` | genau das installieren, was importiert wird |
| `No module named 'langchain_text_splitters'` | Paket fehlt | `%pip install langchain-text-splitters` |
| `No module named 'sentence_transformers'` | Paket fehlt | `%pip install sentence-transformers` (gross, dauert) |
| `No module named 'helper'` / `'checks'` | W13: `helper.py` liegt eine Ebene höher, Notebook aus falschem Ordner gestartet | Notebook aus seinem Unterordner starten; `sys.path.append("..")` muss vor dem Import laufen |
| `module 'umap' has no attribute 'UMAP'` | **falsches** Paket `umap` installiert (still bis zu dieser Zeile) | `pip uninstall umap`, `pip install umap-learn`, Restart |
| `OSError: [E050] Can't find model 'en_core_web_sm'` | spaCy-Sprachmodell fehlt (Presidio, W10) | `!python -m spacy download en_core_web_sm`, Restart |
| «Successfully installed …», trotzdem `ModuleNotFoundError` | im Terminal in ein **anderes** Python installiert **oder** kein Restart | `%pip` in der Zelle, dann Restart; Diagnose 1.1 (`sys.executable`) |
| `ImportError: numpy.core.multiarray failed to import` / Versionskonflikt | Pakete gegen eine alte NumPy-Version gebaut | `%pip install -U <paket>`, Restart |

## B · Dateien und Arbeitsordner

| Suchtext | Ursache | Lösung |
|---|---|---|
| `FileNotFoundError: No PDFs found in data/` | Arbeitsordner ≠ Notebook-Ordner (Meldung sagt irreführend «repository root») | Notebook **aus seinem eigenen Ordner** öffnen; Diagnose 1.1; notfalls `os.chdir("<Pfad zum Notebook-Ordner>")` |
| `FileNotFoundError: [Errno 2] No such file or directory: 'data/...'` | relativer Pfad passt nicht zum Arbeitsordner | `Path.cwd()` prüfen; W10 nutzt `../data` |
| `FileNotFoundError: ... 'faiss/esports.index'` | Ordner `faiss/` fehlt oder Index noch nicht gespeichert | `os.makedirs("faiss", exist_ok=True)`, Zelle mit `write_index` zuerst ausführen |
| `.env` wird nicht gefunden | Datei heisst `.env.example`, `.env.txt` oder liegt im falschen Ordner | Diagnose 1.3; Windows: Dateiendungen einblenden |
| `PermissionError` | Datei in anderem Programm geöffnet (Windows) | Datei schliessen |

## C · Keys und Anmeldung

| Suchtext | Ursache | Lösung |
|---|---|---|
| `OpenAIError: Missing credentials` / `The api_key client option must be set` | `os.getenv(...)` liefert `None`: `.env` nicht geladen, falscher Variablenname, nicht gespeichert | Diagnose 1.3; `load_dotenv(override=True)` oder Restart. **Nicht** `OPENAI_API_KEY` als Notlösung setzen (bei DeepInfra → später 401) |
| `AuthenticationError: Error code: 401` / `invalid_api_key` / `Incorrect API key` | Key falsch, abgelaufen, mit Leerzeichen oder Anführungszeichen, **oder Key des falschen Anbieters** (OpenAI-Key mit DeepInfra-`base_url`) | Diagnose 1.3 (Formatwarnung) und 1.4; Key und `base_url` zusammen prüfen |
| `requests.exceptions.HTTPError: 401` (Decisions-API) | Header ohne `Bearer ` oder Key `None` | `headers={"Authorization": f"Bearer {openai_api_key}"}` |
| `PermissionDeniedError: 403` / `PERMISSION_DENIED` | Key gültig, aber kein Zugriff auf dieses Modell oder diese API | anderes Modell aus `.env.example`; Aufsicht fragen |
| `ClientError: 400 ... API_KEY_INVALID` (Google) | Google-Key falsch | `GOOGLE_API_KEY` prüfen (auch `GEMINI_API_KEY` wird gelesen) |
| `anthropic.AuthenticationError` | Anthropic-Key falsch oder fehlt | `ANTHROPIC_API_KEY` prüfen |
| Key ist gesetzt, aber ein **alter** Wert wird benutzt | Codespaces-Secret oder früher geladener Wert verdeckt die `.env` | `load_dotenv(override=True)`, Restart |

## D · Aufruf: Parameter, Modell, Limit, Netz

| Suchtext | Ursache | Lösung |
|---|---|---|
| `TypeError: ... got an unexpected keyword argument 'message'` | Tippfehler: `message=` statt **`messages=`** | `messages=[{"role": "user", "content": ...}]` |
| `unexpected keyword argument 'max_token'` | statt **`max_tokens`** | `max_tokens=...` |
| `unexpected keyword argument 'messages'` bei `responses.create` | Chat-Parameter an die Responses API | Responses: `input=prompt` |
| `unexpected keyword argument 'input'` bei `chat.completions.create` | umgekehrt | Chat: `messages=[...]` |
| `BadRequestError: 400 ... Unsupported parameter: 'max_tokens'` | Modell verlangt anderen Parameter | Chat: `max_completion_tokens`; Responses: `max_output_tokens` |
| `400 ... Unsupported value: 'temperature'` | Modell erlaubt keine eigene Temperatur | `temperature` weglassen |
| `400 ... messages ... must be an array` / `Invalid type for 'messages'` | `messages` ist ein String oder Dict statt **Liste** von Dicts | `[{"role": ..., "content": ...}]` |
| `400 ... Invalid value: 'bot'` (Rolle) | Rolle falsch geschrieben | nur `"system"`, `"user"`, `"assistant"` |
| `anthropic.BadRequestError ... max_tokens: Field required` | Anthropic ohne `max_tokens` | `max_tokens=4096` |
| `HTTPError: 400` (Decisions-API) | `data=` statt `json=`, `"questions"` keine **Liste**, Feldname falsch | `json={"model": ..., "input": text, "questions": [frage]}` |
| `NotFoundError: 404 ... model ... does not exist` / `model_not_found` | Modellname falsch geschrieben oder beim falschen Anbieter (z. B. `gpt-...` bei DeepInfra) | Modellname aus `.env.example` kopieren; Diagnose 1.4 |
| `404` bei `base_url` | URL falsch (fehlendes `/v1/openai`) | DeepInfra: `https://api.deepinfra.com/v1/openai` |
| `RateLimitError: 429` / `Rate limit reached` / `RESOURCE_EXHAUSTED` | zu viele Anfragen pro Minute | warten und wiederholen: Baustein 5.1, `OpenAI(max_retries=8)`; Schleifen verkleinern |
| `429 ... insufficient_quota` | Guthaben des Keys aufgebraucht, **Warten hilft nicht** | Aufsicht informieren, Notfallplan (Teil 6) |
| `APITimeoutError` / `ReadTimeout` | Antwort dauert zu lange | `timeout=60` (oder höher), erneut versuchen |
| `APIConnectionError` / `ConnectionError` / `Name or service not known` | kein Internet, Proxy, Tippfehler in der URL | Internet prüfen; URL prüfen; erneut versuchen |
| `InternalServerError: 500/503` / `overloaded` | Problem beim Anbieter | kurz warten, Baustein 5.1 |
| `JSONDecodeError` bei `response.json()` | Server hat HTML/Fehlertext geschickt | **vorher** `response.raise_for_status()`; `print(response.status_code, response.text[:300])` |

## E · Antwort auslesen

| Suchtext | Ursache | Lösung |
|---|---|---|
| `AttributeError: 'list' object has no attribute 'message'` | `response.choices.message` | **`response.choices[0].message.content`** |
| `TypeError: list indices must be integers or slices, not str` | Liste wie ein Dict benutzt, z. B. `answers["choice"]` | erst `[0]`: `response.json()["answers"][0]["choice"]` |
| `KeyError: 'answers'` / `KeyError: 'choice'` | anderer Antwortaufbau, z. B. Typ `refusal` (Decisions) | `print(response.json())` ansehen; `if result.get("type") == "refusal": ...` |
| `TypeError: 'NoneType' object is not subscriptable` / `... has no len()` | Antworttext ist `None`/leer: Token-Budget zu klein (Reasoning verbraucht es) oder Antwort blockiert | `max_tokens` erhöhen; `response.choices[0].finish_reason` (`"length"` = abgeschnitten) |
| `output_text` ist `''` | Responses: Budget aufgebraucht | `max_output_tokens` erhöhen oder weglassen |
| `response.text` ist `None` (Google) | Antwort blockiert oder abgeschnitten | `print(response.candidates[0].finish_reason)` |
| Anthropic gibt `[ThinkingBlock(...), TextBlock(...)]` aus | ganze `content`-Liste statt Text | nur Blöcke mit `b.type == "text"` verbinden |
| `json.loads` scheitert bei Modellantwort | Modell schreibt ```` ```json ```` oder Zusatztext | Zäune entfernen (Baustein 5.2) oder strukturierte Ausgabe nutzen |
| **Still:** Folgefrage wird nicht verstanden («he» unklar) | Verlauf fehlt oder frühere Antwort nicht als `assistant` angehängt | `messages.append({"role": "assistant", "content": antwort})`, dann `user` |
| **Still:** Antwort ignoriert die Regeln | Regeln als `user` statt `system`, oder `system` nicht an erster Stelle | `{"role": "system", ...}` zuerst |

## F · Chunking, Embeddings, FAISS, Evaluation

| Suchtext | Ursache | Lösung |
|---|---|---|
| `ValueError: Got a larger chunk overlap (...) than chunk size (...)` | `CHUNK_OVERLAP >= CHUNK_SIZE` | Overlap 10–20 % der Chunk-Grösse |
| `TypeError: ... missing ... 'chunk_size'` / `SyntaxError` bei `CHUNK_SIZE =` | Wert im TODO leer gelassen | Zahl eintragen |
| `AssertionError` in `index.search` / `d == self.d` | Query als `(d,)` statt `(1, d)` **oder** andere Dimension als der Index | `encode([query])` (Liste!) bzw. `vec.reshape(1, -1)`; **gleiches** Modell für Chunks und Query |
| `TypeError: ... float64` / `in method 'IndexFlat_search'` | FAISS braucht `float32` | `.astype("float32")` |
| `AttributeError: 'NoneType' object has no attribute 'shape'` nach `normalize_L2` | `x = faiss.normalize_L2(x)` (Funktion arbeitet **in place**, gibt `None` zurück) | `faiss.normalize_L2(x)` **ohne** Zuweisung |
| **Still:** Scores **> 1** bei `IndexFlatIP` | Vektoren (meist die Query) nicht L2-normiert | `normalize_embeddings=True` bzw. `x / np.linalg.norm(x, axis=1, keepdims=True)` für **Chunks und Query** |
| **Still:** derselbe (letzte) Chunk mehrfach in den Treffern | `k > index.ntotal`, FAISS füllt mit `-1`, `chunks[-1]` = letzter Chunk | `k = min(k, index.ntotal)`, `if idx == -1: continue` |
| `TypeError: only integer scalar arrays can be converted to a scalar index` | Schleife über `scores`/`indices` statt über `[0]` | `zip(scores[0], indices[0])` |
| **Still:** bei `IndexFlatL2` wird «grösster Score = bester» angenommen | L2 liefert **Distanzen** | kleiner = ähnlicher |
| **Still:** Chunks zu gross für das Embedding-Modell | Text über `max_seq_length` Tokens wird abgeschnitten (Truncation) | `CHUNK_SIZE` < `max_seq_length × ~4` Zeichen (Englisch) |
| Hugging Face: `OSError: We couldn't connect to 'https://huggingface.co'` / Download hängt | kein Internet oder Hub langsam | Internet prüfen, erneut ausführen; erster Download dauert |
| UMAP: sehr langsam beim ersten Lauf / `n_neighbors is larger than the dataset size` | Kompilieren beim ersten Lauf; zu wenige Punkte | warten; `n_neighbors` kleiner als die Anzahl Chunks |
| Google `embed_content`: `400` bei vielen Texten | Batch zu gross | in Portionen senden (Notebook: 50) |
| **Still:** hit@k immer `False` | `retrieved_chunk_ids == row["chunk_id"]` (Liste vs. String) oder in der falschen Liste gesucht | `row["chunk_id"] in retrieved_chunk_ids` |
| **Still:** precision > 1 | `/ K` vergessen | `retrieved_initiatives.count(row["initiative"]) / K` |
| `0.8500000000000001` | Floating-Point-Rundung, **kein Fehler** | Anzeige mit `round(x, 3)`; nie mit `==` vergleichen |
| `KeyError: 'topic:...'` / `NetworkXError: The node ... is not in the digraph` | Knotenname falsch (Präfix `topic:`, `date:`, `initiative:`; Kleinschreibung) | `list(graph.nodes)[:20]` ansehen, genau so schreiben |

## G · Notebook-Zustand

| Suchtext | Ursache | Lösung |
|---|---|---|
| `NameError: name '...' is not defined` | Zelle, die die Variable erzeugt, nicht ausgeführt, oder Kernel neu gestartet | von oben ausführen («Run All» bis zur Zelle) |
| `NameError: name 'chunk_records' is not defined` (W12 Tokenizer-Zelle) | Step 2 (Chunking) noch nicht gelaufen | zuerst Step 2 |
| Alte Werte, obwohl Code geändert | Zelle nach der Änderung nicht erneut ausgeführt | Zelle (und abhängige) erneut ausführen |
| Neue `.env`, trotzdem alter Key / `None` | `load_dotenv` lief **vor** der Änderung | `load_dotenv(override=True)` oder Restart |
| `[*]` bleibt, keine Ausgabe | API-Aufruf hängt oder Schleife zu gross | Interrupt; `timeout=60`; Schleife mit wenigen Elementen testen |
| `Output is truncated` | lange Ausgabe | «View as scrollable element» oder `print(x[:500])` |
| `KeyboardInterrupt` | du hast unterbrochen | Zelle neu ausführen |

## H · Ollama (lokales Modell, W10 `local_model`)

| Suchtext | Ursache | Lösung |
|---|---|---|
| `APIConnectionError` / `Connection refused` / `localhost:11434` | Ollama läuft nicht oder ist nicht installiert | Terminal: `ollama serve`; Modell holen: `ollama pull <modell>`; in Codespaces/Prüfung evtl. nicht verfügbar → Code schreiben, Ergebnis beschreiben (Teil 6) |
| `404 ... model ... not found` | Modell lokal nicht heruntergeladen | `ollama pull <modell>`, Name exakt wie in `ollama list` |
""")

# ---------------------------------------------------------------------------
md(r"""
---
# TEIL 5 · Code-Bausteine

## 5.1 Wiederholen bei 429, Timeout und Serverfehlern

Wiederholt **nur** Fehler, bei denen Warten hilft. Bei `401`, `400` und `404` hilft Warten nicht, der Fehler kommt sofort.
""")

code(r'''
# BAUSTEIN 5.1 · mit_retry(funktion, *args, **kwargs)
import random
import time

def mit_retry(funktion, *args, versuche=5, **kwargs):
    """Ruft funktion(*args, **kwargs) auf und wiederholt bei vorübergehenden Fehlern."""
    for versuch in range(1, versuche + 1):
        try:
            return funktion(*args, **kwargs)
        except Exception as e:
            text = f"{type(e).__name__} {e}"
            voruebergehend = any(s in text for s in (
                "RateLimit", "429", "RESOURCE_EXHAUSTED", "Timeout", "Connection",
                "InternalServer", "500", "502", "503", "overloaded"))
            if "insufficient_quota" in text or not voruebergehend or versuch == versuche:
                raise                                   # nicht vorübergehend -> sofort melden
            warte = 2 ** versuch + random.random()      # 2, 4, 8, ... Sekunden
            print(f"Versuch {versuch} fehlgeschlagen ({type(e).__name__}), warte {warte:.1f} s ...")
            time.sleep(warte)

# Anwendung, z. B.:  antwort = mit_retry(ask_openai, prompt)
# Alternative bei OpenAI/DeepInfra: OpenAI(..., max_retries=8, timeout=60) wiederholt selbst.
print("mit_retry definiert")
''')

md(r"""
## 5.2 Antwort sicher auslesen und prüfen
""")

code(r'''
# BAUSTEIN 5.2 · Antworten prüfen, bevor man sie weiterverwendet
import json

def chat_text(response):
    """Chat Completions (OpenAI/DeepInfra): Text + Warnung bei Abbruch."""
    wahl = response.choices[0]                          # choices ist eine LISTE
    if wahl.finish_reason == "length":
        print("⚠️ Antwort abgeschnitten (finish_reason='length'): max_tokens erhöhen")
    return wahl.message.content or ""

def anthropic_text(response):
    """Anthropic: nur Text-Blöcke verbinden."""
    if getattr(response, "stop_reason", None) == "max_tokens":
        print("⚠️ Antwort abgeschnitten: max_tokens erhöhen")
    return "\n".join(b.text for b in response.content if b.type == "text")

def json_aus_text(text):
    """JSON aus einer Modellantwort lesen, auch mit ```json-Zäunen."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if "\n" in text else text
    start, ende = text.find("{"), text.rfind("}")
    return json.loads(text[start:ende + 1] if start != -1 else text)

def decisions_antwort(response):
    """Decisions-API (requests): erste Antwort, Ablehnung abfangen."""
    response.raise_for_status()                          # 4xx/5xx -> klare Fehlermeldung
    antworten = response.json()["answers"]               # LISTE
    erste = antworten[0]
    if erste.get("type") == "refusal":
        print("⚠️ refusal: das Modell hat keine Wahl getroffen")
    return erste

# Test ohne API:
print(json_aus_text('```json\n{"label": "SUPPORTED"}\n```'))
''')

md(r"""
## 5.3 Vektoren und FAISS-Index prüfen

Bei `AssertionError`, merkwürdigen Scores oder immer gleichen Treffern: Shapes, Typ und Normen ansehen.
""")

code(r'''
# BAUSTEIN 5.3 · pruefe_vektoren(chunk_vektoren, query_vektor, index=None)
import numpy as np

def pruefe_vektoren(chunk_vektoren, query_vektor, index=None):
    c = np.asarray(chunk_vektoren)
    q = np.asarray(query_vektor)
    print("Chunks:", c.shape, c.dtype, "| Query:", q.shape, q.dtype)
    if q.ndim == 1:
        print("⚠️ Query ist 1D -> für FAISS q.reshape(1, -1) bzw. encode([query])")
    if c.dtype != np.float32 or q.dtype != np.float32:
        print("⚠️ FAISS braucht float32 -> .astype('float32')")
    if c.shape[-1] != q.shape[-1]:
        print("⚠️ Dimensionen verschieden -> anderes Embedding-Modell für Query und Chunks?")
    nc = np.linalg.norm(c, axis=-1)
    nq = np.linalg.norm(q, axis=-1)
    print(f"Normen Chunks: min {nc.min():.3f}, max {nc.max():.3f} | Norm Query: {np.ravel(nq)[0]:.3f}")
    if not (np.allclose(nc, 1, atol=1e-3) and np.allclose(nq, 1, atol=1e-3)):
        print("⚠️ Nicht L2-normiert -> bei IndexFlatIP ist das Skalarprodukt NICHT die Cosine Similarity")
    if index is not None:
        print("Index: d =", index.d, "| Vektoren im Index (ntotal) =", index.ntotal)
        if index.d != q.shape[-1]:
            print("⚠️ Index-Dimension passt nicht zur Query")

# Test mit Attrappen-Vektoren:
rng = np.random.default_rng(0)
chunks_test = rng.normal(size=(5, 8)).astype("float32")
chunks_test /= np.linalg.norm(chunks_test, axis=1, keepdims=True)
pruefe_vektoren(chunks_test, rng.normal(size=8))         # absichtlich: 1D, float64, nicht normiert
''')

# ---------------------------------------------------------------------------
md(r"""
---
# TEIL 6 · Notfallplan, wenn eine API nicht geht

1. **Ruhe, Zeit begrenzen:** höchstens **5 Minuten** pro Setup-Problem.
2. **Aufsicht informieren**, wenn es ein Key- oder Guthabenproblem ist (`401`, `403`, `insufficient_quota`).
   Das liegt nicht bei dir.
3. **Code trotzdem fertig schreiben.** Kommentar in die Zelle, z. B.:
   ```python
   # Nicht ausführbar: 429 insufficient_quota (Key ohne Guthaben, Aufsicht informiert 09:15).
   # Erwartet: result["choice"] in {"SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"}.
   ```
4. **Erwartete Ausgabe beschreiben** (Typ, Form, Grössenordnung) und die nächste Aufgabe lösen.
   Spätere Aufgaben, die auf dem Resultat aufbauen: mit einem **Platzhalter** weiterarbeiten und ihn kennzeichnen,
   z. B. `antwort = "PLATZHALTER: API nicht erreichbar"`.
5. **Wechseln, falls erlaubt:** anderes Modell aus `.env.example` oder anderer Anbieter mit gleichem Muster
   (z. B. DeepInfra statt OpenAI für Chat). Nur, wenn die Aufgabe es zulässt, und im Kommentar begründen.
6. **Speichern:** Ctrl+S, und abgeben wie vorgegeben.

**Vor dem Start (2 Minuten):** Diagnose 1.1–1.3 ausführen, dann 1.4 mit `ONLINE_PRUEFEN = True`.
So weisst du, ob alle Keys gehen, bevor die erste Aufgabe davon abhängt.
""")

nb = new_notebook(cells=zellen)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbformat.write(nb, ZIEL)
print("geschrieben:", ZIEL.relative_to(WURZEL), "|", len(zellen), "Zellen")

if "--test" in sys.argv:
    from nbclient import NotebookClient
    test = nbformat.read(ZIEL, as_version=4)
    NotebookClient(test, timeout=120, kernel_name="python3",
                   resources={"metadata": {"path": str(ZIEL.parent)}}).execute()
    for z in test.cells:
        if z.cell_type == "code":
            for out in z.get("outputs", []):
                if out.get("output_type") == "error":
                    raise SystemExit(f"Fehler in Zelle: {out['ename']}: {out['evalue']}")
    print("Test: alle Zellen ohne Fehler ausgeführt (ohne API-Aufrufe)")
