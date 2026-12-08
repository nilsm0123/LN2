"""Attrappen (Fakes) für die Offline-Übungen zu Woche 12.

Sie ersetzen, was im Original ein Modell oder eine API braucht, und verhalten sich nach
aussen gleich: gleiche Funktionsnamen, gleiche Parameter, gleiche Form der Rückgabe.
Darum funktioniert der Code aus den Original-Übungen hier unverändert, nur ohne Netz.

- SimEmbedder      statt SentenceTransformer  (.encode(...))
- FakeChatClient   statt OpenAI(base_url=DeepInfra)  (.chat.completions.create(...))
- fake_post        statt requests.post an die Decisions API
- tokens_schaetzen grobe Token-Schätzung statt eines echten Tokenizers

Die Vektoren sind simuliert (Stichwortzählung, siehe tools/w12_daten.py).
"""
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ Tokens
def tokens_schaetzen(text, modell="multilingual"):
    """Grobe Schätzung der Anzahl Tokens (inkl. 2 Sondertokens).

    modell="english":      WordPiece-ähnlich; kurze englische Wörter 1 Token, lange und
                           nicht-englische Wörter zerfallen in Stücke.
    modell="multilingual": SentencePiece-ähnlich; Wörter bis 6 Zeichen 1 Token, längere
                           etwa 1 Token pro 5 Zeichen.
    Echte Zahlen liefert nur der Tokenizer des Modells.
    """
    stuecke = re.findall(r"\w+|[^\w\s]", text)
    n = 2
    for w in stuecke:
        if not w[0].isalnum():
            n += 1
        elif modell == "english":
            if w.isascii():
                n += 1 if len(w) <= 10 else math.ceil(len(w) / 6)
            else:
                n += math.ceil(len(w) / 3)
        else:
            n += 1 if len(w) <= 6 else math.ceil(len(w) / 5)
    return n


# --------------------------------------------------------------- Embedder
class SimEmbedder:
    """Verhält sich wie SentenceTransformer.encode, kennt aber nur gespeicherte Texte."""

    def __init__(self, texte, vektoren, name="sim-multilingual", max_seq_length=128):
        self._v = {t: np.asarray(v, dtype="float32") for t, v in zip(texte, vektoren)}
        self.name = name
        self.max_seq_length = max_seq_length

    @classmethod
    def esports(cls, data):
        data = Path(data)
        dims = json.loads((data / "meta.json").read_text(encoding="utf-8"))["es_dims"]
        ch = pd.read_csv(data / "es_chunks.csv").merge(pd.read_csv(data / "es_emb_chunks.csv"), on="chunk_id")
        qu = pd.read_csv(data / "es_queries.csv").merge(pd.read_csv(data / "es_emb_queries.csv"), on="query_id")
        texte = list(ch["chunk_text"]) + list(qu["query"])
        vektoren = list(ch[dims].to_numpy()) + list(qu[dims].to_numpy())
        return cls(texte, vektoren)

    def get_embedding_dimension(self):
        return len(next(iter(self._v.values())))

    def encode(self, sentences, convert_to_numpy=True, normalize_embeddings=False, **_):
        einzeln = isinstance(sentences, str)
        liste = [sentences] if einzeln else list(sentences)
        fehlend = [t for t in liste if t not in self._v]
        if fehlend:
            raise KeyError("Attrappe: Für diesen Text gibt es keinen gespeicherten Vektor: "
                           f"{fehlend[0][:60]!r}. Nur Chunks und Fragen aus den Daten sind bekannt.")
        m = np.array([self._v[t] for t in liste], dtype="float32")
        if normalize_embeddings:
            m = m / np.linalg.norm(m, axis=1, keepdims=True)
        return m[0] if einzeln else m


# ------------------------------------------------------------ Chat-Client
class FakeChatClient:
    """Verhält sich wie OpenAI(...).chat.completions.create für DeepInfra.

    Die Antwort hängt von Stichwörtern in der letzten User-Nachricht ab (bei
    «Context ... Question:» nur von der Frage). Wie die echte API ist sie zustandslos:
    Sie kennt nur, was in messages mitgeschickt wird.
    """

    def __init__(self, pfad):
        cfg = json.loads(Path(pfad).read_text(encoding="utf-8"))
        self._regeln, self._sonst = cfg["regeln"], cfg["sonst"]
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.aufrufe = 0

    def _create(self, *, model, messages, max_tokens=None, temperature=None):
        if not isinstance(messages, list) or not messages:
            raise TypeError("messages muss eine nicht leere Liste von Dictionaries sein")
        for m in messages:
            if not isinstance(m, dict) or set(m) != {"role", "content"}:
                raise ValueError(f"Jede Nachricht braucht genau 'role' und 'content': {m!r}")
            if m["role"] not in ("system", "user", "assistant"):
                raise ValueError(f"Unbekannte Rolle: {m['role']!r}")
        if messages[-1]["role"] != "user":
            raise ValueError("Die letzte Nachricht muss von der Rolle 'user' sein")
        self.aufrufe += 1
        letzte = messages[-1]["content"]
        frage = letzte.split("Question:")[-1]
        text = next((r["antwort"] for r in self._regeln if r["wenn"].lower() in frage.lower()),
                    self._sonst)
        if max_tokens is not None:
            woerter = text.split()
            if len(woerter) > max_tokens:
                text = " ".join(woerter[:max_tokens])
        prompt_tokens = sum(tokens_schaetzen(m["content"]) for m in messages)
        return SimpleNamespace(
            model=model,
            choices=[SimpleNamespace(index=0, finish_reason="stop",
                                     message=SimpleNamespace(role="assistant", content=text))],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens,
                                  completion_tokens=tokens_schaetzen(text)),
        )


# ---------------------------------------------------------- Decisions API
class _Antwort:
    def __init__(self, status, daten):
        self.status_code, self._daten = status, daten

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self._daten.get('error')}")

    def json(self):
        return self._daten


def fake_post(url, headers=None, json=None, timeout=None, data_dir=None):
    """Verhält sich wie requests.post an https://api.openai.com/v1/decisions.

    Kennt die Antworten aus ab_decisions.csv: Der input muss «Answer:» gefolgt von einer
    dieser Antworten enthalten.
    """
    if not url.endswith("/v1/decisions"):
        return _Antwort(404, {"error": f"unbekannte URL {url}"})
    if not headers or not str(headers.get("Authorization", "")).startswith("Bearer "):
        return _Antwort(401, {"error": "Authorization-Header mit 'Bearer <key>' fehlt"})
    if not isinstance(json, dict) or not {"model", "input", "questions"} <= set(json):
        return _Antwort(400, {"error": "json braucht model, input und questions"})
    if not isinstance(json["questions"], list):
        return _Antwort(400, {"error": "questions muss eine Liste sein"})
    data_dir = Path(data_dir) if data_dir else Path(__file__).parent / "data"
    dec = pd.read_csv(data_dir / "ab_decisions.csv")
    antwort_text = json["input"].split("Answer:")[-1].strip()
    zeile = dec[dec["answer"] == antwort_text]
    antworten = []
    for q in json["questions"]:
        if zeile.empty or zeile.iloc[0]["type"] == "refusal":
            antworten.append({"type": "refusal", "name": q.get("name")})
            continue
        z = zeile.iloc[0]
        antworten.append({
            "type": "choice", "name": q.get("name"), "choice": z["choice"],
            "confidence": float(z["confidence"]),
            "probabilities": {"SUPPORTED": float(z["p_supported"]),
                              "CONTRADICTED": float(z["p_contradicted"]),
                              "INSUFFICIENT_EVIDENCE": float(z["p_insufficient"])},
        })
    return _Antwort(200, {"model": json["model"], "answers": antworten})
