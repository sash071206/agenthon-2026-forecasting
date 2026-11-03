"""Text layer: the House model reads the card's corpus and sizes near-term uncertainty.

Deliberately narrow and bounded. The model is asked one question — how eventful is the window
right after the as-of for these assets, judged only from documents dated on or before it — and
its answer maps to a variance multiplier clipped to [0.9, 1.3]. It never moves the centre of the
forecast. Any failure (no endpoint, timeout, refusal, unparseable reply) leaves the multiplier at
1.0, so the text layer can only nudge the width, never break a card.

House route contract (SUBMISSION_CLI.md): POST $MODEL_ENDPOINT/v1/chat/completions with
`Authorization: Bearer $MODEL_TOKEN` and `model = $MODEL_NAME`. Vendor-side tools are not used.
At most 2 requests per unit (budget is 25).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import urllib.request

MULT = {"calm": 0.9, "normal": 1.0, "elevated": 1.15, "high": 1.3}
MAX_CHARS = 14000
TIMEOUT_S = 75
MAX_TRIES = 2


def _corpus(text_dir: pathlib.Path, asof: str) -> list[tuple[str, str, str]]:
    """(date, name, text) for documents dated on or before the as-of, newest first."""
    docs: list[tuple[str, str, str]] = []
    if not text_dir.is_dir():
        return docs
    index = {}
    idx_path = text_dir / "corpus_index.json"
    if idx_path.exists():
        try:
            raw = json.loads(idx_path.read_text(errors="replace"))
            items = raw.get("documents", raw) if isinstance(raw, dict) else raw
            for it in items if isinstance(items, list) else []:
                if isinstance(it, dict):
                    name = str(it.get("path") or it.get("file") or "")
                    date = str(it.get("date") or it.get("timestamp") or it.get("published") or "")[:10]
                    if name:
                        index[pathlib.Path(name).name] = date
        except Exception:  # noqa: BLE001
            pass
    for p in sorted(text_dir.rglob("*")):
        if not p.is_file() or p.name == "corpus_index.json" or p.stat().st_size > 2_000_000:
            continue
        if p.suffix.lower() not in {".txt", ".md", ".json", ".html", ".htm", ""}:
            continue
        date = index.get(p.name, "")
        if not date:
            m = re.search(r"(20\d\d)[-_]?(\d\d)[-_]?(\d\d)", p.name)
            date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""
        if date and date > asof:
            continue  # never read anything dated after the cutoff
        try:
            docs.append((date, p.name, p.read_text(errors="replace")))
        except Exception:  # noqa: BLE001
            continue
    docs.sort(key=lambda d: d[0], reverse=True)
    return docs


def _prompt(card: dict, assets: list[str], asof: str, docs) -> str:
    title = card.get("task", {}).get("title", "")
    horizons = card.get("targets", {}).get("horizons", [])
    budget = MAX_CHARS
    parts = []
    for date, name, txt in docs:
        chunk = txt.strip().replace("\r", "")[: max(0, min(4000, budget))]
        if not chunk:
            continue
        parts.append(f"--- {name} (dated {date or 'undated'}) ---\n{chunk}")
        budget -= len(chunk)
        if budget <= 0:
            break
    corpus = "\n\n".join(parts) if parts else "(no documents)"
    return (
        "You are a risk analyst. Using ONLY the documents below (all dated on or before "
        f"{asof}), judge how eventful the next {max(horizons) if horizons else 'few'} business "
        f"day(s) after {asof} are likely to be for: {', '.join(assets)}.\n"
        f"Task title: {title}\n\n"
        "Consider scheduled central-bank decisions, major data releases, or acute stress that the "
        "documents say falls inside that window. Do not guess market direction.\n"
        "Answer with ONE line of JSON and nothing else: "
        '{"label": "calm" | "normal" | "elevated" | "high", "reason": "<= 25 words"}\n\n'
        f"DOCUMENTS:\n{corpus}"
    )


def _call(prompt: str) -> str:
    base = os.environ["MODEL_ENDPOINT"].rstrip("/")
    body = {
        "model": os.environ.get("MODEL_NAME", "house"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": 1500,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.environ.get('MODEL_TOKEN', '')}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:  # honours HTTP(S)_PROXY
        data = json.loads(r.read().decode("utf-8", errors="replace"))
    return str(data["choices"][0]["message"].get("content") or "")


def _parse(reply: str) -> tuple[str, str] | None:
    for m in re.finditer(r"\{[^{}]*\}", reply, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        label = str(obj.get("label", "")).strip().lower()
        if label in MULT:
            return label, str(obj.get("reason", ""))[:300]
    m = re.search(r"\b(calm|normal|elevated|high)\b", reply.lower())
    return (m.group(1), "") if m else None


def adjustment(text_dir: pathlib.Path, card: dict, assets: list[str], asof: str, info: dict) -> dict:
    if not os.environ.get("MODEL_ENDPOINT") or os.environ.get("QFBENCH_NETWORK", "") == "none":
        return {"used": False, "var_mult": 1.0, "why": "no House model endpoint in this run"}
    try:
        docs = _corpus(text_dir, asof)
        if not docs:
            return {"used": False, "var_mult": 1.0, "why": "no readable documents"}
        prompt = _prompt(card, assets, asof, docs)
    except Exception as exc:  # noqa: BLE001
        return {"used": False, "var_mult": 1.0, "why": f"corpus unreadable ({type(exc).__name__})"}
    last_err = ""
    for _ in range(MAX_TRIES):
        try:
            parsed = _parse(_call(prompt))
            if parsed:
                label, reason = parsed
                return {"used": True, "label": label, "reason": reason,
                        "var_mult": float(min(max(MULT[label], 0.9), 1.3)), "n_docs": len(docs)}
            last_err = "unparseable reply"
        except Exception as exc:  # noqa: BLE001
            last_err = type(exc).__name__
    return {"used": False, "var_mult": 1.0, "why": f"House model unavailable ({last_err})"}
