from __future__ import annotations
import json, re, time
from pathlib import Path

def read_jsonl(path):
    out=[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out

def write_jsonl(rows, path):
    path=Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")

def load_template(path):
    return Path(path).read_text(encoding="utf-8")

def extract_json(text):
    text=text.strip()
    # direct parse first
    try:
        return json.loads(text)
    except Exception:
        pass
    # tolerate fenced JSON
    m=re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S|re.I)
    if m:
        return json.loads(m.group(1).strip())
    # last-resort: outermost JSON array/object
    starts=[p for p in (text.find("["), text.find("{")) if p>=0]
    if not starts:
        raise ValueError(f"No JSON found in model output: {text[:300]}")
    start=min(starts)
    end=max(text.rfind("]"), text.rfind("}"))
    if end < start:
        raise ValueError(f"Incomplete JSON in model output: {text[:300]}")
    return json.loads(text[start:end+1])

def call_openai(prompt, model, retries=5):
    # Current OpenAI SDK / Responses API.
    # Set OPENAI_API_KEY in the environment before running.
    from openai import OpenAI
    client=OpenAI()
    last=None
    for attempt in range(retries):
        try:
            r=client.responses.create(model=model, input=prompt)
            return r.output_text
        except Exception as e:
            last=e
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"OpenAI call failed after {retries} attempts") from last
