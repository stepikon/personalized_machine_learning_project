"""Offline plumbing test: mock responses are NEVER actual experiment data.
Uses a temporary directory, does not contact a server, and deletes test outputs.
"""
from pathlib import Path
import tempfile
import argparse
import json
import csv
import lastfm_llm as m

def main():
    fake_calls = {"description": 0, "judge": 0}
    def fake_http(path, payload=None, timeout=600):
        if path == "/api/tags":
            return {"models": [{"name": "mock-gen", "digest": "mock-gen-digest"},
                               {"name": "mock-judge", "digest": "mock-judge-digest"}]}
        if path == "/api/version":
            return {"version": "MOCK"}
        assert path == "/api/chat"
        assert len(payload["messages"]) == 2  # no prior conversation
        content = payload["messages"][1]["content"]
        if payload["model"] == "mock-gen":
            fake_calls["description"] += 1
            r = {"description": "TEST ONLY: mixed musical properties."}
        else:
            fake_calls["judge"] += 1
            # Verify structured judge artist data contains no true activation labels.
            artists = json.loads(content.split("Artists:\n", 1)[1])
            assert all(set(a) == {"index", "artist", "tags"} for a in artists)
            r = {"predictions": [{"index": a["index"], "score": .5} for a in artists]}
        return {"message": {"content": json.dumps(r)}, "model": payload["model"], "done_reason": "stop"}
    original = m.http_json
    try:
        m.http_json = fake_http
        with tempfile.TemporaryDirectory(prefix="lastfm_mock_test_") as tmp:
            run = Path(tmp) / "pilot"
            common = dict(run_dir=run, seed=42, num_ctx=4096)
            m.prepare(argparse.Namespace(run_dir=run, inputs=m.ROOT / "inputs", n_features=50,
                                         seed=42, pilot=True))
            m.generate(argparse.Namespace(**common, model="mock-gen"))
            m.score(argparse.Namespace(**common, model="mock-judge", batch_size=30))
            assert fake_calls == {"description": 4, "judge": 8}
            m.analyze(argparse.Namespace(run_dir=run))
            # Resume must not call the model again.
            m.generate(argparse.Namespace(**common, model="mock-gen"))
            m.score(argparse.Namespace(**common, model="mock-judge", batch_size=30))
            assert fake_calls == {"description": 4, "judge": 8}
            with (run / "summary_metrics.csv").open(encoding="utf-8") as file:
                summary = list(csv.DictReader(file))
            assert len(summary) == 4
            assert all(float(r["ap_mean"]) == .5 and float(r["auroc_mean"]) == .5
                       for r in summary if r["method"] in {"top", "stratified", "constant"})
            assert len(m.read_jsonl(run / "judge_predictions.jsonl")) == 240
            assert (run / "lastfm_llm_metrics.png").stat().st_size > 1000
            assert (run / "lastfm_top_vs_stratified_ap.png").stat().st_size > 1000
    finally:
        m.http_json = original
    print("PASS — mock plumbing tested. No experimental outputs were retained.")

if __name__ == "__main__":
    main()
