#!/usr/bin/env python3
"""Download the three datasets into data/{name}/items.jsonl + manifest.json."""
import json, os, datetime
from pathlib import Path
from datasets import load_dataset

HERE = Path(__file__).parent
DATA = HERE / "data"

SOURCES = [
    dict(name="rule_qa",                  hf_id="nguha/legalbench", config="rule_qa",                 split="test"),
    dict(name="citation_prediction_open", hf_id="nguha/legalbench", config="citation_prediction_open", split="test"),
    dict(name="halluc_heads",             hf_id="obalcells/hallucination-heads-longfact-augmented-legal",
         config="Meta-Llama-3.1-8B-Instruct", split="test"),
]

for s in SOURCES:
    print(f"[fetch] {s['name']}  <-  {s['hf_id']} ({s['config']}/{s['split']})")
    ds = load_dataset(s["hf_id"], s["config"])[s["split"]]
    out_dir = DATA / s["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath = out_dir / "items.jsonl"
    with open(jpath, "w") as f:
        for ex in ds:
            f.write(json.dumps(ex) + "\n")
    manifest = dict(
        name=s["name"],
        hf_id=s["hf_id"],
        config=s["config"],
        split=s["split"],
        n_items=len(ds),
        fields=list(ds[0].keys()),
        fetched_at=datetime.datetime.utcnow().isoformat() + "Z",
        items_file="items.jsonl",
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    size_mb = jpath.stat().st_size / 1e6
    print(f"  -> {jpath.relative_to(HERE)}  ({manifest['n_items']} items, {size_mb:.2f} MB)")
print("\nDone.")
