import argparse, csv
from pathlib import Path
from scripts.llm_io import read_jsonl, write_jsonl, load_template, call_openai, extract_json

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--eval", default="artifacts/feature_eval_items.jsonl")
    ap.add_argument("--descriptions", required=True)
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default="prompts/score_description.txt")
    ap.add_argument("--model", default=None,
                    help="OpenAI model name. Required unless --export-prompts is used.")
    ap.add_argument("--export-prompts", default=None,
                    help="Export prompts instead of calling an API.")
    ap.add_argument("--resume", action="store_true")
    args=ap.parse_args()

    eval_rows={int(r["feature"]):r for r in read_jsonl(args.eval)}
    desc_rows={int(r["feature"]):r for r in read_jsonl(args.descriptions)}
    features=sorted(set(eval_rows)&set(desc_rows))
    print(f"Common features: {len(features)}")

    template=load_template(args.template)
    prompt_rows=[]
    for feat in features:
        er=eval_rows[feat]
        desc=desc_rows[feat]["description"]
        # IMPORTANT: deliberately omit activation and is_active from LLM prompt.
        movies="\n".join(
            f"{i}. title={e['title']} | genres={e['genres']}"
            for i,e in enumerate(er["examples"])
        )
        prompt=template.format(description=desc,movies=movies)
        prompt_rows.append({
            "feature":feat,
            "strategy":args.strategy,
            "description":desc,
            "prompt":prompt,
        })

    if args.export_prompts:
        write_jsonl(prompt_rows,args.export_prompts)
        print(f"Exported {len(prompt_rows)} prompts to {args.export_prompts}")
        return

    if not args.model:
        raise SystemExit("--model is required unless --export-prompts is used.")

    out_path=Path(args.out)
    out_path.parent.mkdir(parents=True,exist_ok=True)
    done=set()
    existing=[]
    if args.resume and out_path.exists():
        with out_path.open("r",encoding="utf-8",newline="") as f:
            for r in csv.DictReader(f):
                existing.append(r)
                done.add(int(r["feature"]))

    # Keep one row per held-out item.
    rows_out=list(existing)

    for n,pr in enumerate(prompt_rows,1):
        feat=pr["feature"]
        if feat in done:
            print(f"[{n}/{len(prompt_rows)}] feature={feat} already done")
            continue
        print(f"[{n}/{len(prompt_rows)}] scoring feature={feat}")
        raw=call_openai(pr["prompt"],args.model)
        parsed=extract_json(raw)
        if not isinstance(parsed,list):
            raise ValueError(f"Feature {feat}: expected JSON list.")
        er=eval_rows[feat]
        if len(parsed)!=len(er["examples"]):
            raise ValueError(
                f"Feature {feat}: model returned {len(parsed)} predictions "
                f"for {len(er['examples'])} movies."
            )
        probs={}
        for obj in parsed:
            idx=int(obj["index"])
            prob=float(obj["probability"])
            if not (0.0 <= prob <= 1.0):
                raise ValueError(f"Feature {feat}, index {idx}: probability out of range.")
            probs[idx]=prob
        if set(probs)!=set(range(len(er["examples"]))):
            raise ValueError(f"Feature {feat}: missing/duplicate indices.")

        for idx,e in enumerate(er["examples"]):
            rows_out.append({
                "feature":feat,
                "strategy":args.strategy,
                "model":args.model,
                "description":pr["description"],
                "item_index_in_prompt":idx,
                "item_idx":int(e["item_idx"]),
                "title":e["title"],
                "genres":e["genres"],
                "probability":probs[idx],
                "is_active":int(e["is_active"]),
                # activation is stored in output for later analysis, but WAS NOT shown to the LLM.
                "activation":float(e["activation"]),
            })

        fields=list(rows_out[0].keys())
        with out_path.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)

    print("Saved",args.out)

if __name__=="__main__":
    main()
