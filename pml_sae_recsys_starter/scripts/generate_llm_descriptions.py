import argparse
from pathlib import Path
from scripts.llm_io import read_jsonl, write_jsonl, load_template, call_openai

def format_examples(examples):
    lines=[]
    for i,e in enumerate(examples):
        lines.append(
            f"{i}. title={e['title']} | genres={e['genres']} | activation={float(e['activation']):.4f}"
        )
    return "\n".join(lines)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--examples", required=True)
    ap.add_argument("--strategy", required=True, choices=["top","stratified"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default="prompts/generate_description.txt")
    ap.add_argument("--model", default=None,
                    help="OpenAI model name. Required unless --export-prompts is used.")
    ap.add_argument("--export-prompts", default=None,
                    help="Do not call an API; write prompt JSONL here.")
    ap.add_argument("--features", default=None,
                    help="Optional comma-separated feature IDs.")
    args=ap.parse_args()

    rows=read_jsonl(args.examples)
    wanted=None if args.features is None else {int(x) for x in args.features.split(",")}
    if wanted is not None:
        rows=[r for r in rows if int(r["feature"]) in wanted]

    template=load_template(args.template)
    prompts=[]
    for r in rows:
        prompt=template.format(
            feature=int(r["feature"]),
            examples=format_examples(r["examples"]),
        )
        prompts.append({"feature":int(r["feature"]),"strategy":args.strategy,"prompt":prompt})

    if args.export_prompts:
        write_jsonl(prompts,args.export_prompts)
        print(f"Exported {len(prompts)} prompts to {args.export_prompts}")
        return

    if not args.model:
        raise SystemExit("--model is required unless --export-prompts is used.")

    out=[]
    for n,p in enumerate(prompts,1):
        print(f"[{n}/{len(prompts)}] feature={p['feature']}")
        text=call_openai(p["prompt"],args.model).strip()
        # Description should be one sentence/plain text; strip accidental quotes.
        text=text.strip().strip('"')
        out.append({
            "feature":p["feature"],
            "strategy":args.strategy,
            "model":args.model,
            "description":text,
        })
        # Save incrementally so interruption is not catastrophic.
        write_jsonl(out,args.out)

    print("Saved",args.out)

if __name__=="__main__":
    main()
