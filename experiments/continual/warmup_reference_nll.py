"""Fixed canonical boxed-answer likelihood probe; independent of reward parsing."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-files", nargs="+", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    rows = []
    for file in args.val_files:
        rows.extend(pq.read_table(file, columns=["prompt", "reward_model", "data_source"]).to_pylist())
    assert len(rows) == 560
    prepared = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        reference = "\\boxed{" + str(row["reward_model"]["ground_truth"]) + "}"
        context = tokenizer.encode(prompt, add_special_tokens=False)
        target = tokenizer.encode(reference, add_special_tokens=False)
        assert context and target and len(context) + len(target) <= 4096
        prepared.append((row, context, target))
    if args.preflight_only:
        print(f"REFERENCE NLL PREFLIGHT PASSED: {len(prepared)} fixed answers, no GPU allocation", flush=True)
        return
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                               trust_remote_code=True).to("cuda:0").eval()
    output = []; totals = defaultdict(lambda: dict(nll_sum=0.0, tokens=0, questions=0))
    with torch.inference_mode():
        for row, context, target in prepared:
            ids = torch.tensor([context + target], device="cuda:0")
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            predictions = logits[:, len(context)-1:-1, :].float()
            loss = F.cross_entropy(predictions.reshape(-1, predictions.shape[-1]),
                                   ids[:, len(context):].reshape(-1), reduction="sum").item()
            source = row["data_source"]
            totals[source]["nll_sum"] += loss
            totals[source]["tokens"] += len(target)
            totals[source]["questions"] += 1
            key = hashlib.sha256((source + "\0" + json.dumps(row["prompt"], sort_keys=True)).encode()).hexdigest()
            output.append(dict(question=key, source=source, nll_sum=loss, tokens=len(target)))
            del logits, predictions, ids
    result = dict(probe="canonical boxed answer conditioned on prompt; excludes reasoning and EOS",
        model=args.model, totals=dict(totals), questions=output)
    for t in result["totals"].values():
        t["nll_per_token"] = t["nll_sum"] / t["tokens"]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("REFERENCE NLL " + json.dumps(result["totals"]), flush=True)


if __name__ == "__main__":
    main()
