"""Compare three ToolUse scoring formats on the same saved generations."""

import argparse
import json
import re
import runpy
from collections import Counter
from pathlib import Path


SAME_LINE = re.compile(r"\bAction:[ \t]*\w+[^\n]*?\bAction Input:")
TAGGED = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
FENCED = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
MODES = ("original", "same_line", "same_line_or_json")


def decode_calls(payload):
    if isinstance(payload, list):
        calls = []
        for item in payload:
            decoded = decode_calls(item)
            if not decoded:
                return []
            calls.extend(decoded)
        return calls
    if not isinstance(payload, dict):
        return []
    if "tool_calls" in payload:
        return decode_calls(payload["tool_calls"])
    if "function" in payload:
        return decode_calls(payload["function"])
    name = payload.get("name", payload.get("Action"))
    arguments = payload.get("arguments", payload.get("Action_Input"))
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if isinstance(name, str) and name and isinstance(arguments, dict):
        return [(name, arguments)]
    return []


def extract_json_calls(output):
    answer = output.rsplit("</think>", 1)[-1].strip()
    parts = TAGGED.findall(answer) or FENCED.findall(answer) or [answer]
    calls = []
    for part in parts:
        try:
            decoded = decode_calls(json.loads(part))
        except json.JSONDecodeError:
            return []
        if not decoded:
            return []
        calls.extend(decoded)
    return calls


def compare(output, ground_truth, original_scorer):
    original = original_scorer(output, ground_truth)
    text_ok = not original["incorrect_format"] or bool(SAME_LINE.search(output))
    calls = extract_json_calls(output)
    expected = decode_calls(json.loads(ground_truth))
    assert expected, ground_truth
    json_correct = (
        bool(calls)
        and Counter(name for name, _ in calls) == Counter(name for name, _ in expected)
        and {k: v for _, args in calls for k, v in args.items()}
        == {k: v for _, args in expected for k, v in args.items()}
    )
    return {
        "original": {"score": int(original["score"]), "format_ok": not original["incorrect_format"]},
        "same_line": {"score": int(original["score"]), "format_ok": text_ok},
        "same_line_or_json": {"score": int(bool(original["score"]) or json_correct),
                              "format_ok": text_ok or bool(calls)},
        "json_calls": calls,
    }


def summarize(path, original_scorer, questions):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == questions * 8, (path, len(rows))
    counts = Counter(row.get("uid", row["input"]) for row in rows)
    assert len(counts) == questions and set(counts.values()) == {8}, counts
    scored = []
    for index, row in enumerate(rows, 1):
        result = compare(row["output"], row["gts"], original_scorer)
        assert result["original"]["score"] == row["score"], (path, index, "score")
        if "incorrect_format" in row:
            assert result["original"]["format_ok"] == (not row["incorrect_format"]), (path, index, "format")
        scored.append(dict(line=index, **result))
    detailed = path.with_name("rescored.jsonl")
    detailed.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scored))
    return {
        "questions": questions,
        "responses": len(rows),
        "responses_with_json_calls": sum(bool(row["json_calls"]) for row in scored),
        "modes": {
            mode: {
                "correct": sum(row[mode]["score"] for row in scored),
                "format_ok": sum(row[mode]["format_ok"] for row in scored),
            }
            for mode in MODES
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=68)
    parser.add_argument("generations", nargs="+", type=Path)
    args = parser.parse_args()
    scorer = runpy.run_path(str(args.scorer))["compute_score"]
    results = {path.parent.name: summarize(path, scorer, args.questions) for path in args.generations}
    print(json.dumps(results, indent=2))
