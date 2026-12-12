"""Validate the Sentry SDK envelopes against the harness's independent result log."""
import argparse
import csv
import math
import re
from experiment import CASES, VERSIONS
from collections import Counter, defaultdict
import json
from pathlib import Path
from sentry_sdk.envelope import Envelope


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate field {key}")
        result[key] = value
    return result


def result_index(path):
    rows = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    spec = {(v, name): (q, expected) for name, q, expected in CASES for v in VERSIONS}
    if not isinstance(rows, list):
        raise ValueError("Expected a list of experiment results")
    results = {}
    for row in rows:
        key = row["version"], row["case"]
        if key in results:
            raise ValueError(f"Duplicate result {key}")
        if key not in spec or (row["query"], row["expected"]) != spec[key]:
            raise ValueError(f"Question or expected answer differs from the case definition {key}")
        if not isinstance(row["answer"], str) or row["correct"] is not (
                row["answer"].strip(" .").lower() == spec[key][1].lower()):
            raise ValueError(f"Incorrect verdict for {key}")
        for field in ("input_tokens", "output_tokens", "tool_calls", "tool_misses"):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"Invalid {field} for {key}")
        if not finite(row["elapsed_ms"]) or row["elapsed_ms"] < 0:
            raise ValueError(f"Invalid elapsed time for {key}")
        results[key] = row
    if set(results) != set(spec):
        raise ValueError(f"Missing results {sorted(set(spec) - set(results))}")
    return results


def finite(n):
    return type(n) in (int, float) and math.isfinite(n)


def verify(run):
    groups = defaultdict(list)
    for path in (run / "envelopes").glob("*.envelope"):
        for item in Envelope.deserialize(path.read_bytes()).items:
            if item.type == "span":
                for span in json.loads(item.get_bytes(), object_pairs_hook=unique)["items"]:
                    groups[span["trace_id"]].append(span)
    results = result_index(run / "results.json")
    if len(groups) != len(results):
        raise ValueError("Expected one trace per result")
    table = []
    for trace_id, spans in groups.items():
        by_op = defaultdict(list)
        if not re.fullmatch("[a-f0-9]{32}", trace_id) or not int(trace_id, 16):
            raise ValueError("Invalid trace ID")
        seen = set()
        for span in spans:
            sid = span["span_id"]
            if not re.fullmatch("[a-f0-9]{16}", sid) or not int(sid, 16) or sid in seen:
                raise ValueError("Invalid or repeated span ID")
            seen.add(sid)
            start, end = span["start_timestamp"], span["end_timestamp"]
            if not finite(start) or not finite(end) or end < start:
                raise ValueError("Invalid timestamps")
            attrs = {k: v["value"] for k, v in span["attributes"].items()}
            by_op[attrs["gen_ai.operation.name"]].append((span, attrs))
        if set(by_op) - {"invoke_agent", "chat", "execute_tool"} or len(by_op["invoke_agent"]) != 1:
            raise ValueError("Unexpected operation or root count")
        (root, attrs), = by_op["invoke_agent"]
        if root.get("parent_span_id"):
            raise ValueError("Unexpected parent on root")
        variant, case = attrs["experiment.version"], attrs["experiment.case"]
        if (variant, case) not in results:
            raise ValueError("Unexpected or duplicate trace for case")
        row = results.pop((variant, case))
        model = by_op["chat"]
        tools = by_op["execute_tool"]
        if len(tools) > 1 or any(type(a["parcel.found"]) is not bool for _, a in tools):
            raise ValueError("Invalid lookup outcome")
        if len(model) != sum(a["parcel.found"] for _, a in tools):
            raise ValueError("Expected exactly one model call per lookup hit")
        for _, a in model:
            for field in ("input_tokens", "output_tokens"):
                n = a["gen_ai.usage." + field]
                if type(n) is not int or n <= 0:
                    raise ValueError("Invalid token count")
        children = model + tools
        if any(s["parent_span_id"] != root["span_id"] or s["start_timestamp"] > s["end_timestamp"]
               for s, _ in children):
            raise ValueError("Invalid parent or timestamps")
        observed = (len(tools), sum(not a["parcel.found"] for _, a in tools),
                    sum(a["gen_ai.usage.input_tokens"] for _, a in model),
                    sum(a["gen_ai.usage.output_tokens"] for _, a in model), attrs["parcel.reply"])
        fields = ("tool_calls", "tool_misses", "input_tokens", "output_tokens", "answer")
        if observed != tuple(row[k] for k in fields):
            raise ValueError(f"Harness and trace disagree: {variant}, {case}")
        model_ms = sum((s["end_timestamp"] - s["start_timestamp"]) * 1000 for s, _ in model)
        table.append({"version": variant, "case": case, "trace_id": trace_id,
                      "root_span_id": root["span_id"], "correct": row["correct"],
                      "tool_calls": len(tools), "tool_misses": row["tool_misses"],
                      "model_calls": len(model), "input_tokens": row["input_tokens"],
                      "output_tokens": row["output_tokens"], "model_ms": round(model_ms, 2)})
    if results:
        raise ValueError("Missing traces")
    table.sort(key=lambda r: (r["case"], r["version"]))
    with (run / "trace-index.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    for version in VERSIONS:
        totals = Counter()
        for r in table:
            if r["version"] == version:
                totals.update({k: r[k] for k in ("correct", "tool_calls", "tool_misses", "model_calls",
                                                  "input_tokens", "output_tokens")})
        print(version, dict(totals))
    print("Verified", len(groups), "trace IDs and", sum(map(len, groups.values())), "spans")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    verify(parser.parse_args().run)
