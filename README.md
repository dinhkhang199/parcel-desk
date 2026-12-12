# Parcel Desk

A local experiment for the DEV Sentry Agent Tracing Challenge. A shipping-desk assistant looks up a fictional parcel and uses FLAN-T5 to answer from the retrieved status. A missing record or ambiguous request takes a deterministic fallback. All seven example queries and both parcel records are synthetic.

[Watch the 21-second replay](Parcel-Desk-demo.mp4) · [Trace index](recorded/trace-index.csv) · [All responses](recorded/results.json)

## What the traces showed

For `Track PX-1042`, the lookup succeeded in all three versions. On this Windows CPU with ONNX Runtime 1.32.0, the INT8 encoder and INT8 decoder produced only whitespace until the 16-token generation limit. Switching just the encoder to the FP32 export produced “delivered” in two output tokens. The measured model spans for that request were 193.00 ms and 27.27 ms. These are individual observations following a warm-up with no claim about speed on other machines. The decoder, tokenizer, generation cap and question stayed the same.

The punctuation case failed earlier. The baseline passed `PX-1042.` to the tool, got a miss and returned “not found”. In the fixed version, the extractor recognized a complete parcel ID at a word boundary. It also handled parentheses and lowercase, rejected overlong codes, and asked for clarification when two different codes appeared. A genuinely unknown code still produced “not found”.

| Seven identical queries per version | Correct replies | Lookup calls | Lookup misses | Model calls | Input tokens | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT8 encoder, baseline parsing | 1 | 5 | 3 | 2 | 50 | 32 |
| FP32 encoder, baseline parsing | 2 | 5 | 3 | 2 | 50 | 4 |
| FP32 encoder, fixed parsing | 7 | 5 | 1 | 4 | 102 | 10 |

Completing more valid requests increased total tokens from 82 to 112 across the seven cases. Input counts include the tokenizer's end marker. Output counts include the generated end marker when present and exclude the decoder's start token. The model ran locally on CPU, with zero inference API fees. Electricity was not metered.

## Reproduce

Tested on Windows x64 and Python 3.12. The first run downloads four files (about 238 MB in total) from the model repository at a pinned revision, verifies SHA-256 and caches them next to the script. Later runs work offline.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe parcel.py --out my-run
.\.venv\Scripts\python.exe check_evidence.py my-run
```

Each question and version gets a fresh trace. The checker decodes the SDK envelopes, checks the parent span IDs and token counts, compares each reply and tool outcome to the independent result log and writes a CSV. Raw timestamps on Windows can differ from monotonic durations around span boundaries. Timings vary from run to run.

The included replay is 21 seconds long. The `recorded` directory holds a copy of the measured result log, CSV and SDK span records. Machine and thread metadata have been removed from those records. Run `check_evidence.py recorded` to verify them. A separate follow-up check used two inputs supplied by an OpenCode agent. `PX-1042, PX-1042` made exactly one lookup and answered “delivered”. `PX-21861` requested a valid ID without calling the tool. These two cases are outside the seven-case table.

## Cloud submission status

The recorded run used a disk transport. No data from this run was sent to Sentry Cloud. To capture the same synthetic requests in a designated project, provide its DSN via the `SENTRY_DSN` environment variable and run `parcel.py --send --out cloud-run`. The challenge requires a live Sentry project screenshot and an English DEV post with the challenge tag. This package is a local demo and draft.

OpenAI Codex implemented the harness and generated the fictional fixtures. The ONNX weights are Xenova's conversion of Google's FLAN-T5-small. The model files can be retrieved from the pinned repository and are not included in the ZIP.

[DEV challenge](https://dev.to/challenges/sentry-2026-12-02) · [Sentry manual agent instrumentation](https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/) · [ONNX model revision](https://huggingface.co/Xenova/flan-t5-small/tree/311454e83bc784267fd7eef5940ee854144abbec) · [Original model card](https://huggingface.co/google/flan-t5-small)

## Local QA revision, 13 December 2026

Run `python test_replay.py -v` after installing the pinned dependencies. The verifier checks all three versions against the same seven questions in experiment.py. It recomputes each verdict from the recorded reply, rejects duplicate cases, missing results, inconsistent counts and spans, and checks for exactly one chat per successful lookup. The original recording and demo remain unchanged. The updated parser rejects partial IDs next to a Unicode letter, number or combining mark. The regression cases are separate from the original seven. These checks test internal consistency. They do not authenticate the origin of the files or show a cloud submission. OpenAI Codex prepared the revision.
