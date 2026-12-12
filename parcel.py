"""Run a shipping-desk agent on fictional parcels and capture its Sentry spans."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import unicodedata
from experiment import CASES
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import sentry_sdk
from sentry_sdk.transport import Transport
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
MODEL = "Xenova/flan-t5-small"
REVISION = "311454e83bc784267fd7eef5940ee854144abbec"
FILES = {
    "tokenizer.json": "d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335",
    "onnx/encoder_model_int8.onnx": "e0aadc36f3fbffb122c16d62ac0d4e70e63583f056b5a12d034eca93d4df9131",
    "onnx/encoder_model.onnx": "07153ef2fd6eae4ccc29e579c66d3829ac40bbfc26fdc0b6a590cd3f55422b67",
    "onnx/decoder_model_int8.onnx": "5d0fdcbca5a00f8c15b3c4e3b6ad0b817a542830b653895e7805c8923c4b3c1a",
}
PARCELS = {"PX-1042": "delivered", "PX-2186": "in transit"}



def prepare_model():
    model_dir = ROOT / "model"
    model_dir.mkdir(exist_ok=True)
    for resource, digest in FILES.items():
        path = model_dir / Path(resource).name
        if not path.exists():
            with urlopen(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{resource}", timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Downloaded file failed its checksum: {resource}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid model file: {path.name}")
    return model_dir


class LocalModel:
    def __init__(self, directory, encoder_file):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.encoder, self.decoder = [
            ort.InferenceSession(str(directory / filename), options, providers=["CPUExecutionProvider"])
            for filename in (encoder_file, "decoder_model_int8.onnx")
        ]

    def answer(self, prompt):
        encoded = self.tokenizer.encode(prompt).ids
        ids = np.array([encoded], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = self.encoder.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
        generated = [0]  # T5 decoder start token
        for _ in range(16):
            logits, = self.decoder.run(["logits"], {
                "input_ids": np.array([generated], dtype=np.int64),
                "encoder_attention_mask": mask,
                "encoder_hidden_states": hidden,
            })
            token = int(logits[0, -1].argmax())
            generated.append(token)
            if token == 1:  # end of sequence
                break
        return self.tokenizer.decode(generated[1:]), len(encoded), len(generated) - 1


def extract_ids(text, version):
    if version != "fixed":
        return [word for word in text.split() if word.startswith("PX-")][:1]
    def boundary(ch):
        # A combining mark, hidden joiner or digit cannot delimit an identifier.
        return ch.isspace() or (ch not in "-_" and unicodedata.category(ch)[0] in {"P", "S", "Z"})

    found = {}
    for match in re.finditer(r"PX-[0-9]{4}", text, re.IGNORECASE | re.ASCII):
        if match.start() and not boundary(text[match.start() - 1]):
            continue
        if match.end() < len(text) and not boundary(text[match.end()]):
            continue
        found[match.group().upper()] = None
    return list(found)


def traced(operation, label, **attributes):
    return sentry_sdk.start_span(name=f"{operation} {label}", attributes={
        "sentry.op": f"gen_ai.{operation}", "gen_ai.operation.name": operation,
        "gen_ai.agent.name": "Parcel Desk", **attributes,
    })


def process(model, text, version, case):
    start = perf_counter()
    ids = extract_ids(text, version)
    result = {"tool_calls": 0, "tool_misses": 0, "input_tokens": 0, "output_tokens": 0}
    with traced("invoke_agent", "Parcel Desk", **{"experiment.version": version, "experiment.case": case}) as root:
        if len(ids) != 1:
            answer = "ask for one parcel ID"
        else:
            with traced("execute_tool", "lookup_parcel", **{"gen_ai.tool.name": "lookup_parcel"}) as tool:
                status = PARCELS.get(ids[0])
                tool.set_attribute("parcel.found", status is not None)
                result.update(tool_calls=1, tool_misses=int(status is None))
            if status is None:
                answer = "not found"
            else:
                prompt = f"Answer the question using the context. Context: The parcel status is {status}. Question: What is the parcel status?"
                with traced("chat", MODEL, **{"gen_ai.request.model": MODEL, "gen_ai.provider.name": "local"}) as span:
                    answer, n_in, n_out = model.answer(prompt)
                    span.set_attribute("gen_ai.usage.input_tokens", n_in)
                    span.set_attribute("gen_ai.usage.output_tokens", n_out)
                    span.set_attribute("gen_ai.response.model", MODEL)
                    result.update(input_tokens=n_in, output_tokens=n_out)
        root.set_attribute("parcel.reply", answer)
    return {**result, "answer": answer, "elapsed_ms": round((perf_counter() - start) * 1000, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--send", action="store_true", help="Send synthetic traces to the SENTRY_DSN project")
    parser.add_argument("--out", type=Path, default=Path("run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    directory = prepare_model()
    quantized = LocalModel(directory, "encoder_model_int8.onnx")
    mixed = LocalModel(directory, "encoder_model.onnx")
    for model in (quantized, mixed):
        model.answer("Question: What color is the sky? Context: The sky is blue.")  # warm-up
    dump = args.out / "envelopes"
    if not args.send and dump.exists() and any(dump.iterdir()):
        parser.error("Choose a new output directory to avoid mixing runs")
    dump.mkdir(exist_ok=True)
    sequence = itertools.count(1)
    class Capture(Transport):
        def capture_envelope(self, envelope):
            (dump / f"{next(sequence):04}.envelope").write_bytes(envelope.serialize())

    sentry_sdk.init(dsn=os.environ["SENTRY_DSN"] if args.send else "https://local@localhost/1",
                    transport=None if args.send else Capture, traces_sample_rate=1.0,
                    default_integrations=False, auto_enabling_integrations=False,
                    release="parcel-desk@1", environment="synthetic-lab")
    rows = []
    for name, query, expected in CASES:
        for version, model in (("baseline", quantized), ("encoder_only", mixed), ("fixed", mixed)):
            sentry_sdk.new_trace()
            result = process(model, query, version, name)
            observed = result["answer"].strip(" .").lower()
            rows.append(dict(case=name, version=version, query=query, expected=expected,
                             correct=(observed == expected.lower()), **result))
    sentry_sdk.flush(timeout=10)
    (args.out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for version in ("baseline", "encoder_only", "fixed"):
        selected = [row for row in rows if row["version"] == version]
        print(version, sum(r["correct"] for r in selected), "/", len(selected), "correct")


if __name__ == "__main__":
    main()
