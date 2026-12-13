"""Writes the 12 prompts of step 0.1 (docs/discussions/predictive_pipelining.md) as full chat text.

usage: make_prompts.py <Vx checkout> <out dir>
"""

import pathlib
import sys

vx = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def chat(user):
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )


def source(rel):
    return (vx / rel).read_text()


def head(rel, share=0.6):
    lines = source(rel).splitlines(keepends=True)
    return "".join(lines[: int(len(lines) * share)])


def fenced(rel, text):
    lang = {"py": "python", "rs": "rust", "c": "c"}[rel.rsplit(".", 1)[1]]
    return f"`{rel}`:\n\n```{lang}\n{text}```"


prompts = {
    "edit1": f"{fenced('scripts/tools/gen_error_index.py', source('scripts/tools/gen_error_index.py'))}\n\n"
    "Add a type hint to every function parameter and return value. "
    "Output the whole file, and change nothing else.",
    "edit2": f"{fenced('src/hash.rs', source('src/hash.rs'))}\n\n"
    "Add a `///` doc comment above every function that has none. "
    "Output the whole file, and change nothing else.",
    "edit3": f"{fenced('runtime/vx_mlir_shims.c', source('runtime/vx_mlir_shims.c'))}\n\n"
    "Add a one-line comment above every function that says what it does. "
    "Output the whole file, and change nothing else.",
    "complete1": f"{fenced('src/report.rs', head('src/report.rs'))}\n\n"
    "This file stops in the middle. Continue it from exactly where it stops. "
    "Output only the rest of the file.",
    "complete2": f"{fenced('scripts/tools/check_doc_examples.py', head('scripts/tools/check_doc_examples.py'))}\n\n"
    "This file stops in the middle. Continue it from exactly where it stops. "
    "Output only the rest of the file.",
    "complete3": f"{fenced('src/session.rs', head('src/session.rs'))}\n\n"
    "This file stops in the middle. Continue it from exactly where it stops. "
    "Output only the rest of the file.",
    "write1": "Write a Python module with a class LRUCache that has get, put and a capacity, "
    "built on OrderedDict. Add pytest tests for it.",
    "write2": "Write a C function `int parse_csv_line(const char *line, char **fields, int max_fields)` "
    "that handles quoted fields and doubled quotes inside them. Add a main() that tests it.",
    "write3": "Write a Rust struct RingBuffer<T> with new, push, pop, len, is_empty and an iterator. "
    "Add unit tests.",
    "explain1": f"{fenced('src/suggest.rs', source('src/suggest.rs'))}\n\nExplain what this code does, function by function.",
    "explain2": f"{fenced('src/decline.rs', source('src/decline.rs'))}\n\nExplain what this code does, function by function.",
    "explain3": f"{fenced('src/error.rs', source('src/error.rs'))}\n\nExplain what this code does, function by function.",
}

for name, user in prompts.items():
    (out / f"{name}.txt").write_text(chat(user))
print(len(prompts), "prompts in", out)
