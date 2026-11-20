"""Render the writer prompt for every evaluation dataset to writes/<name>/prompt.md.

The prompt holds only the class definitions, the vocabulary (fitted on unlabelled train text)
and the tensor layout. No dataset name, no labelled example, no test text.
"""

from __future__ import annotations

from warmdraft import data, writer
from warmdraft.features import fit_vocab

WRITES = data.ROOT / "writes"


def main() -> None:
    for name in data.EVAL_DATASETS:
        vocab = fit_vocab(data.vocab_pool(name))
        out = WRITES / name / "prompt.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(writer.render_prompt(data.SPECS[name], vocab), encoding="utf-8")
        print(f"{name}: {len(vocab)} terms -> {out}")


if __name__ == "__main__":
    main()
