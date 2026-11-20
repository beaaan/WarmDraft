You are writing the initial weights of a small neural-network text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

{description}

Classes, in output order: {class_list}

## The network

- Input: a binary bag-of-words vector over the {vocab_size} vocabulary terms listed below. A term is 1 if it occurs in the text, else 0. Terms are lowercased unigrams and bigrams (two tokens joined by one space). Placeholders: `<url>` any link, `<phone>` a phone number, `<email>` an email address, `<num>` any number, and masked fields such as `<money>`, `<name>`, `<date>`, `<time>`.
- Hidden layer: exactly 16 units, `h_j = ReLU(bias_j + sum over terms of weight_j[term] * x[term])`.
- Output layer: one logit per class, `logit_c = bias_c + sum_j weight_c[j] * h_j`, followed by softmax.

Every weight you do not write starts near zero, and the network will afterwards be trained on labelled examples starting from your weights. Make each hidden unit a detector for one recognisable cue, give it a short descriptive name, and connect it to the classes it is evidence for.

## Rules

- Exactly 16 hidden units. Each has a `name`, a `bias` in [-1, 1], and `weights`: at most 60 vocabulary terms, each with a weight in [-3, 3]. Use only terms copied exactly from the vocabulary; terms not in it are discarded.
- Output: `bias` with one number per class and `weights` with, per class, a list of 16 numbers (one per hidden unit, in order), all in [-3, 3].
- Reply with one JSON object and nothing else, in this shape:

```json
{{
  "hidden_units": [
    {{"name": "...", "bias": 0.0, "weights": {{"term": 1.5, "other term": -0.5}}}}
  ],
  "output": {{
    "bias": {bias_example},
    "weights": {weights_example}
  }}
}}
```

## Vocabulary ({vocab_size} terms, most frequent first)

{vocab}
