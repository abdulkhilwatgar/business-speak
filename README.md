# Business Speak

A fine-tuned FLAN-T5-small model (80M parameters) that converts casual English into corporate business jargon — making it easier to write professional emails.

## Demo

Live on HuggingFace Spaces: [business-speak-api](https://ashkankhilwatgar-business-speak-api.hf.space)

## How it works

Input casual English, get corporate jargon back.

| Input | Output |
|---|---|
| "let's talk about this later" | "Let's circle back on this." |
| "we ran into a problem" | "We've encountered a critical issue." |
| "can you send me that file?" | "Could you share that document with me?" |

## Model

- **Architecture:** FLAN-T5-small (seq2seq, 80M params)
- **Training data:** ~2,075 hand-crafted and generated (casual, business-speak) pairs
- **Training:** 40 epochs on a DGX Spark (NVIDIA GB10), final loss ~1.31
- **HuggingFace repo:** [ashkankhilwatgar/business-speak](https://huggingface.co/ashkankhilwatgar/business-speak)

