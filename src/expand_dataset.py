"""
expand_dataset.py
-----------------
Uses the Gemini API (free tier) to generate (casual, business-speak) training pairs
and appends them to business_speak_train.jsonl.

Setup:
    pip install google-generativeai
    Get a free API key at: aistudio.google.com/app/apikey

Usage:
    python expand_dataset.py --api-key YOUR_KEY_HERE
    python expand_dataset.py --api-key YOUR_KEY_HERE --n 1820 --output business_speak_train.jsonl
"""

import json
import time
import argparse
import google.generativeai as genai

PREFIX = "Translate to business speak: "

PROMPT_TEMPLATE = """You generate training data for a model that converts casual English into corporate business-speak jargon.

Business speak means using buzzwords and corporate filler phrases, for example:
- "circle back" instead of "talk later"
- "leverage" instead of "use"
- "bandwidth" instead of "time/capacity"
- "sync" instead of "meeting/chat"
- "align" instead of "agree"
- "loop in" instead of "include/tell"
- "move the needle" instead of "make progress"
- "low-hanging fruit" instead of "easy wins"
- "deep dive" instead of "look closely"
- "touch base" instead of "check in"
- "action item" instead of "task"
- "take this offline" instead of "discuss privately"
- "boil the ocean" instead of "do too much"
- "socialize the idea" instead of "share the idea"

Generate {n} new training pairs. Rules:
- Cover a mix of email contexts: scheduling, follow-ups, requests, feedback, updates, closings, urgency
- Each casual input should be 1-2 sentences
- The business-speak output must be genuinely jargon-heavy, not just formal
- Avoid duplicating these inputs: {existing_sample}

Return ONLY a JSON array, no explanation, no markdown:
[
  {{"casual": "let's talk about this", "business": "Let's circle back on this."}},
  {{"casual": "we need to fix this now", "business": "This requires immediate action items."}}
]"""


def load_existing(path: str) -> list[dict]:
    pairs = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    pairs.append(json.loads(line))
    except FileNotFoundError:
        pass
    return pairs


def parse_response(raw: str) -> list[dict]:
    raw = raw.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:])
    if raw.endswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[:-1])
    return json.loads(raw.strip())


def expand(api_key: str, n: int, output_path: str, batch_size: int = 50):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash-lite")

    existing = load_existing(output_path)
    existing_inputs = [
        p["input"].replace(PREFIX, "") for p in existing
    ]
    print(f"Existing pairs: {len(existing)}. Generating {n} more...")

    new_pairs = []
    generated = 0

    while generated < n:
        this_batch = min(batch_size, n - generated)
        # Pass last 20 inputs to avoid duplicates
        sample = existing_inputs[-20:] if existing_inputs else []

        prompt = PROMPT_TEMPLATE.format(
            n=this_batch,
            existing_sample=json.dumps(sample)
        )

        try:
            response = model.generate_content(prompt)
            batch = parse_response(response.text)
        except Exception as e:
            print(f"  Error on batch (will retry in 5s): {e}")
            time.sleep(5)
            continue

        with open(output_path, "a") as f:
            for item in batch:
                # Handle whatever key name Gemini decides to use
                business_val = (
                    item.get("business")
                    or item.get("business_speak")
                    or item.get("output")
                    or item.get("translation")
                    or next((v for k, v in item.items() if k != "casual"), None)
                )
                if not business_val:
                    print(f"  Skipping item with unexpected keys: {list(item.keys())}")
                    continue
                record = {
                    "input": PREFIX + item["casual"],
                    "target": business_val
                }
                f.write(json.dumps(record) + "\n")
                new_pairs.append(record)
                existing_inputs.append(item["casual"])

        generated += len(batch)
        print(f"  Generated {generated}/{n} pairs...")

        # Small delay to stay within 15 RPM free tier limit
        time.sleep(4)

    print(f"\nDone. Added {len(new_pairs)} pairs.")
    print(f"Total pairs in file: {len(existing) + len(new_pairs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-key", required=True, help="Gemini API key from aistudio.google.com/app/apikey")
    parser.add_argument("--n", type=int, default=1820, help="Number of new pairs to generate (default fills to ~2000 total)")
    parser.add_argument("--output", type=str, default="business_speak_train.jsonl")
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()
    expand(args.api_key, args.n, args.output, args.batch_size)
