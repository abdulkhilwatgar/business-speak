# Business Speak API — Claude Code Instructions

## What this repo is
A HuggingFace Gradio Space that loads the fine-tuned `ashkankhilwatgar/business-speak` model and serves it as a chatbot UI. This is the single source of truth — there is no separate frontend Space.

## Space details
- **HF Space:** `ashkankhilwatgar/business-speak-api`
- **SDK:** Gradio
- **Hardware:** CPU Basic (free tier)
- **Visibility:** Public
- **Space URL:** `https://ashkankhilwatgar-business-speak-api.hf.space`

## Model
- **HuggingFace repo:** `ashkankhilwatgar/business-speak`
- **Architecture:** FLAN-T5-small (seq2seq, 80M params)
- **Input format:** `"Translate to business speak: <casual text>"`
- **Output:** Business-speak equivalent
- **Model is public** — no HF token needed to load it

## Task: rewrite app.py as a pure Gradio chatbot

Replace the current `app.py` entirely with the following approach:

### What app.py must do
1. Load the tokenizer and model from `ashkankhilwatgar/business-speak` on startup
2. Define a `predict(message, history)` function that:
   - Prepends `"Translate to business speak: "` to the message
   - Tokenizes the input with `max_length=128`, `truncation=True`
   - Runs `model.generate()` with `max_new_tokens=64`
   - Decodes and returns the output string
3. Wrap it in `gr.ChatInterface` with a clean title and description
4. Call `demo.launch()`

### What app.py must NOT do
- No FastAPI, no uvicorn, no manual API routes — pure Gradio only
- No `HF_TOKEN`, no `Authorization` headers, no hardcoded secrets
- Do NOT mix `gr.mount_gradio_app` with FastAPI — this caused the previous build failure
- Do NOT load the model twice

### requirements.txt
Keep it minimal:
```
transformers
torch
gradio
sentencepiece
```
Remove `fastapi` and `uvicorn` — they are no longer needed.

## Why the previous version broke
- `gr.mount_gradio_app(app, demo, path="/")` mounted Gradio at the root, hijacking the `/predict` FastAPI route and causing 405 errors
- The separate static HTML frontend Space was calling this backend across Spaces, which caused "Your space is waking up" HTML to be returned instead of JSON, crashing the frontend with "Unexpected token Y" errors
- The solution is one consolidated Gradio Space — no cross-Space API calls needed

## Future: Gmail extension
When building the Gmail browser extension, add a FastAPI `/predict` route back alongside the Gradio UI, but mount Gradio at `/gradio` (not `/`) to avoid route conflicts:
```python
app = gr.mount_gradio_app(app, demo, path="/gradio")
```
Do not implement this now — focus only on the pure Gradio chatbot for this task.
