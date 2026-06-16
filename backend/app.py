from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import gradio as gr
import torch

MODEL_ID = "ashkankhilwatgar/business-speak"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
model.eval()


def predict(message, history):
    prompt = f"Translate to business speak: {message}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=64)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


demo = gr.ChatInterface(
    fn=predict,
    title="Business Speak",
    description="Convert casual English into corporate business jargon.",
)

demo.launch()
