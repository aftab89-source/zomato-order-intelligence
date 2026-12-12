import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["delivery_delay", "refund", "wrong_item",
          "payment_failure", "food_quality", "account"]

_tokenizer = None
_model = None


def _load_model():
    """Load the model only once, the first time it is needed."""
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        _model.eval()
    return _tokenizer, _model


def load_prompt(path):
    """Read a prompt template file as text."""
    with open(path, encoding="utf-8") as f:
        return f.read()


def classify_ticket(text, prompt):
    """Return (label, raw_reply). label is None if the output is invalid."""
    tokenizer, model = _load_model()

    # replace() instead of format(): the JSON braces in the prompt stay safe
    filled_prompt = prompt.replace("{ticket}", text)
    messages = [{"role": "user", "content": filled_prompt}]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,  # greedy decoding, same answer every time
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Find the JSON object in the reply and check the label
    match = re.search(r"\{.*?\}", reply, re.S)
    if not match:
        return None, reply
    try:
        label = json.loads(match.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None, reply

    if label in LABELS:
        return label, reply
    return None, reply
