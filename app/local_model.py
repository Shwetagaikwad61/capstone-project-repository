import sys
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # Keep the checkpoint's native precision on Windows to avoid expanding
    # 16-bit weights into a second, full-size float32 allocation.
    dtype = "auto" if sys.platform == "win32" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.eval()
    return tokenizer, model


def generate_text(prompt, *, max_new_tokens=40):
    tokenizer, model = load_model()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    settings = GenerationConfig(
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=settings)

    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
