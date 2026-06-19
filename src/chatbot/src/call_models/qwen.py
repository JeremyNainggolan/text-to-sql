# src.call_models.qwen.py

import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# =========================================================
# CONFIG
# =========================================================
VERBOSE = False


def log(msg: str):
    if VERBOSE:
        print(msg)

class LocalModelInference:
    def __init__(self, model_path: str, device: str = "cuda:0"):
        self.device = torch.device(device)

        log("Loading Qwen Generator Model...")
        log(f"Path: {model_path}")
        log(f"Device: {device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        ).to(self.device)

        self.model.eval()

        log("Qwen model loaded\n")

    def _clean_response(self, text: str) -> str:
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        return text.strip()

    def api_infer(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful assistant. Return only the final answer.",
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
    ) -> str:

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        model_inputs = self.tokenizer(
            [text],
            return_tensors="pt"
        ).to(self.device)

        input_length = model_inputs.input_ids.shape[1]

        with torch.inference_mode():
            outputs = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True if temperature > 0 else False,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][input_length:]

        response = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

        response = self._clean_response(response)

        return response