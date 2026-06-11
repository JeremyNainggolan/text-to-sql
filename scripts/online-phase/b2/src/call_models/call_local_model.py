"""
LOCAL MODEL INFERENCE WITH OPTIONAL THINKING MODE
- Thinking mode mengikuti best practice Qwen (sampling)
- Non-thinking mode untuk fast deterministic output
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import time
import torch
import re
import tqdm
from typing import Dict, List, Tuple, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
# ==========================================
# CONFIGURATION
# ==========================================
class ThinkingModeConfig:
    THINKING = {
        "enable_thinking": True,
        "max_new_tokens": 8192,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.05,
        "do_sample": True,
    }
    NON_THINKING = {
        "enable_thinking": False,
        "max_new_tokens": 1024,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "do_sample": False,
    }
    @classmethod
    def get_config(cls, enable_thinking: bool):
        return (cls.THINKING if enable_thinking else cls.NON_THINKING).copy()
# ==========================================
# MODEL CLASS
# ==========================================
class LocalModelInference:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        enable_thinking: bool = True,
        verbose: bool = True
    ):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.enable_thinking = enable_thinking
        self.config = ThinkingModeConfig.get_config(enable_thinking)
        self.verbose = verbose
        if verbose:
            print(f"[*] Loading local model: {model_path}")
            print(f"[*] Thinking Mode: {'ENABLED' if enable_thinking else 'DISABLED'}")
            print(f"[*] Device: {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        self.model.eval()
        if verbose:
            print("[✓] Model loaded successfully.\n")

    def _extract_reasoning_and_content(self, raw_output: str) -> Tuple[str, str]:
        think_match = re.search(r'<think>(.*?)</think>', raw_output, re.DOTALL)
        reasoning = think_match.group(1).strip() if think_match else ""
        if '</think>' in raw_output:
            content = raw_output.split('</think>')[-1].strip()
        else:
            content = raw_output
        content = content.replace('<|im_end|>', '').strip()
        return reasoning, content

    def infer_single(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
    ) -> Tuple[str, str, Dict]:
        max_new_tokens = max_new_tokens or self.config["max_new_tokens"]
        temperature    = temperature if temperature is not None else self.config["temperature"]
        top_p          = top_p       if top_p       is not None else self.config["top_p"]
        top_k          = top_k       if top_k       is not None else self.config["top_k"]
        min_p          = min_p       if min_p       is not None else self.config["min_p"]

        messages = [
            {
                "role": "system",
                "content": "You are an expert SQLite developer. Think step by step and produce the correct SQL query. Only output the final SQL inside a code block."
            },
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking
        )
        inputs       = self.tokenizer(text, return_tensors="pt")
        inputs       = {k: v.to(self.device) for k, v in inputs.items()}
        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=self.config["do_sample"],
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=self.config["repetition_penalty"],
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(
            outputs[0][input_length:], skip_special_tokens=False
        ).strip()

        if self.enable_thinking:
            reasoning, content = self._extract_reasoning_and_content(raw)
        else:
            reasoning = ""
            content   = raw.replace('<|im_end|>', '').strip()

        token_usage = {
            "prompt_tokens":      input_length,
            "completion_tokens":  outputs[0].shape[0] - input_length,
            "total_tokens":       outputs[0].shape[0],
        }
        return reasoning, content, token_usage

    def get_config_info(self) -> Dict:
        return {
            "thinking_mode": "ENABLED" if self.enable_thinking else "DISABLED",
            "config": self.config,
            "device": str(self.device),
        }
# ==========================================
# GLOBAL MODEL INSTANCE
# ==========================================
_model_instances = {}

def get_model(
    model_path: str = "../../../models/Qwen3-32B",
    device: str = "cuda",
    enable_thinking: bool = True
) -> LocalModelInference:
    key = f"{model_path}_{enable_thinking}"
    if key not in _model_instances:
        _model_instances[key] = LocalModelInference(
            model_path=model_path,
            device=device,
            enable_thinking=enable_thinking,
            verbose=True
        )
    return _model_instances[key]
# ==========================================
# BATCH INFERENCE
# ==========================================
def api_infer(
    prompt_jsonl: List[Dict],
    model_path: str = "../../../models/Qwen3-32B",
    max_token_length: int = 8192,
    temperature: float = None,
    top_p: float = None,
    top_k: int = None,
    min_p: float = None,
    enable_thinking: bool = True,
) -> Tuple[List[Dict], List[float]]:
    model = get_model(
        model_path=model_path,
        enable_thinking=enable_thinking
    )
    prompts = [content['prompt'] for content in prompt_jsonl]
    print(f"\n[*] Running batch inference")
    print(f"[*] Thinking Mode: {'ENABLED' if enable_thinking else 'DISABLED'}")
    print(f"[*] Total prompts: {len(prompts)}")
    print(f"[*] First prompt preview: {prompts[0][:200]}\n")

    data_list        = []
    per_sample_times = []

    for idx in tqdm.tqdm(range(len(prompts)), desc="Inference Progress"):
        t0 = time.perf_counter()
        reasoning, content, token_usage = model.infer_single(
            prompt=prompts[idx],
            max_new_tokens=max_token_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        )
        per_sample_times.append(time.perf_counter() - t0)

        data_list.append({
            'idx':              idx,
            'prompt':           prompts[idx],
            'response':         content,
            'reasoning_content': reasoning,
            'token_usage':      token_usage,
            'thinking_mode':    'ENABLED' if enable_thinking else 'DISABLED',
        })

    print(f"\n[✓] Batch inference completed.\n")
    return data_list, per_sample_times