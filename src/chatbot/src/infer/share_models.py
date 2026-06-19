# src.infer.share_models.py

import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.prompts.for_infer import (
    share_system_prompt,
    sql2sr_user_prompt,
    mask_schema_user_prompt,
    fill_in_schema_user_prompt,
    sr2sr_user_prompt,
)

VERBOSE = False

def log(msg: str):
    if VERBOSE:
        print(msg)

class BaseModel:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model_path = model_path
        self.device = torch.device(device)

        log(f"🔧 Loading model: {model_path} on {device}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16,
            device_map=None
        ).to(self.device)

        self.model.eval()

        log("✅ Model loaded\n")

    def re_keywords(self, input_text: str, keyword: str) -> str:
        cleaned_text = re.sub(r'<think>.*?</think>', '', input_text, flags=re.DOTALL)

        patterns = [
            rf"```{keyword}\s*(.*?)```",
            rf"```{keyword}\s*(.*?)$",
            r"```\s*(.*?)```",
            r"```\s*(.*?)$",
        ]

        for pattern in patterns:
            match = re.search(pattern, cleaned_text, re.DOTALL)
            if match:
                extracted = match.group(1).strip()
                extracted = re.sub(
                    rf"^{keyword}\s*", "", extracted, flags=re.IGNORECASE
                ).strip()
                return extracted

        return cleaned_text.strip()

    def infer_single(
        self,
        prompt: str,
        system_prompt_text: str = None,
        max_new_tokens: int = 800
    ) -> str:
        full_prompt = (
            f"{system_prompt_text}\n\n{prompt}"
            if system_prompt_text
            else prompt
        )

        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt"
        ).to(self.model.device)

        input_length = inputs.input_ids.shape[1]

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                top_p=0.9,
                do_sample=True,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][input_length:]
        response = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

        response = re.sub(
            r'<think>.*?</think>',
            '',
            response,
            flags=re.DOTALL
        ).strip()

        return response

def schema_to_list(schema_text: str) -> str:
    columns = []
    for line in schema_text.split('\n'):
        if '.' in line:
            match = re.search(r'(\w+)\.(\w+)', line)
            if match:
                columns.append(f"'{match.group(1)}.{match.group(2)}'")

    return '[' + ', '.join(columns) + ']'

class BAM(BaseModel):
    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__(model_path, device)

    def sql2traj_single(self, sql: str, schema_info: str) -> dict:
        schema_list = schema_to_list(schema_info)

        prompt = sql2sr_user_prompt.format(
            schema_list=schema_list,
            sql=sql
        )

        response = self.infer_single(
            prompt,
            system_prompt_text=share_system_prompt
        )

        sr_content = self.re_keywords(response, "SR")

        return {
            "response": sr_content or response,
            "raw_response": response
        }

    def mask_traj_single(self, sr_text: str) -> dict:
        sr_content = (
            self.re_keywords(sr_text, "SR")
            if "```SR" in sr_text
            else sr_text
        )

        prompt = mask_schema_user_prompt.format(sr=sr_content)

        response = self.infer_single(
            prompt,
            system_prompt_text=share_system_prompt
        )

        masked_sr = self.re_keywords(response, "SR")

        return {
            "response": masked_sr or response,
        }

class SAM(BaseModel):
    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__(model_path, device)

    def schema_augment_single(
        self,
        full_schema: str,
        highlighted_schema: str,
        question: str,
        evidence: str,
        masked_sr: str
    ) -> dict:

        masked_content = (
            self.re_keywords(masked_sr, "SR")
            if "```SR" in masked_sr
            else masked_sr
        )

        prompt = fill_in_schema_user_prompt.format(
            schema=full_schema,
            highlighted_schema=highlighted_schema,
            question=question,
            evidence=evidence,
            masked_sr=masked_content
        )

        response = self.infer_single(
            prompt,
            system_prompt_text=share_system_prompt
        )

        augmented_sr = self.re_keywords(response, "SR")

        return {
            "response": augmented_sr or response,
        }

class LOM(BaseModel):
    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__(model_path, device)

    def modify_traj_single(
        self,
        schema_text: str,
        column_description: str,
        question: str,
        evidence: str,
        sr_text: str
    ) -> dict:

        sr_content = (
            self.re_keywords(sr_text, "SR")
            if "```SR" in sr_text
            else sr_text
        )

        schema_list = schema_to_list(schema_text)

        prompt = sr2sr_user_prompt.format(
            schema_list=schema_list,
            column_description=column_description,
            question=question,
            evidence=evidence,
            sr=sr_content
        )

        response = self.infer_single(
            prompt,
            system_prompt_text=share_system_prompt,
            max_new_tokens=800
        )

        refined_sr = self.re_keywords(response, "SR")

        if not refined_sr or len(refined_sr) < 20:
            refined_sr = sr_content  # fallback

        return {
            "response": refined_sr or response,
        }