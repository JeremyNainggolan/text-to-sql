import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from rich.console import Console
from rich.panel import Panel

from src.prompts.for_infer import (
    share_system_prompt,
    sql2sr_user_prompt,
    mask_schema_user_prompt,
    fill_in_schema_user_prompt,
    sr2sr_user_prompt,
)

# DEBUG TOGGLE
VERBOSE = False

STOP_STRINGS = [
    "<|tool_call|>",
    "```<|tool_call|>",
    "<|end|>",
    "<|user|>",
    "<|system|>",
    "<|endoftext|>",
]


def log(msg: str):
    if VERBOSE:
        print(msg)


_console = Console()


class BaseModel:
    def __init__(self, model_path: str, base_model_path: str = None, device: str = "cuda"):
        self.model_path = model_path
        self.device = torch.device(device)

        tokenizer_path = base_model_path if base_model_path else model_path
        log(f"🔧 Loading tokenizer from: {tokenizer_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True
        )

        log(f"🔧 Loading model: {model_path} on {device}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map=None,
            trust_remote_code=True
        ).to(self.device)
        self.model.eval()

        self.stop_token_ids = self._build_stop_token_ids()

        log("✅ Model loaded\n")

    def _build_stop_token_ids(self) -> list[int]:
        """Kumpulkan semua token ID yang harus menghentikan generasi."""
        stop_ids = []
        for tok in ["<|end|>", "<|endoftext|>"]:
            ids = self.tokenizer.encode(tok, add_special_tokens=False)
            stop_ids.extend(ids)
        if self.tokenizer.eos_token_id is not None:
            stop_ids.append(self.tokenizer.eos_token_id)
        return list(set(stop_ids))

    def re_keywords(self, input_text: str, keyword: str) -> str:
        """Ekstrak konten dari blok kode bertanda keyword."""
        patterns = [
            rf"```{keyword}\s*(.*?)```",
            rf"```{keyword}\s*(.*?)$",
            r"```\s*(.*?)```",
            r"```\s*(.*?)$",
        ]

        for pattern in patterns:
            match = re.search(pattern, input_text, re.DOTALL)
            if match:
                extracted = match.group(1).strip()
                extracted = re.sub(
                    rf"^{keyword}\s*", "", extracted, flags=re.IGNORECASE
                ).strip()
                return extracted

        return input_text.strip()

    def infer_single(
        self,
        prompt: str,
        system_prompt_text: str = None,
        max_new_tokens: int = 800,
        keyword: str = "SR",
        debug: bool = False,
        debug_title: str = "SLM Prompt",
    ) -> dict:
        messages = []
        if system_prompt_text:
            messages.append({"role": "system", "content": system_prompt_text})
        messages.append({"role": "user", "content": prompt})

        if debug:
            _console.print(Panel(
                prompt,
                title=f"[bold white on dark_blue] PROMPT → {debug_title} [/bold white on dark_blue]",
                border_style="bright_black",
            ))

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                repetition_penalty=1.05,
                eos_token_id=self.stop_token_ids,
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_output = self.tokenizer.decode(
            generated_ids, skip_special_tokens=True)

        for stop in STOP_STRINGS:
            if stop in raw_output:
                raw_output = raw_output.split(stop)[0]
        raw_output = raw_output.strip()

        block_match = re.search(
            rf"(```{keyword}.*?```)", raw_output, re.DOTALL)
        sr_block = block_match.group(1).strip() if block_match else raw_output

        return {"response": sr_block}


def schema_to_list(schema_text: str) -> str:
    columns = []
    for line in schema_text.split('\n'):
        if '.' in line:
            match = re.search(r'(\w+)\.(\w+)', line)
            if match:
                columns.append(f"'{match.group(1)}.{match.group(2)}'")
    return '[' + ', '.join(columns) + ']'


class BAM(BaseModel):
    def __init__(self, model_path: str, base_model_path: str = None, device: str = "cuda"):
        super().__init__(model_path, base_model_path, device)

    def sql2traj_single(self, sql: str, schema_info: str, debug: bool = False) -> dict:
        schema_list = schema_to_list(schema_info)

        prompt = sql2sr_user_prompt.format(
            schema_list=schema_list,
            sql=sql
        )

        return self.infer_single(
            prompt,
            system_prompt_text=share_system_prompt,
            keyword="SR",
            debug=debug,
            debug_title="BAM: sql2traj",
        )

    def mask_traj_single(self, sr_text: str, debug: bool = False) -> dict:
        sr_content = (
            self.re_keywords(sr_text, "SR")
            if "```SR" in sr_text
            else sr_text
        )

        prompt = mask_schema_user_prompt.format(sr=sr_content)

        return self.infer_single(
            prompt,
            system_prompt_text=share_system_prompt,
            keyword="SR",
            debug=debug,
            debug_title="BAM: mask_traj",
        )


class SAM(BaseModel):
    def __init__(self, model_path: str, base_model_path: str = None, device: str = "cuda"):
        super().__init__(model_path, base_model_path, device)

    def schema_augment_single(
        self,
        full_schema: str,
        highlighted_schema: str,
        question: str,
        evidence: str,
        masked_sr: str,
        debug: bool = False,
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

        return self.infer_single(
            prompt,
            system_prompt_text=share_system_prompt,
            keyword="SR",
            debug=debug,
            debug_title="SAM: schema_augment",
        )


class LOM(BaseModel):
    def __init__(self, model_path: str, base_model_path: str = None, device: str = "cuda"):
        super().__init__(model_path, base_model_path, device)

    def modify_traj_single(
        self,
        schema_text: str,
        column_description: str,
        question: str,
        evidence: str,
        sr_text: str,
        debug: bool = False,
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

        return self.infer_single(
            prompt,
            system_prompt_text=share_system_prompt,
            max_new_tokens=800,
            keyword="SR",
            debug=debug,
            debug_title="LOM: modify_traj",
        )
