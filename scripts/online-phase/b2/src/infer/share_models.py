import sys
import os
BASE_DIR = os.getcwd()
sys.path.append(BASE_DIR)
import json
import time
from src.prompts.for_infer import sql2sr_user_prompt, mask_schema_user_prompt, fill_in_schema_user_prompt, sr2sr_user_prompt, system_prompt
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from tqdm import tqdm
import jsonlines
import re
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


# ──────────────────────────────────────────────
# Debug Printer
# ──────────────────────────────────────────────

def print_debug_batch(stage_name, data_items, responses, per_sample_times,
                      difficulty_list=None, max_show=5):
    """
    Print debug output per batch untuk inspeksi cepat.

    Args:
        stage_name      : Nama stage (e.g. "BAM", "SAM", "LOM")
        data_items      : List dict dengan field 'idx' dan 'prompt'
        responses       : List dict hasil infer_batch (field 'response')
        per_sample_times: List float waktu inferensi per sample (detik)
        difficulty_list : List difficulty seluruh dataset (indexed by idx), opsional
        max_show        : Maksimum sampel yang ditampilkan
    """
    sep  = "=" * 70
    sep2 = "-" * 70
    print(f"\n{sep}")
    print(f"  DEBUG [{stage_name}] — menampilkan {min(max_show, len(data_items))} sample pertama")
    print(sep)

    for i, (item, resp, t) in enumerate(zip(data_items, responses, per_sample_times)):
        if i >= max_show:
            break
        idx        = item.get('idx', i)
        difficulty = difficulty_list[idx] if difficulty_list and idx < len(difficulty_list) else "unknown"

        print(f"\n[Sample #{idx}] difficulty={difficulty.upper()}  latency={t:.3f}s")
        print(sep2)

        # Prompt — potong agar tidak banjir
        prompt_preview = item.get('prompt', '')
        if len(prompt_preview) > 400:
            prompt_preview = prompt_preview[:400] + "\n... (truncated)"
        print(">> PROMPT:")
        print(prompt_preview)

        print(sep2)

        # Response
        response_text = resp.get('response', '')
        if len(response_text) > 600:
            response_text = response_text[:600] + "\n... (truncated)"
        print(">> RESPONSE:")
        print(response_text)
        print(sep2)

    print(f"\n  [{stage_name}] Total samples di batch ini : {len(data_items)}")
    if per_sample_times:
        print(f"  [{stage_name}] Avg latency               : {sum(per_sample_times)/len(per_sample_times):.3f}s")
        print(f"  [{stage_name}] Min / Max latency          : {min(per_sample_times):.3f}s / {max(per_sample_times):.3f}s")
    print(sep + "\n")


# ──────────────────────────────────────────────
# Base Model
# ──────────────────────────────────────────────

class BaseModel():
    def __init__(self, data_config_path: str, model_path: str, adapter_path: str = None):
        self.model_path = model_path

        self.data_config        = json.load(open(data_config_path, 'r'))
        self.table_json_path    = os.path.join(BASE_DIR, self.data_config['dev_tables'])
        self.data_json_path     = os.path.join(BASE_DIR, self.data_config['dev_data'])
        self.column_meaning_path= os.path.join(BASE_DIR, self.data_config['dev_column_meaning'])
        self.db_dir             = os.path.join(BASE_DIR, self.data_config['dev_db_dir'])
        self.table_json         = json.load(open(self.table_json_path, 'r'))
        self.data_json          = json.load(open(self.data_json_path, 'r'))
        self.column_meaning_json= json.load(open(self.column_meaning_path, 'r'))

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self.model.eval()

    def _process_batch_data(self, data_list, batch_size=1):
        num_batches = len(data_list) // batch_size
        batches = []
        for i in range(num_batches - 1):
            start = i * batch_size
            end   = (i + 1) * batch_size
            batches.append(data_list[start:end])
        last_start = (num_batches - 1) * batch_size
        batches.append(data_list[last_start:sys.maxsize])
        return batches

    def re_keywords(self, input, keyword):
        match = re.search(fr"```{keyword}(.*?)```", input, re.DOTALL)
        tmp = match.group(1).strip() if match else None
        if not tmp:
            tmp = ''
        return tmp

    def _extract_sr(self, text: str) -> str:
        """
        Bersihkan output BAM — adaptasi dari bam_evaluation.py extract_sr.
        Coba dua pola: blok ```SR ... ``` lalu fallback ke blok ``` ... ```.
        Juga buang <think>...</think> sebelum ekstraksi.
        """
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
        patterns = [r'```SR\s*(.*?)(?:```|$)', r'```\s*(.*?)(?:```|$)']
        for p in patterns:
            match = re.search(p, text, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return text.strip()

    def _build_bam_prompt(self, system: str, user: str) -> str:
        """
        Bangun prompt dengan apply_chat_template — adaptasi dari bam_evaluation.py prompt_phi4.
        Jika tokenizer tidak punya chat_template, fallback ke format manual.
        Pastikan user prompt sudah mengandung anchor ```SR jika belum ada.
        """
        if "```SR" not in user:
            user += "\n\nGenerate Reasoning (SR):\n```SR\n"
        msgs = [
            {"role": "system",  "content": system},
            {"role": "user",    "content": user},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        # Fallback manual
        return f"{system}\n{user}"

    def _build_sam_prompt(self, system: str, user: str) -> str:
        """
        Bangun prompt SAM — adaptasi dari sam_evaluation.py prompt_sam.
        Trigger SAM: 'fill in the masked SR', bukan 'Generate Reasoning (SR)'.
        Bersihkan placeholder [Your Answer] jika masih ada di user prompt.
        """
        # Bersihkan placeholder residual dari masking step
        user = re.sub(r'```SR\s*\[Your Answer\]\s*```', '', user).strip()
        if "```SR" not in user:
            user += "\n\nNow, fill in the masked SR and give me the final SR:\n```SR\n"
        elif not user.endswith("```SR\n"):
            user += "\n```SR\n"
        msgs = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        return f"{system}\n{user}"

    def _build_lom_prompt(self, system: str, user: str) -> str:
        """
        Bangun prompt LOM — adaptasi dari lom_evaluation.py build_prompt.
        LOM melakukan SR→SR refinement; anchor sama dengan BAM.
        """
        if "```SR" not in user:
            user += "\n\nGenerate Reasoning (SR):\n```SR\n"
        msgs = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        return f"{system}\n{user}"

    def get_column_table(self, question_info, generated_sql):
        def find_table_for_column(table_column_list, column):
            res = []
            for table_column in table_column_list:
                if table_column[1] == column:
                    res.append(table_column)
            return res

        db_id            = question_info['db_id']
        table_info       = [c for c in self.table_json if c['db_id'] == db_id][0]
        table_names_list = table_info["table_names_original"]
        column_names_list= [[table_names_list[int(c[0])], c[1]]
                             for c in table_info['column_names_original'][1:]]
        pure_column_name_list = [i[1] for i in column_names_list]

        filtered_tables, filtered_columns, final_columns = [], [], []

        for table in table_names_list:
            if table in generated_sql:
                filtered_tables.append(table)
        for column in pure_column_name_list:
            if column in generated_sql:
                filtered_columns.append(column)

        filtered_tables  = list(set(filtered_tables))
        filtered_columns = list(set(filtered_columns))

        for columns in filtered_columns:
            tuples = find_table_for_column(column_names_list, columns)
            for tuple in tuples:
                if tuple[0] in filtered_tables:
                    final_columns.append(tuple)
        return final_columns

    def infer_batch(self, prompts, data_items, system_prompt=None,
                    max_token_length=8192, batch_size=1, limit=None):
        """
        Jalankan inferensi batch dan kembalikan:
        - all_data_with_responses : list dict dengan field 'response'
        - per_sample_times        : list float waktu inferensi per sample (detik)
        """
        if limit:
            prompts    = prompts[:limit]
            data_items = data_items[:limit]

        print("First prompt example:", prompts[0], flush=True)
        print("Number of samples to infer:", len(prompts))

        prompt_batches = self._process_batch_data(prompts,    batch_size=batch_size)
        data_batches   = self._process_batch_data(data_items, batch_size=batch_size)

        all_data_with_responses = []
        per_sample_times        = []  # ← waktu per sample

        for batch_idx, (prompts_in_batch, items_in_batch) in enumerate(
            tqdm(zip(prompt_batches, data_batches))
        ):
            print(f"Inferencing batch {batch_idx}...", flush=True)
            batch_generated_texts = []

            for prompt in prompts_in_batch:
                # Skip konkatenasi manual jika prompt sudah diformat via
                # apply_chat_template (ditandai token <|system|> atau <|im_start|>)
                already_templated = any(
                    marker in prompt for marker in ("<|system|>", "<|im_start|>", "<s>[INST]")
                )
                if system_prompt and not already_templated:
                    prompt = f"{system_prompt}\n{prompt}"

                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt"
                    # Tidak ada max_length, tidak ada truncation
                ).to(self.device)
                
                input_length = inputs["input_ids"].shape[1]
                
                STOP_STRINGS = ["<|end|>", "```\n", "\n```"]

                t_start = time.time()
                with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=256,
                        temperature=0.1,
                        do_sample=True,
                        use_cache=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        stop_strings=STOP_STRINGS,
                        tokenizer=self.tokenizer,
                    )
                t_end = time.time()
                per_sample_times.append(t_end - t_start)
                
                generated_text = self.tokenizer.decode(
                    outputs[0][input_length:], skip_special_tokens=True
                )
                # Buang thinking tags saja; ekstraksi SR dilakukan oleh caller
                generated_text = re.sub(
                    r'<think>.*?</think>', '', generated_text, flags=re.DOTALL
                ).strip()
                batch_generated_texts.append(generated_text)

            for item, gen_text in zip(items_in_batch, batch_generated_texts):
                item["response"] = gen_text
                all_data_with_responses.append(item)

        print("All batch inference completed.")
        return all_data_with_responses, per_sample_times  # ← return tuple

    def load_jsonl(self, file_path):
        data = []
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                data.append(json.loads(line))
        return data

    def load_json(self, file_path):
        return json.load(open(file_path, 'r'))

    def save_jsonl(self, data, file_path):
        with open(file_path, "w", encoding="utf-8") as file:
            for entry in data:
                file.write(json.dumps(entry) + "\n")


# ──────────────────────────────────────────────
# BAM
# ──────────────────────────────────────────────

class BAM(BaseModel):
    def __init__(self, data_config_path, model_path, input_sql_path):
        super().__init__(data_config_path, model_path)
        self.input_sql_path  = input_sql_path
        self.generated_sqls  = json.load(open(self.input_sql_path, 'r'))

    def sql2traj(self, save_path=None, difficulty_list=None, debug=False):
        """
        Returns:
            traj_response    : list dict dengan field 'response'
            per_sample_times : list float waktu per sample (detik)
        """
        infer_data, prompts = [], []
        for idx, info in enumerate(self.data_json):
            sql        = self.generated_sqls[str(idx)].split('\t')[0].replace('\n', ' ')
            schema     = self.get_column_table(info, sql)
            schema     = [f"{t}.{c}" for t, c in schema]
            user_prompt= sql2sr_user_prompt.format(schema=schema, sql=sql)
            # Gunakan _build_bam_prompt: apply_chat_template + anchor ```SR
            full_prompt = self._build_bam_prompt(system_prompt, user_prompt)
            infer_data.append({'idx': idx, 'prompt': user_prompt})
            prompts.append(full_prompt)

        traj_response, per_sample_times = self.infer_batch(
            prompts, infer_data
        )

        if debug:
            print_debug_batch("BAM — sql2traj", infer_data, traj_response,
                              per_sample_times, difficulty_list=difficulty_list)

        if save_path:
            self.save_jsonl(traj_response, save_path)
        return traj_response, per_sample_times

    def mask_traj(self, traj_list, save_path=None, difficulty_list=None, debug=False):
        """
        Returns:
            masked_traj_response : list dict dengan field 'response'
            per_sample_times     : list float waktu per sample (detik)
        """
        infer_data, prompts = [], []
        for idx, info in enumerate(traj_list):
            sr         = self.re_keywords(info['response'], 'SR')
            user_prompt= mask_schema_user_prompt.format(sr=sr)
            # Gunakan _build_bam_prompt: apply_chat_template + anchor SR
            full_prompt = self._build_bam_prompt(system_prompt, user_prompt)
            infer_data.append({'idx': idx, 'prompt': user_prompt})
            prompts.append(full_prompt)

        masked_traj_response, per_sample_times = self.infer_batch(
            prompts, infer_data
        )

        if debug:
            print_debug_batch("BAM — mask_traj", infer_data, masked_traj_response,
                              per_sample_times, difficulty_list=difficulty_list)

        if save_path:
            self.save_jsonl(masked_traj_response, save_path)
        return masked_traj_response, per_sample_times


# ──────────────────────────────────────────────
# SAM
# ──────────────────────────────────────────────

class SAM(BaseModel):
    def __init__(self, data_config_path, model_path, input_sql_path):
        super().__init__(data_config_path, model_path)
        self.input_sql_path = input_sql_path
        self.generated_sqls = json.load(open(self.input_sql_path, 'r'))

    def _generate_schema_for_db(self, db_info):
        otn_list    = db_info['table_names_original']
        otn_idx_list= list(range(len(otn_list)))
        otn_idx_dic = dict(zip(otn_idx_list, otn_list))
        otn_ocn_dic = dict(zip(otn_idx_list, [[] for _ in otn_list]))

        for t_idx, ocn in db_info['column_names_original'][1:]:
            otn = otn_idx_dic[t_idx]
            otn = f"`{otn}`" if ' ' in otn else otn
            ocn = f"`{ocn}`" if ' ' in ocn else ocn
            otn_ocn_dic[t_idx].append(f"{otn}.{ocn}")

        schema_str = []
        for t_idx, schema in otn_ocn_dic.items():
            otn = otn_idx_dic[t_idx]
            schema_str.append(f"### Table: {otn}\n{schema}")
        return '\n\n'.join(schema_str)

    def _generate_schema(self, table_json):
        return {db_info['db_id']: self._generate_schema_for_db(db_info)
                for db_info in table_json}

    def _compare_schema(self, question_info, generated_sql):
        sql            = question_info['SQL']
        gold_schema    = self.get_column_table(question_info, sql)
        gold_schema    = [f"{t}.{c}" for t, c in gold_schema]
        gen_schema     = self.get_column_table(question_info, generated_sql)
        gen_schema     = [f"{t}.{c}" for t, c in gen_schema]
        return gold_schema, gen_schema

    def get_all_schema(self, input_sqls):
        gold_list, gen_list = [], []
        for idx, info in enumerate(self.data_json):
            try:
                generated_sql = input_sqls[str(idx)]
            except Exception:
                generated_sql = input_sqls[idx]['response']
            gold, gen = self._compare_schema(info, generated_sql)
            gold_list.append(gold)
            gen_list.append(gen)
        return gold_list, gen_list

    def _compute_ex(self, ground_truth, sl_res):
        correct_num = sum(
            1 for idx, tc in enumerate(ground_truth)
            if all(otn_ocn in sl_res[idx] for otn_ocn in tc)
        )
        return correct_num / len(ground_truth)

    def _compute_recall(self, ground_truth, sl_res):
        recall_list = []
        for idx, tc in enumerate(ground_truth):
            correct = sum(1 for ct in tc if ct in sl_res[idx])
            recall_list.append(correct / len(tc) if tc else 0)
        return sum(recall_list) / len(recall_list)

    def _compute_precision(self, ground_truth, sl_res):
        precision_list = []
        for idx, sl_value in enumerate(sl_res):
            count = sum(1 for ct in sl_value if ct in ground_truth[idx])
            precision_list.append(count / len(sl_value) if sl_value else 1)
        return sum(precision_list) / len(precision_list)

    def compute_metrics(self, ground_truth, sl_res):
        ex        = self._compute_ex(ground_truth, sl_res)
        recall    = self._compute_recall(ground_truth, sl_res)
        precision = self._compute_precision(ground_truth, sl_res)
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        print(f"ex: {ex:.4f}, recall: {recall:.4f}, precision: {precision:.4f}, f1: {f1:.4f}")

    def schema_augment(self, mask_traj_list, save_path=None,
                       difficulty_list=None, debug=False):
        """
        Returns:
            augmented_schema_response : list dict dengan field 'response'
            per_sample_times          : list float waktu per sample (detik)
        """
        schema_dic  = self._generate_schema(self.table_json)
        infer_data, prompts = [], []

        for idx, info in enumerate(self.data_json):
            db_id             = info['db_id']
            question          = info['question']
            evidence          = info['evidence']
            schema            = schema_dic[db_id]
            generated_sql     = self.generated_sqls[str(idx)]
            highlighted_schema= self.get_column_table(info, generated_sql)
            masked_sr         = self.re_keywords(mask_traj_list[idx]['response'], 'SR')
            user_prompt       = fill_in_schema_user_prompt.format(
                schema=schema, highlighted_schema=highlighted_schema,
                question=question, evidence=evidence, masked_sr=masked_sr
            )
            # Gunakan _build_sam_prompt: trigger SAM + apply_chat_template
            full_prompt = self._build_sam_prompt(system_prompt, user_prompt)
            infer_data.append({'idx': idx, 'prompt': user_prompt})
            prompts.append(full_prompt)

        augmented_schema_response, per_sample_times = self.infer_batch(
            prompts, infer_data
        )

        if debug:
            print_debug_batch("SAM — schema_augment", infer_data,
                              augmented_schema_response, per_sample_times,
                              difficulty_list=difficulty_list)

        if save_path:
            self.save_jsonl(augmented_schema_response, save_path)
        return augmented_schema_response, per_sample_times

    def merge_schema_lists(self, ori_schema_list, augmented_schema_list):
        final_list = []
        for idx in range(len(ori_schema_list)):
            merged = list(set(ori_schema_list[idx] + augmented_schema_list[idx]))
            final_list.append(merged)
        return final_list

    def get_augmented_schema(self, masked_traj_list,
                             augmentation_response_path=None,
                             final_schema_path=None,
                             difficulty_list=None, debug=False):
        """
        Returns:
            schema_dic       : dict {str(idx): [schema list]}
            augmented_list   : list dict response
            per_sample_times : list float waktu per sample (detik)
        """
        augmented_schema_list, per_sample_times = self.schema_augment(
            masked_traj_list,
            save_path=augmentation_response_path,
            difficulty_list=difficulty_list,
            debug=debug
        )
        gold_list, before_list = self.get_all_schema(self.generated_sqls)
        _, after_list          = self.get_all_schema(augmented_schema_list)
        final_schema_list      = self.merge_schema_lists(before_list, after_list)

        print("\n[SAM Metrics] Before augmentation:")
        self.compute_metrics(gold_list, before_list)
        print("[SAM Metrics] After augmentation:")
        self.compute_metrics(gold_list, final_schema_list)

        schema_dic = {str(idx): schema for idx, schema in enumerate(final_schema_list)}
        if final_schema_path:
            json.dump(schema_dic, open(final_schema_path, 'w'), indent=4)

        return schema_dic, augmented_schema_list, per_sample_times


# ──────────────────────────────────────────────
# LOM
# ──────────────────────────────────────────────

class LOM(BaseModel):
    def __init__(self, data_config_path, model_path, input_sql_path):
        super().__init__(data_config_path, model_path)
        self.input_sql_path = input_sql_path
        self.generated_sqls = json.load(open(self.input_sql_path, 'r'))

    def _get_column_meanings(self, question_info, schema):
        desc_prompt = ""
        db_id       = question_info['db_id']
        for table, column in schema:
            try:
                meaning = self.column_meaning_json[f"{db_id}|{table}|{column}"]
                meaning = meaning[1:] if meaning[0] == '#' else meaning
                t = f"`{table}`"  if ' ' in table  else table
                c = f"`{column}`" if ' ' in column else column
                desc_prompt += f"# {t}.{c}: {meaning}\n"
            except Exception:
                continue
        return desc_prompt

    def _schema_s2t(self, schema_list):
        final_schema = []
        for schema in schema_list:
            table, column = schema.split('.')
            table  = table.replace('`', '')
            column = column.replace('`', '')
            final_schema.append([table, column])
        return final_schema

    def modify_traj(self, augmented_schema, traj_list, save_path=None,
                    difficulty_list=None, debug=False):
        """
        Returns:
            traj_response    : list dict dengan field 'response'
            per_sample_times : list float waktu per sample (detik)
        """
        infer_data, prompts = [], []
        for idx, info in enumerate(self.data_json):
            question          = info['question']
            evidence          = info['evidence']
            aug_schema        = augmented_schema[str(idx)]
            processed_schema  = self._schema_s2t(aug_schema)
            schema            = [f"{t}.{c}" for t, c in processed_schema]
            gen_sr            = self.re_keywords(traj_list[idx]['response'], 'SR')
            column_description= self._get_column_meanings(info, processed_schema)
            user_prompt       = sr2sr_user_prompt.format(
                schema=schema, column_description=column_description,
                question=question, evidence=evidence, sr=gen_sr
            )
            # Gunakan _build_lom_prompt: apply_chat_template + anchor SR
            full_prompt = self._build_lom_prompt(system_prompt, user_prompt)
            infer_data.append({'idx': idx, 'prompt': user_prompt})
            prompts.append(full_prompt)

        traj_response, per_sample_times = self.infer_batch(
            prompts, infer_data
        )

        if debug:
            print_debug_batch("LOM — modify_traj", infer_data, traj_response,
                              per_sample_times, difficulty_list=difficulty_list)

        if save_path:
            self.save_jsonl(traj_response, save_path)
        return traj_response, per_sample_times