# src.infer.run.py

import os
import logging

# Models
from src.infer.share_models import BAM, SAM, LOM
from src.infer.rag_models import RAGRetriever
from src.call_models.qwen import LocalModelInference

# Prompts
from src.prompts.for_infer import (
    initial_sql_prompt,
    ft_sr_to_sql,
    system_prompt,
    rag_example_block
)

VERBOSE = False

LLM_DEVICE = "cuda:1"
SLM_DEVICE = "cuda:1"

logger = logging.getLogger(__name__)

def log(msg: str):
    if VERBOSE:
        print(msg)

CHATBOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
ROOT_DIR = os.path.dirname(os.path.dirname(CHATBOT_DIR))

BAM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/bam")
SAM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/sam")
LOM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/lom")

GEN_MODEL_PATH = os.path.join(ROOT_DIR, "models/Qwen3-32B")

def initialize_system():
    """ Initialize models with GPU separation """
    log("🚀 Initializing system (Multi-GPU mode)...")
    try:
        generator = LocalModelInference(
            GEN_MODEL_PATH,
            device=LLM_DEVICE
        )
        models = {
            "generator": generator,
            "bam": BAM(BAM_MODEL_PATH, device=SLM_DEVICE),
            "sam": SAM(SAM_MODEL_PATH, device=SLM_DEVICE),
            "lom": LOM(LOM_MODEL_PATH, device=SLM_DEVICE),
            "retriever": RAGRetriever()
        }
        log(f"LLM → {LLM_DEVICE}")
        log(f"SLM → {SLM_DEVICE}")
        log("Models loaded")
        return models
    except Exception as e:
        logger.exception("Initialization failed")
        raise RuntimeError(f"Gagal memuat sistem: {e}")

# ============================================================
# CORE PIPELINE
# ============================================================
def process_prompt(question: str, evidence: str, schema: str, models: dict) -> dict:
    try:
        rag_results = models['retriever'].retrieve(question, evidence)

        if rag_results:
            rag_examples = []
            for r in rag_results:
                rag_examples.append(
                    f"-- Question: {r.get('question', '')}\n"
                    f"-- SQL: {r.get('sql', '')}"
                )

            rag_block = "\n\n".join(rag_examples)

            col_desc = "\n".join([
                r.get('evidence', '') for r in rag_results if r.get('evidence')
            ])

        else:
            rag_block = ""
            col_desc = ""

        schema_context = schema if schema else ""

        init_prompt = initial_sql_prompt.format(
            schema=schema_context,
            rag_block=rag_block,
            question=question,
            evidence=evidence
        )
        initial_sql = models['generator'].api_infer(init_prompt, system_prompt=system_prompt)

        sr_initial = models['bam'].sql2traj_single(
            initial_sql, schema_context
        )["response"]
        sr_masked = models['bam'].mask_traj_single(sr_initial)["response"]
        sr_augmented = models['sam'].schema_augment_single(
            full_schema=schema_context,
            highlighted_schema=schema_context,
            question=question,
            evidence=evidence,
            masked_sr=sr_masked
        )["response"]
        final_reasoning = models['lom'].modify_traj_single(
            schema_text=schema_context,
            column_description=col_desc,
            question=question,
            evidence=evidence,
            sr_text=sr_augmented
        )["response"]

        final_prompt = ft_sr_to_sql.format( 
            schema=schema_context,
            fk_dic="{}",
            column_description=col_desc,
            question=question,
            evidence=evidence,
            sr=final_reasoning
        )
        final_sql = models['generator'].api_infer(final_prompt, system_prompt=system_prompt)

        return {"final_sql": final_sql}
    except Exception as e:
        logger.exception("Pipeline error")
        raise RuntimeError(f"Pipeline gagal: {e}")