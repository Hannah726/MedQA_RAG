"""Evaluate baseline, SFT, and SFT+RAG on validation data."""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List

import jieba
import numpy as np
import torch
from bert_score import score as bert_score
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from peft import PeftModel
from rouge_chinese import Rouge
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import SYSTEM_PROMPT, config
from scripts.data_utils import load_raw_split
from scripts.retriever import HybridRetriever


class MedicalEntityExtractor:
    def __init__(self):
        self.disease_pattern = re.compile(r"([\u4e00-\u9fff]{2,}病|[\u4e00-\u9fff]{2,}炎|[\u4e00-\u9fff]{2,}症)")
        self.drug_pattern = re.compile(r"([\u4e00-\u9fff]{2,}素|[\u4e00-\u9fff]{2,}霉素|[\u4e00-\u9fff]{2,}片|[\u4e00-\u9fff]{2,}胶囊)")
        self.symptom_pattern = re.compile(r"(发热|咳嗽|疼痛|头痛|恶心|呕吐|腹泻|失眠|乏力|头晕)")

    def extract(self, text: str) -> List[str]:
        ents = []
        ents.extend(self.disease_pattern.findall(text))
        ents.extend(self.drug_pattern.findall(text))
        ents.extend(self.symptom_pattern.findall(text))
        return list(set(ents))


class Evaluator:
    def __init__(self):
        self.rouge = Rouge()
        self.entity_extractor = MedicalEntityExtractor()
        self.retriever = None
        self.sft_model = None

        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True, cache_dir=config.cache_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.base_model = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
            cache_dir=config.cache_dir,
        )
        self.base_model.eval()

    def _get_model(self, name: str):
        if name == "baseline":
            return self.base_model
        if self.sft_model is None:
            clean_base = AutoModelForCausalLM.from_pretrained(
                config.base_model,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
                trust_remote_code=True,
                cache_dir=config.cache_dir,
            )
            lora = PeftModel.from_pretrained(clean_base, config.lora_output_dir)
            self.sft_model = lora.merge_and_unload()
            self.sft_model.eval()
        return self.sft_model

    def _build_prompt(self, question: str, mode: str) -> str:
        if mode == "sft+rag":
            if self.retriever is None:
                self.retriever = HybridRetriever()
                self.retriever.load()
            return self.retriever.build_prompt(question)

        messages = [{"role": "user", "content": question}] if mode == "baseline" else [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"问题：{question}\n回答："

    def _generate(self, model, questions: List[str], mode: str, batch_size: int = 4) -> List[str]:
        preds = []
        for i in tqdm(range(0, len(questions), batch_size), desc=f"generate-{mode}"):
            q_batch = questions[i : i + batch_size]
            prompts = [self._build_prompt(q, mode) for q in q_batch]
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=config.generation_max_new_tokens,
                    temperature=config.generation_temperature,
                    top_p=config.generation_top_p,
                    repetition_penalty=config.generation_repetition_penalty,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            for out, prompt in zip(outputs, prompts):
                text = self.tokenizer.decode(out, skip_special_tokens=True)
                ans = text[len(prompt):].strip() if text.startswith(prompt) else text.strip()
                preds.append(ans if ans else "[模型未生成有效回答]")
        return preds

    def _compute_metrics(self, predictions: List[str], references: List[str]) -> Dict:
        rouge_scores = {"rouge-1": [], "rouge-2": [], "rouge-l": []}
        bleu_scores, entity_scores = [], []
        smooth = SmoothingFunction().method1

        for pred, ref in zip(predictions, references):
            pred, ref = pred.strip(), ref.strip()
            if len(pred) < 2:
                rouge_scores["rouge-1"].append(0)
                rouge_scores["rouge-2"].append(0)
                rouge_scores["rouge-l"].append(0)
                bleu_scores.append(0)
                entity_scores.append(0)
                continue

            p_seg, r_seg = " ".join(jieba.cut(pred)), " ".join(jieba.cut(ref))
            try:
                r = self.rouge.get_scores(p_seg, r_seg)[0]
                rouge_scores["rouge-1"].append(r["rouge-1"]["f"])
                rouge_scores["rouge-2"].append(r["rouge-2"]["f"])
                rouge_scores["rouge-l"].append(r["rouge-l"]["f"])
            except Exception:
                rouge_scores["rouge-1"].append(0)
                rouge_scores["rouge-2"].append(0)
                rouge_scores["rouge-l"].append(0)

            bleu_scores.append(sentence_bleu([list(jieba.cut(ref))], list(jieba.cut(pred)), smoothing_function=smooth))

            p_ents, r_ents = set(self.entity_extractor.extract(pred)), set(self.entity_extractor.extract(ref))
            if len(p_ents) == 0 and len(r_ents) == 0:
                entity_scores.append(1.0)
            elif len(p_ents) == 0 or len(r_ents) == 0:
                entity_scores.append(0.0)
            else:
                overlap = len(p_ents & r_ents)
                prec = overlap / len(p_ents)
                rec = overlap / len(r_ents)
                entity_scores.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0)

        valid = [(p, r) for p, r in zip(predictions, references) if len(p.strip()) >= 2]
        if valid:
            vp, vr = zip(*valid)
            _, _, f1 = bert_score(vp, vr, lang="zh", model_type="bert-base-chinese", device="cuda" if torch.cuda.is_available() else "cpu", verbose=False)
            bert_f1 = float(f1.mean().item()) * (len(valid) / len(predictions))
        else:
            bert_f1 = 0.0

        return {
            "rouge-1": float(np.mean(rouge_scores["rouge-1"])),
            "rouge-2": float(np.mean(rouge_scores["rouge-2"])),
            "rouge-l": float(np.mean(rouge_scores["rouge-l"])),
            "bleu": float(np.mean(bleu_scores)),
            "entity-f1": float(np.mean(entity_scores)),
            "bertscore-f1": bert_f1,
        }

    def evaluate_mode(self, mode: str, samples: List[Dict]) -> Dict:
        model = self._get_model("baseline" if mode == "baseline" else "sft")
        questions = [s.get("question", s.get("instruction", "")) for s in samples]
        refs = [s.get("answer", s.get("output", "")) for s in samples]
        preds = self._generate(model, questions, mode)
        result = self._compute_metrics(preds, refs)
        result.update({"num_samples": len(samples), "mode": mode})
        return {"metrics": result, "predictions": preds}


def main(num_samples: int | None = None):
    evaluator = Evaluator()
    ds = load_raw_split("val")

    n = min(num_samples or config.num_eval_samples, len(ds))
    idx = np.random.choice(len(ds), n, replace=False)
    samples = [ds[int(i)] for i in idx]

    baseline = evaluator.evaluate_mode("baseline", samples)
    sft = evaluator.evaluate_mode("sft", samples)
    sft_rag = evaluator.evaluate_mode("sft+rag", samples)

    results = {
        "baseline": baseline["metrics"],
        "sft": sft["metrics"],
        "sft+rag": sft_rag["metrics"],
    }

    tag = config.eval_tag or "default"
    out = os.path.join(config.eval_dir, f"ablation_study_{tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    sample_rows = []
    for idx, sample in enumerate(samples):
        sample_rows.append(
            {
                "id": idx,
                "question": sample.get("question", sample.get("instruction", "")),
                "reference": sample.get("answer", sample.get("output", "")),
                "baseline_pred": baseline["predictions"][idx],
                "sft_pred": sft["predictions"][idx],
                "sft_rag_pred": sft_rag["predictions"][idx],
            }
        )

    sample_out = os.path.join(config.eval_dir, f"ablation_samples_{tag}.json")
    with open(sample_out, "w", encoding="utf-8") as f:
        json.dump(sample_rows, f, ensure_ascii=False, indent=2)
    print(f"Saved evaluation to {out}")
    print(f"Saved sampled predictions to {sample_out}")


if __name__ == "__main__":
    main()
