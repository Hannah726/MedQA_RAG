"""Gradio demo for the unified medical QA pipeline."""

from __future__ import annotations

import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.config import SYSTEM_PROMPT, config
from scripts.retriever import HybridRetriever


class MedicalChatbotDemo:
    def __init__(self, model_path: str | None = None, enable_rag: bool = True):
        self.model_path = model_path or config.lora_output_dir
        self.enable_rag = enable_rag
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()
        self.retriever = None
        if self.enable_rag:
            try:
                self.retriever = HybridRetriever()
                self.retriever.load()
            except Exception as e:
                print(f"RAG load failed: {e}")

    def _build_prompt(self, question: str, use_rag: bool) -> tuple[str, str]:
        if use_rag and self.retriever is not None:
            docs = self.retriever.retrieve(question, top_k=5)
            context = "\n".join([f"[{i+1}] {d['text'][:220]}" for i, d in enumerate(docs)])
            prompt = self.retriever.build_prompt(question)
            return prompt, context

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), "未使用RAG"
        return f"问题：{question}\n回答：", "未使用RAG"

    def chat(self, question: str, use_rag: bool, temperature: float, max_length: int):
        if not question.strip():
            return "请输入问题", ""
        prompt, contexts = self._build_prompt(question, use_rag)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = text[len(prompt):].strip() if text.startswith(prompt) else text
        return answer, contexts

    def create_interface(self):
        with gr.Blocks(title="医疗问答助手") as demo:
            gr.Markdown("# 🏥 医疗问答助手 Demo")
            question_input = gr.Textbox(label="请输入问题", lines=3)
            use_rag_checkbox = gr.Checkbox(label="使用RAG", value=True)
            temperature = gr.Slider(0.1, 1.0, value=0.3, step=0.1, label="temperature")
            max_len = gr.Slider(64, 1024, value=256, step=64, label="max_new_tokens")
            submit = gr.Button("提交", variant="primary")
            answer = gr.Textbox(label="回答", lines=10)
            contexts = gr.Textbox(label="检索上下文", lines=10)
            submit.click(self.chat, inputs=[question_input, use_rag_checkbox, temperature, max_len], outputs=[answer, contexts])
        return demo


def main():
    demo = MedicalChatbotDemo(enable_rag=True)
    ui = demo.create_interface()
    ui.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
