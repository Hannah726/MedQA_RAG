"""
Gradio Web Interface for Medical Chatbot
Interactive demo with RAG visualization
"""

import os
import sys
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add scripts to path
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))

try:
    from config_v2 import config
except ImportError:
    from config import config

try:
    from rag_system_v2 import MedicalRAGv2
    RAG_VERSION = "v2"
except ImportError:
    from rag_system import MedicalRAG
    RAG_VERSION = "v1"


class MedicalChatbotDemo:
    """Medical Chatbot with Gradio Interface"""
    
    def __init__(self, model_path: str = None, enable_rag: bool = True):
        self.model_path = model_path or config.get_model_output_path(f"{config.active_model}_sft")
        self.enable_rag = enable_rag
        self.model = None
        self.tokenizer = None
        self.rag = None
        
        print("Loading model for demo...")
        self.load_model()
    
    def load_model(self):
        """Load model and RAG system"""
        print(f"Loading model from {self.model_path}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        print("✓ Model loaded")
        
        if self.enable_rag:
            if RAG_VERSION == "v2":
                self.rag = MedicalRAGv2()
            else:
                self.rag = MedicalRAG()
            
            try:
                self.rag.load_index()
                print(f"✓ RAG system loaded ({RAG_VERSION})")
            except Exception as e:
                print(f"⚠️  Could not load RAG: {e}")
                self.rag = None
    
    def chat(self, question: str, use_rag: bool, temperature: float, max_length: int):
        """
        Generate response to user question
        
        Args:
            question: User's medical question
            use_rag: Whether to use RAG
            temperature: Generation temperature
            max_length: Maximum response length
        
        Returns:
            response: Generated answer
            contexts: Retrieved contexts (if RAG enabled)
        """
        if not question.strip():
            return "请输入问题", ""
        
        # Prepare prompt
        contexts_text = ""
        if use_rag and self.rag:
            if RAG_VERSION == "v2":
                prompt, contexts = self.rag.augment_prompt(question, return_context=True)
                
                # Format contexts for display
                contexts_list = []
                for i, ctx in enumerate(contexts, 1):
                    score = ctx.get('rerank_score', ctx.get('score', 0))
                    method = ctx.get('method', 'unknown')
                    contexts_list.append(f"**[文档 {i}]** ({method}, 相关度: {score:.4f})\n{ctx['text'][:300]}...\n")
                
                contexts_text = "\n---\n".join(contexts_list)
            else:
                prompt = self.rag.augment_prompt(question)
                contexts_text = "使用RAG (v1版本)"
        else:
            prompt = f"### 问题:\n{question}\n\n### 回答:\n"
            contexts_text = "未使用RAG"
        
        # Generate
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                do_sample=True if temperature > 0 else False,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer
        if "### 回答:" in response:
            response = response.split("### 回答:")[-1].strip()
        elif "答案:" in response:
            response = response.split("答案:")[-1].strip()
        
        return response, contexts_text
    
    def create_interface(self):
        """Create Gradio interface"""
        
        # Custom CSS
        css = """
        #chatbot {
            height: 500px;
            overflow-y: auto;
        }
        #contexts {
            height: 400px;
            overflow-y: auto;
        }
        """
        
        with gr.Blocks(css=css, title="医疗问答助手") as demo:
            gr.Markdown("""
            # 🏥 医疗问答助手 Demo
            
            基于Qwen微调的中文医疗问答系统，支持RAG增强检索
            
            **注意**: 本系统仅供演示和研究使用，不能替代专业医疗建议！
            """)
            
            with gr.Row():
                with gr.Column(scale=2):
                    # Input
                    question_input = gr.Textbox(
                        label="请输入您的医疗问题",
                        placeholder="例如：高血压患者需要注意什么？",
                        lines=3
                    )
                    
                    # Settings
                    with gr.Accordion("高级设置", open=False):
                        use_rag_checkbox = gr.Checkbox(
                            label="使用RAG检索增强",
                            value=True,
                            info="启用后会检索相关医学知识辅助回答"
                        )
                        temperature_slider = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.7,
                            step=0.1,
                            label="温度 (Temperature)",
                            info="越高越有创造性，越低越保守"
                        )
                        max_length_slider = gr.Slider(
                            minimum=128,
                            maximum=1024,
                            value=512,
                            step=128,
                            label="最大回答长度",
                            info="生成答案的最大字数"
                        )
                    
                    # Buttons
                    with gr.Row():
                        submit_btn = gr.Button("🔍 提交问题", variant="primary")
                        clear_btn = gr.Button("🗑️ 清除")
                    
                    # Response
                    response_output = gr.Textbox(
                        label="💡 AI回答",
                        lines=10,
                        elem_id="chatbot"
                    )
                
                with gr.Column(scale=1):
                    # Retrieved contexts (only shown when RAG enabled)
                    contexts_output = gr.Markdown(
                        label="📚 检索到的相关文档",
                        elem_id="contexts"
                    )
            
            # Examples
            gr.Examples(
                examples=[
                    ["什么是高血压？有哪些症状？"],
                    ["糖尿病患者的饮食应该注意什么？"],
                    ["感冒发烧怎么处理？"],
                    ["如何预防心脏病？"],
                    ["失眠有哪些常见原因？"]
                ],
                inputs=question_input
            )
            
            # Disclaimer
            gr.Markdown("""
            ---
            **⚠️ 重要提示**:
            - 本系统仅供演示和学习使用
            - 不能替代专业医疗诊断和建议
            - 如有健康问题，请及时就医
            - AI回答可能存在错误或偏差
            """)
            
            # Event handlers
            submit_btn.click(
                fn=self.chat,
                inputs=[question_input, use_rag_checkbox, temperature_slider, max_length_slider],
                outputs=[response_output, contexts_output]
            )
            
            clear_btn.click(
                fn=lambda: ("", "", ""),
                outputs=[question_input, response_output, contexts_output]
            )
        
        return demo


def main():
    """Launch Gradio demo"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Medical Chatbot Demo")
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help='Path to fine-tuned model (default: from config)'
    )
    parser.add_argument(
        '--enable_rag',
        action='store_true',
        default=True,
        help='Enable RAG system'
    )
    parser.add_argument(
        '--share',
        action='store_true',
        help='Create public link'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=7860,
        help='Port to run on'
    )
    
    args = parser.parse_args()
    
    # Create demo
    print("=" * 60)
    print("Initializing Medical Chatbot Demo")
    print("=" * 60)
    
    chatbot = MedicalChatbotDemo(
        model_path=args.model_path,
        enable_rag=args.enable_rag
    )
    
    demo = chatbot.create_interface()
    
    # Launch
    print("\n" + "=" * 60)
    print("🚀 Launching Gradio Interface...")
    print("=" * 60)
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        show_error=True
    )


if __name__ == "__main__":
    main()