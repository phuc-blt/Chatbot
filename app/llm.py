import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig,AutoModelForCausalLM
import asyncio
import gc
import os



# Tăng timeout Hugging Face Hub
os.environ["HF_HUB_CONNECT_TIMEOUT"] = "60"
os.environ["HF_HUB_READ_TIMEOUT"] = "300"


class LLMGenerator:
    """
    Trình sinh câu trả lời dựa trên mô hình ngôn ngữ lớn (LLM)
    """

    def __init__(self, model_name: str = "meta-llama/Llama-3.2-1B", hf_token: str = None):
        """
        Khởi tạo model và tokenizer.
        """
        print(f"🚀 Đang load model {model_name}...")

        # Tăng timeout HuggingFace Hub
        os.environ["HF_HUB_CONNECT_TIMEOUT"] = "60"
        os.environ["HF_HUB_READ_TIMEOUT"] = "300"

        # Tải tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=hf_token)

        # Cấu hình load model 8-bit để tiết kiệm VRAM
        quant_config = BitsAndBytesConfig(load_in_8bit=True)

# Tải model (chạy trên 1 GPU duy nhất)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            quantization_config=quant_config,
            device_map={"": "cuda:0"},  # ép toàn bộ model lên GPU 0
            trust_remote_code=True,
            use_auth_token=hf_token
        ).eval()


        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"✅ Model đã sẵn sàng! Đang sử dụng: {self.device}")

    # ======================================================
    # 📌 HÀM XÂY DỰNG PROMPT
    # ======================================================
    '''
    def _build_prompt(self, question: str, context: str) -> str:
        context = context.strip() if context else "Không có thông tin."
        return (
            "<start_of_turn>user\n"
            "Bạn là một trợ lý AI. Hãy sử dụng thông tin trong thẻ <context> để trả lời câu hỏi.\n"
            "Chỉ được phép dựa trên nội dung trong <context> để tạo câu trả lời. "
            "Tuyệt đối không được thêm, suy luận, bịa đặt hay đưa thông tin ngoài <context>.\n"
            "Không được lặp lại câu hỏi, không giải thích, không phân tích, "
            "và không nói về bản thân hoặc nhiệm vụ của bạn.\n"
            "Câu trả lời phải ngắn gọn, tự nhiên, chính xác, đúng ngữ pháp tiếng Việt, "
            "và tập trung trực tiếp vào câu hỏi.\n"
            "Nếu nội dung trong <context> không đủ thông tin để trả lời, "
            "hãy chỉ nói: “Không có dữ liệu phù hợp.” — không nói thêm gì khác.\n"
            "Không chèn lại các tag như <context>, <question>, hoặc các hướng dẫn hệ thống.\n"
            "Không bắt đầu bằng cụm như 'Theo thông tin' hoặc 'Dựa trên context'. "
            "Chỉ viết ra phần câu trả lời cuối cùng.\n"
            "Không sử dụng dấu ngoặc kép trừ khi xuất hiện trong dữ liệu gốc.\n"
            "Trả lời bằng tiếng Việt hoàn chỉnh, không viết tắt, không để trống.\n"
            f"<context>\n{context}\n</context>\n\n"
            f"Câu hỏi: {question}\n"
            "Yêu cầu: Trả lời ngắn gọn, tự nhiên, đúng trọng tâm, "
            "và chỉ dựa vào thông tin trong <context> mà không lặp lại cụm 'Câu trả lời:'.\n"
            "<end_of_turn>\n"
            "<start_of_turn>model\n"
        )
'''
    def _build_prompt(self, question: str, context: str) -> str:
        context = context.strip() if context else "Không có thông tin."
        return (
            "Bạn là một trợ lý AI chuyên giải đáp các câu hỏi cho sinh viên trường Đại học Tư thục Quốc Tế Sài Gòn. Sử dụng thông tin tử thẻ <context> để sinh câu trả lời cho Câu hỏi được đề cập..\n"
            "Không cung cấp thêm thông tin nào khác.\n"
            "Nếu <context> không đủ thông tin hoặc câu hỏi không đúng, trả lời: 'Không có dữ liệu phù hợp.'\n"
            "Trả lời ngắn gọn, chính xác, bằng tiếng Việt.\n\n"
            f"<context>\n{context}\n</context>\n\n"
            f"Câu hỏi: {question}\n"
            "Câu trả lời:"
        )

    def generate(self, question: str, context: str, max_new_tokens: int = 5000, temperature: float = 0.2) -> str:
        """
        Sinh câu trả lời đồng bộ.
        """
        prompt = self._build_prompt(question, context)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        outputs = None
        try:
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    do_sample=True
                )

            # Giải mã văn bản
            text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Chỉ lấy phần sau "Câu trả lời:"
            if "Câu trả lời:" in text:
                text = text.split("Câu trả lời:")[-1].strip()

            # Nếu model trả về rỗng
            return text or "⚠️ Không có câu trả lời từ model."

        except Exception as e:
            print(f"❌ Lỗi khi sinh câu trả lời: {e}")
            return "⚠️ Có lỗi xảy ra khi sinh câu trả lời."

        finally:
            # Giải phóng tài nguyên GPU
            del inputs
            if outputs is not None:
                del outputs
            torch.cuda.empty_cache()
            gc.collect()

    # ======================================================
    # ⚙️ HỖ TRỢ BẤT ĐỒNG BỘ
    # ======================================================
    async def generate_async(self, question: str, context: str, max_new_tokens: int = 512, temperature: float = 0.7) -> str:
        """
        Chạy sinh câu trả lời trong thread riêng (phù hợp cho FastAPI).
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.generate, question, context, max_new_tokens, temperature)
