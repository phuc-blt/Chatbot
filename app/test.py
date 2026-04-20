from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
import os
model_id = "meta-llama/Llama-3.2-1B"
hf_token = os.environ.get("HUGGINGFACE_HUB_TOKEN")

tokenizer = AutoTokenizer.from_pretrained(model_id, use_auth_token=hf_token)
quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModel.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True,
    use_auth_token=hf_token
)
