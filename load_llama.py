from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# 3.2B 1B checkpoint you mentioned
model_id = "meta-llama/Llama-3.2-1B"

# QLoRA-style 4-bit configuration
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",             # best quantization for QLoRA
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype="float16"       # can also try bfloat16
)

# Load the model
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    trust_remote_code=True  # In case custom tokenizer logic is needed
)

# Simple test prompt
prompt = "What is the tallest mountain in the world?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# Generate output
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
