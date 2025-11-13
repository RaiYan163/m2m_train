import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ==========================================================
# Load Base + LoRA Model
# ==========================================================
model_id = "meta-llama/Llama-3.2-1B"
adapter_dir = "llama3-1B-qLoRA-finetuned"

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

# Apply LoRA adapter
model = PeftModel.from_pretrained(base_model, adapter_dir)
model.eval()

# ==========================================================
# Inference Input Scene
# ==========================================================
# scene = """From the doorway, a desk sits front-right with a laptop and a mouse. 
# A TV and PC are slightly to the left. A chair is between the door and desk with 
# a water bottle beside it. A lamp stands near the front. Boxes and power brick 
# are in the back left."""

scene = """The desk is fixed in the front-right corner of the room, while the floor lamp stands tall near the front-left wall. The blue water bottle is placed just behind the lamp, resting near the floor and close to the eastern wall. The red coffee cup is sitting near the back-left corner, on the ground close to where the wall outlets are typically located. Meanwhile, the monitor is perched directly on top of the desk, aligned slightly toward the right edge."""
# ==========================================================
# Improved Prompt Format
# ==========================================================
prompt = f"""### Instruction:
Given a natural language spatial description of a room and a robot's position, output the coordinates of all mentioned objects.

### Input:
{scene}

### Output:"""


# ==========================================================
# Tokenize & Generate Output
# ==========================================================
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=700,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.2,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )

# ==========================================================
# Decode Output
# ==========================================================
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
if "### Output:" in response:
    result = response.split("### Output:")[-1].strip()
else:
    result = response.strip()

# Optional post-filter: truncate if model still hallucinates
result = result.split("\n")[0]  # Get only first line if necessary
print(result)
