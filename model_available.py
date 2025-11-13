import google.generativeai as genai

genai.configure(api_key="AIzaSyDLMPG8JzNKFPG8_z68Exdu0F_YEYzj8AA")

for model in genai.list_models():
    if "generateContent" in model.supported_generation_methods:
        print(model.name)