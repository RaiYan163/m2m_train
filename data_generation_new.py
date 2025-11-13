# import google.generativeai as genai
# import json
# import time
# import random
# from typing import List, Dict, Any

# # ==============================
# #  CONFIGURATION
# # ==============================
# GEMINI_API_KEY = "AIzaSyDLMPG8JzNKFPG8_z68Exdu0F_YEYzj8AA"  # Replace with your real API key
# genai.configure(api_key=GEMINI_API_KEY)

# FEW_SHOT_EXAMPLES = [
#     {
#         "input": "The blue water bottle now rests on the desk. The monitor is on the floor, directly in front of the middle wall (on the side opposite the door). The red coffee cup is located a short distance to the north of the lamp and relatively close to the east wall; it's roughly aligned with the lamp along the East-West axis.",
#         "output": "desk= (7.5, 8.0, 4.5); lamp= (9.0, 1.0, 1.6); blue_water_bottle= (7.6, 8.1, 4.6); monitor= (5.1, 5.0, 0.4); red_coffee_cup= (9.0, 3.0, 0.8)"
#     },
#     {
#         "input": "The red coffee cup with a Coke logo is perched on top of the middle wall near its center. The monitor is placed on the ground between the desk and the north wall. The water bottle is just left of the lamp, close to the floor.",
#         "output": "desk= (7.5, 8.0, 4.5); lamp= (9.0, 1.0, 1.6); red_coffee_cup= (5.0, 5.0, 5.0); monitor= (7.5, 9.0, 0.3); blue_water_bottle= (8.2, 1.2, 0.1)"
#     }
# ]

# FIXED_INSTRUCTION = "Given a natural language spatial description of a room and a robot's position, output the coordinates of all mentioned objects."

# class SceneDataGenerator:
#     def __init__(self):
#         self.model = genai.GenerativeModel('gemini-2.5-flash')  
#     def call_gemini(self, scene_description: str) -> str:
#         prompt = [
#             {"role": "user", "parts": [
#                 "You are given a 10x10x10 room. Some objects are fixed (desk, lamp), and others are variable (monitor, blue water bottle, red coffee cup)."
#                 " Your job is to return the coordinates of all mentioned objects as 'object= (x.xx, y.yy, z.zz); ...'."
#             ]}
#         ]

#         for example in FEW_SHOT_EXAMPLES:
#             prompt.append({"role": "user", "parts": [example["input"]]})
#             prompt.append({"role": "model", "parts": [example["output"]]})

#         prompt.append({"role": "user", "parts": [scene_description]})

#         try:
#             response = self.model.generate_content(prompt)
#             return response.text.strip()
#         except Exception as e:
#             print(f"Gemini error: {e}")
#             return ""

#     def generate_random_scene_description(self) -> str:
#         templates = [
#             "The blue water bottle is placed just to the right of the lamp. The monitor is lying on the floor between the desk and the wall. The red coffee cup with a Coke logo is on the far end of the desk.",
#             "The monitor is near the southeast corner, a bit behind the lamp. The water bottle rests on the desk, and the Coke cup is in front of the middle wall.",
#             "The red coffee cup is near the door, placed on the ground. The blue water bottle is just beside the lamp. The monitor is on top of the desk."
#         ]
#         return random.choice(templates)

#     def generate_dataset(self, n: int, output_file: str = "scene_dataset_alpaca.json"):
#         print(f"Generating {n} scene samples using Gemini...")
#         records = []
#         for i in range(n):
#             try:
#                 desc = self.generate_random_scene_description()
#                 coord_output = self.call_gemini(desc)
#                 if coord_output:
#                     record = {
#                         "instruction": FIXED_INSTRUCTION,
#                         "input": desc,
#                         "output": coord_output
#                     }
#                     records.append(record)
#                     print(f"✓ Sample {i+1}/{n} done")
#                 else:
#                     print(f"✗ Sample {i+1} skipped due to empty Gemini output.")
#                 time.sleep(0.1)
#             except Exception as e:
#                 print(f"Error at sample {i+1}: {e}")

#         with open(output_file, "w") as f:
#             json.dump(records, f, indent=2)

#         print(f"\n✅ Saved {len(records)} samples to {output_file}")
#         return records

# def main():
#     gen = SceneDataGenerator()
#     try:
#         n = int(input("Enter number of scene samples to generate: "))
#         out = input("Enter output filename (default: scene_dataset_alpaca.json): ") or "scene_dataset_alpaca.json"
#         dataset = gen.generate_dataset(n, out)

#         if dataset:
#             print("\nFirst example preview:")
#             print(json.dumps(dataset[0], indent=2))
#     except ValueError:
#         print("Please enter a valid number.")
#     except Exception as e:
#         print(f"Error: {e}")

# if __name__ == "__main__":
#     main()

import google.generativeai as genai
import json
import time
import random
from typing import List, Dict, Any
from tqdm import tqdm  # ✅ Added for progress bar

# ==============================
#  CONFIGURATION
# ==============================
GEMINI_API_KEY = "AIzaSyDLMPG8JzNKFPG8_z68Exdu0F_YEYzj8AA"  # Replace with your real API key
genai.configure(api_key=GEMINI_API_KEY)

FEW_SHOT_EXAMPLES = [
    {
        "input": "The blue water bottle now rests on the desk. The monitor is on the floor, directly in front of the middle wall (on the side opposite the door). The red coffee cup is located a short distance to the north of the lamp and relatively close to the east wall; it's roughly aligned with the lamp along the East-West axis.",
        "output": "desk= (7.5, 8.0, 4.5); lamp= (9.0, 1.0, 1.6); blue_water_bottle= (7.6, 8.1, 4.6); monitor= (5.1, 5.0, 0.4); red_coffee_cup= (9.0, 3.0, 0.8)"
    },
    {
        "input": "The red coffee cup with a Coke logo is perched on top of the middle wall near its center. The monitor is placed on the ground between the desk and the north wall. The water bottle is just left of the lamp, close to the floor.",
        "output": "desk= (7.5, 8.0, 4.5); lamp= (9.0, 1.0, 1.6); red_coffee_cup= (5.0, 5.0, 5.0); monitor= (7.5, 9.0, 0.3); blue_water_bottle= (8.2, 1.2, 0.1)"
    }
]

FIXED_INSTRUCTION = "Given a natural language spatial description of a room and a robot's position, output the coordinates of all mentioned objects."

class SceneDataGenerator:
    def __init__(self):
        self.model = genai.GenerativeModel('gemini-2.5-flash')

    def call_gemini(self, scene_description: str) -> str:
        prompt = [
            {"role": "user", "parts": [
                "You are given a 10x10x10 room. Some objects are fixed (desk, lamp), and others are variable (monitor, blue water bottle, red coffee cup)."
                " Your job is to return the coordinates of all mentioned objects as 'object= (x.xx, y.yy, z.zz); ...'."
            ]}
        ]

        for example in FEW_SHOT_EXAMPLES:
            prompt.append({"role": "user", "parts": [example["input"]]})
            prompt.append({"role": "model", "parts": [example["output"]]})

        prompt.append({"role": "user", "parts": [scene_description]})

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"\nGemini error: {e}")
            return ""

    def generate_random_scene_description(self) -> str:
        templates = [
            "The blue water bottle is placed just to the right of the lamp. The monitor is lying on the floor between the desk and the wall. The red coffee cup with a Coke logo is on the far end of the desk.",
            "The monitor is near the southeast corner, a bit behind the lamp. The water bottle rests on the desk, and the Coke cup is in front of the middle wall.",
            "The red coffee cup is near the door, placed on the ground. The blue water bottle is just beside the lamp. The monitor is on top of the desk."
        ]
        return random.choice(templates)

    def generate_dataset(self, n: int, output_file: str = "scene_dataset_alpaca.json"):
        print(f"\nGenerating {n} scene samples using Gemini...\n")
        records = []

        for i in tqdm(range(n), desc="Progress", unit="sample"):
            try:
                desc = self.generate_random_scene_description()
                coord_output = self.call_gemini(desc)
                if coord_output:
                    record = {
                        "instruction": FIXED_INSTRUCTION,
                        "input": desc,
                        "output": coord_output
                    }
                    records.append(record)
                else:
                    tqdm.write(f"✗ Sample {i+1} skipped due to empty Gemini output.")
                time.sleep(0.1)
            except Exception as e:
                tqdm.write(f"Error at sample {i+1}: {e}")

        with open(output_file, "w") as f:
            json.dump(records, f, indent=2)

        print(f"\nSaved {len(records)} samples to {output_file}")
        return records

def main():
    gen = SceneDataGenerator()
    try:
        n = int(input("Enter number of scene samples to generate: "))
        out = input("Enter output filename (default: scene_dataset_alpaca.json): ") or "scene_dataset_alpaca.json"
        dataset = gen.generate_dataset(n, out)

        if dataset:
            print("\nFirst example preview:")
            print(json.dumps(dataset[0], indent=2))
    except ValueError:
        print("Please enter a valid number.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
