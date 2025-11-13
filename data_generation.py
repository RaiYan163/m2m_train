import google.generativeai as genai
import json
import random
import time
from typing import List, Dict, Any

# ==============================
#  CONFIGURATION
# ==============================
GEMINI_API_KEY = "AIzaSyDLMPG8JzNKFPG8_z68Exdu0F_YEYzj8AA"
genai.configure(api_key=GEMINI_API_KEY)


class SceneDataGenerator:
    def __init__(self):
        self.model = genai.GenerativeModel('gemini-pro')
        self.room_objects = [
            "desk", "chair", "water_bottle", "tv", "pc", "laptop", "mouse",
            "cable_strip", "riser", "lamp", "divider", "wallet", "curtain",
            "boxes", "power_brick", "usb_hub"
        ]

    # ----------------------------------------------------------
    # Generate spatial language description
    # ----------------------------------------------------------
    def generate_spatial_description(self, object_positions: Dict) -> str:
        description_parts = []

        if "desk" in object_positions:
            desk_desc = (
                "Entering from the door and facing forward, "
                "the white desk is on your right in the front-right corner"
            )
            if "laptop" in object_positions:
                desk_desc += "; only an open laptop sits on it"
                if "mouse" in object_positions:
                    desk_desc += " with a mouse to the right"
            description_parts.append(desk_desc + ".")

        if "tv" in object_positions and "pc" in object_positions:
            description_parts.append(
                "A TV/monitor on a low stand is in front and a little left of center "
                "with a small form-factor PC nearby."
            )

        if "chair" in object_positions:
            chair_desc = "A rolling chair sits between the door and the desk"
            if "water_bottle" in object_positions:
                chair_desc += ", with a blue water bottle on the floor to its right"
            description_parts.append(chair_desc + ".")

        other_items = []
        if "cable_strip" in object_positions:
            other_items.append("a cable strip lies near the middle of the floor")
        if "riser" in object_positions:
            other_items.append("a spare white riser stands mid-left")
        if "lamp" in object_positions:
            other_items.append("a slim floor lamp is near the front wall")
        if "divider" in object_positions:
            other_items.append("an acoustic divider runs along the right wall behind the desk")
        if "wallet" in object_positions:
            other_items.append("a shelf on the left wall holds a wallet beside a light curtain")
        if "boxes" in object_positions:
            other_items.append("boxes and a power adapter are in the back-left corner")
        if "usb_hub" in object_positions:
            other_items.append("a compact USB hub rests near the lamp at the front")

        if other_items:
            description_parts.append("Also, " + ", ".join(other_items) + ".")

        return " ".join(description_parts)

    # ----------------------------------------------------------
    # Generate numeric coordinates
    # ----------------------------------------------------------
    def generate_object_positions(self, room_size: List[float]) -> Dict[str, List[float]]:
        p = {}

        # desk + laptop + mouse
        p["desk"] = [7 + random.uniform(-0.5, 0.5),
                     6 + random.uniform(-0.5, 0.5), 0.75]
        p["chair"] = [4.5 + random.uniform(-0.5, 0.5),
                      5 + random.uniform(-0.5, 0.5), 0.6]
        p["laptop"] = [p["desk"][0] + random.uniform(0.0, 0.3),
                       p["desk"][1] + random.uniform(0.0, 0.3),
                       p["desk"][2] + 0.15]
        p["mouse"] = [p["laptop"][0] + 0.4 + random.uniform(-0.1, 0.1),
                      p["laptop"][1] + 0.1 + random.uniform(-0.1, 0.1),
                      p["laptop"][2] + 0.01]

        # front-left tv + pc
        p["tv"] = [4 + random.uniform(-0.5, 0.5),
                   7 + random.uniform(-0.5, 0.5), 1.0]
        p["pc"] = [3.7 + random.uniform(-0.3, 0.3),
                   6.7 + random.uniform(-0.3, 0.3), 0.4]

        # near chair
        p["water_bottle"] = [p["chair"][0] + 0.4 + random.uniform(-0.2, 0.2),
                             p["chair"][1] - 1.0 + random.uniform(-0.2, 0.2),
                             0.25]

        # misc
        p["cable_strip"] = [5.0, 5.0, 0.0]
        p["riser"] = [3.0, 5.5, 0.8]
        p["lamp"] = [4.8, 8.8, 1.6]
        p["divider"] = [8.5, 6.5, 1.0]
        p["wallet"] = [1.1, 5.2, 1.2]
        p["curtain"] = [1.4, 5.6, 2.0]
        p["boxes"] = [1.0, 1.0, 0.8]
        p["power_brick"] = [1.3, 1.3, 0.2]
        p["usb_hub"] = [4.9, 8.5, 0.7]

        return p

    # ----------------------------------------------------------
    # Convert full scene → Alpaca-style record
    # ----------------------------------------------------------
    def convert_to_alpaca(self, scene: Dict[str, Any]) -> Dict[str, str]:
        description = scene["description"]
        obj_lines = []

        for obj, data in scene["objects"].items():
            if data["present"] == 1:
                x, y, z = data["xyz"]
                obj_lines.append(
                    f"{obj}= ({round(x, 2)}, {round(y, 2)}, {round(z, 2)})"
                )

        output_text = "; ".join(obj_lines)

        return {
            "instruction": "Given a natural language spatial description of a room and a robot's position, output the coordinates of all mentioned objects.",
            "input": description,
            "output": output_text
        }

    # ----------------------------------------------------------
    # Build one scene
    # ----------------------------------------------------------
    def generate_single_scene(self) -> Dict[str, Any]:
        room_bounds = [10.0, 10.0, 10.0]
        obj_positions = self.generate_object_positions(room_bounds)
        desc = self.generate_spatial_description(obj_positions)

        objects_dict = {
            obj: {"present": 1, "xyz": pos} for obj, pos in obj_positions.items()
        }
        # add missing
        for o in self.room_objects:
            if o not in objects_dict:
                objects_dict[o] = {"present": 0, "xyz": [0.0, 0.0, 0.0]}

        return {
            "room_bounds": room_bounds,
            "robot_pose_world": [0.0, 0.0, 0.0, 0, 0, 0],
            "description": desc,
            "objects": objects_dict
        }

    # ----------------------------------------------------------
    # Generate full dataset in Alpaca style
    # ----------------------------------------------------------
    def generate_dataset(self, n: int, output_file: str = "scene_dataset_alpaca.json"):
        print(f"Generating {n} scene samples...")

        records = []
        for i in range(n):
            try:
                scene = self.generate_single_scene()
                alpaca_item = self.convert_to_alpaca(scene)
                records.append(alpaca_item)
                print(f"✓ Generated sample {i+1}/{n}")
                time.sleep(0.05)
            except Exception as e:
                print(f"Error on sample {i+1}: {e}")

        with open(output_file, "w") as f:
            json.dump(records, f, indent=2)

        print(f"\n✅ Saved {len(records)} samples to {output_file}")
        return records


# ==========================================================
# Entry point
# ==========================================================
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
