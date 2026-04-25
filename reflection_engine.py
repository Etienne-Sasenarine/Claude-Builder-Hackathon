"""
MindSculpt reflection generation with non-clinical safety language.
"""

from typing import Dict, List, Tuple


def dominant_visual_description(summary: Dict[str, object]) -> str:
    density = str(summary.get("density", "moderate"))
    smoothness = str(summary.get("smoothness", "mixed"))
    energy = str(summary.get("movementEnergy", "medium"))
    style = str(summary.get("strokeStyle", "balloon"))
    return f"A {density}, {smoothness} {style} form with {energy} movement energy."


def build_reflection(summary: Dict[str, object], optional_context: str = "") -> Tuple[str, str, List[str]]:
    mode = str(summary.get("expressionMode", "custom")).lower()
    energy = str(summary.get("movementEnergy", "medium"))
    smoothness = str(summary.get("smoothness", "mixed"))
    density = str(summary.get("density", "moderate"))
    expansion = str(summary.get("expansion", "balanced"))
    frag = str(summary.get("fragmentation", "minimal"))

    if mode == "overwhelmed" and energy == "high" and smoothness == "jagged":
        title = "Compressed Momentum"
        reflection = "Your sculpture became dense, fast, and sharp. That may point to pressure, urgency, or feeling overloaded in this moment."
    elif mode == "calm" and smoothness == "smooth" and energy == "low":
        title = "Quiet Drift"
        reflection = "Your sculpture moved with softer transitions and a steady pace. That can reflect grounding, quiet, or a need for less intensity."
    elif mode == "numb" and density == "sparse":
        title = "Muted Outline"
        reflection = "Your sculpture stayed sparse and low-intensity. Rather than forcing one interpretation, it may reflect a quieter or more distant state."
    elif mode == "hopeful" and expansion == "expansive":
        title = "Open Lift"
        reflection = "Your sculpture expanded outward with lighter motion. That can suggest possibility, release, or a forward-moving feeling."
    elif mode == "scattered" or frag == "high":
        title = "Fragmented Signal"
        reflection = "Your sculpture split into frequent shifts and fragments. That can reflect many competing pulls happening at once."
    elif mode == "anger" and smoothness == "jagged":
        title = "Sharp Current"
        reflection = "Your sculpture carried quick, jagged turns and intense accents. This may reflect forceful energy looking for release."
    else:
        title = "Live Imprint"
        reflection = (
            f"Your sculpture formed a {density}, {smoothness} pattern with {energy} movement energy. "
            "It reads like a direct creative imprint of how your body moved through this moment."
        )

    if optional_context.strip():
        reflection += f" You described this as: \"{optional_context.strip()}\"."

    questions = [
        "What part of the sculpture feels most true to what you were feeling?",
        "If this sculpture had a title, what would you call it?",
        "What changed most from your first stroke to your final stroke?",
    ]
    return title, reflection, questions

