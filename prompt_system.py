"""
MindSculpt creative prompt system: prompts, palettes, and reflections.

Palettes are stored as BGR tuples for OpenCV.
"""

import random
from typing import Dict, List, Tuple


Color = Tuple[int, int, int]  # BGR

# fmt: off
PROMPTS: List[Dict] = [
    {
        "text": "Draw anger.",
        "mood": "anger",
        # Red, orange, sharp yellow (BGR)
        "palette": [(20, 20, 220), (0, 80, 255), (0, 155, 255), (30, 60, 200)],
        "base_mode": "anger",
    },
    {
        "text": "Draw a river.",
        "mood": "flow",
        # Teal, blue-green (BGR)
        "palette": [(128, 128, 0), (160, 150, 20), (100, 110, 0), (170, 165, 40)],
        "base_mode": "calm",
    },
    {
        "text": "Draw something heavy.",
        "mood": "heaviness",
        # Dark red, purple, near-black (BGR)
        "palette": [(0, 0, 100), (80, 0, 80), (40, 0, 60), (60, 20, 90)],
        "base_mode": "numb",
    },
    {
        "text": "Draw a storm.",
        "mood": "storm",
        # Purple, gray, white flash (BGR)
        "palette": [(150, 50, 100), (130, 100, 120), (210, 200, 215), (80, 60, 130)],
        "base_mode": "overwhelmed",
    },
    {
        "text": "Draw a safe place.",
        "mood": "safety",
        # Amber, soft green, cream (BGR)
        "palette": [(0, 191, 255), (144, 238, 144), (180, 220, 240), (80, 200, 200)],
        "base_mode": "calm",
    },
    {
        "text": "Draw something you want to let go of.",
        "mood": "release",
        # Teal, pale green, white (BGR)
        "palette": [(128, 128, 0), (152, 251, 152), (180, 230, 190), (100, 160, 80)],
        "base_mode": "hopeful",
    },
    {
        "text": "Draw stillness.",
        "mood": "stillness",
        # Soft blue, lavender, pale (BGR: R=180,G=190,B=230 → 230,190,180)
        "palette": [(230, 190, 180), (250, 220, 220), (220, 205, 195), (240, 215, 210)],
        "base_mode": "calm",
    },
    {
        "text": "Draw motion.",
        "mood": "motion",
        # Bright cyan, warm yellow, energetic (BGR)
        "palette": [(255, 200, 30), (200, 240, 60), (255, 180, 0), (180, 230, 80)],
        "base_mode": "scattered",
    },
    {
        "text": "Draw a wall.",
        "mood": "pressure",
        # Dark red, muted purple, near-black (BGR)
        "palette": [(0, 0, 90), (60, 0, 60), (30, 30, 60), (0, 60, 130)],
        "base_mode": "numb",
    },
    {
        "text": "Draw sadness.",
        "mood": "sadness",
        # Blue, gray-blue, muted violet (BGR: R=0,G=0,B=205 → 205,0,0)
        "palette": [(205, 0, 0), (237, 149, 100), (180, 120, 80), (200, 160, 120)],
        "base_mode": "numb",
    },
    {
        "text": "Draw hope.",
        "mood": "hope",
        # Gold, white, warm pink (BGR: gold R=255,G=215,B=0 → 0,215,255)
        "palette": [(0, 215, 255), (193, 182, 255), (230, 245, 255), (150, 200, 255)],
        "base_mode": "hopeful",
    },
    {
        "text": "Draw something that feels overwhelming.",
        "mood": "overwhelm",
        # Deep purple, red-orange, hot pink (BGR)
        "palette": [(211, 0, 148), (0, 69, 255), (180, 105, 255), (100, 40, 200)],
        "base_mode": "overwhelmed",
    },
]
# fmt: on

SESSION_PROMPT_COUNT = 4  # prompts per session


def get_session_prompts() -> List[Dict]:
    """Return a shuffled selection of prompts for a session."""
    pool = PROMPTS.copy()
    random.shuffle(pool)
    return pool[:SESSION_PROMPT_COUNT]


# ---------------------------------------------------------------------------
# Per-prompt reflection
# ---------------------------------------------------------------------------

def _movement_desc(energy: str, smoothness: str, density: str, expansion: str) -> str:
    parts = []
    if energy == "high":
        parts.append("fast")
    elif energy == "low":
        parts.append("slow")
    if smoothness == "jagged":
        parts.append("jagged")
    elif smoothness == "smooth":
        parts.append("smooth")
    if density == "dense":
        parts.append("dense")
    elif density == "sparse":
        parts.append("sparse")
    if expansion == "expansive":
        parts.append("expansive")
    elif expansion == "contained":
        parts.append("contained")
    return ", ".join(parts) if parts else "moderate"


def _style_desc(style: str, metrics: Dict) -> str:
    avg_stroke = float(metrics.get("averageStrokeLength", 0.0))
    total_strokes = int(metrics.get("totalStrokes", 0))
    style = style.lower()
    if style == "thread":
        return "Thread-like lines made the drawing feel wiry and connective."
    if style == "ribbon":
        return "Ribbon-like strokes gave the drawing a sweeping, continuous feel."
    if style == "glass":
        return "The glass style gave the drawing a sharper, more delicate edge."
    if style == "smoke":
        return "The smoke style made the drawing feel diffused and harder to pin down."
    if style == "crystal":
        return "The crystal style emphasized facets and hard turns in the form."
    if style == "spark":
        return "The spark style made the drawing feel bright, flickering, and alert."
    if style == "ink":
        return "The ink style made the marks feel direct and committed."
    if avg_stroke > 0.28:
        return "Longer strokes gave the drawing a more continuous, committed shape."
    if total_strokes >= 12:
        return "Many shorter strokes made the drawing feel layered and cumulative."
    return "The chosen drawing style shaped how the feeling came across on screen."


def get_prompt_reflection(
    prompt: Dict, metrics: Dict
) -> Tuple[str, str, List[str]]:
    """
    Generate a non-clinical reflection for one completed prompt.
    metrics keys: movementEnergy, smoothness, density, expansion (camelCase from SessionMetrics)
    Returns (title, reflection_text, [q1, q2])
    """
    mood = prompt.get("mood", "")
    prompt_text = prompt.get("text", "")
    energy = str(metrics.get("movementEnergy", "medium"))
    smoothness = str(metrics.get("smoothness", "mixed"))
    density = str(metrics.get("density", "moderate"))
    expansion = str(metrics.get("expansion", "balanced"))
    stroke_style = str(metrics.get("strokeStyle", "balloon"))
    desc = _movement_desc(energy, smoothness, density, expansion)
    style_desc = _style_desc(stroke_style, metrics)

    if mood == "anger":
        if energy == "high" and smoothness == "jagged":
            title, body = "Sharp Release", (
                f"Your anger drawing became {desc}, with bursts through the red-orange palette. "
                "That may reflect intensity, pressure, or something hard to contain."
            )
        elif energy == "low" and smoothness == "smooth":
            title, body = "Held Tension", (
                f"Your anger drawing stayed slower and more contained than expected — {desc}. "
                "That may suggest something held back, or anger that has gone quiet."
            )
        else:
            title, body = "Felt Pressure", (
                f"Your anger drawing moved {desc}. "
                "That could reflect how this feeling lives in your body — its weight and direction."
            )

    elif mood == "flow":
        if smoothness == "smooth" and expansion != "contained":
            title, body = "Open Current", (
                f"Your river drawing moved {desc}, spreading outward. "
                "That may suggest ease of movement, flow, or something finding its way."
            )
        elif smoothness == "jagged" or expansion == "contained":
            title, body = "Blocked Stream", (
                f"Your river drawing became {desc}, with sharp turns or tight shapes. "
                "That may suggest movement that feels urgent, constrained, or blocked."
            )
        else:
            title, body = "Moving Water", (
                f"Your river drawing moved {desc}. "
                "It may capture how things feel when they are in motion — freely or with resistance."
            )

    elif mood == "heaviness":
        if density == "dense" and expansion == "contained":
            title, body = "Concentrated Weight", (
                f"Your drawing became {desc}, returning to the same area. "
                "That may suggest weight or pressure that feels concentrated and hard to lift."
            )
        else:
            title, body = "Felt Gravity", (
                f"Your heaviness drawing moved {desc}. "
                "That could reflect how this kind of feeling takes up space — or doesn't."
            )

    elif mood == "storm":
        if energy == "high" or smoothness == "jagged":
            title, body = "Active Front", (
                f"Your storm drawing became {desc}, with shifts in direction and intensity. "
                "That may reflect turbulence, change, or something building."
            )
        else:
            title, body = "Quiet Before", (
                f"Your storm drawing stayed {desc}. "
                "That could reflect anticipation, stillness before movement, or a storm already passed."
            )

    elif mood == "safety":
        if smoothness == "smooth" and energy != "high":
            title, body = "Safe Ground", (
                f"Your safe place drawing stayed {desc}, with softer movement. "
                "That may reflect calm, distance, or a need for room to breathe."
            )
        elif energy == "high" or smoothness == "jagged":
            title, body = "Unsteady Place", (
                f"Your safe place drawing moved {desc}. "
                "That might suggest the safe place feels complicated, fragile, or still being found."
            )
        else:
            title, body = "Held Space", (
                f"Your safe place drawing moved {desc}. "
                "The quality of the movement may say something about what safety feels like for you right now."
            )

    elif mood == "release":
        if expansion == "expansive" or smoothness == "smooth":
            title, body = "Letting Go", (
                f"Your drawing spread {desc}, opening outward. "
                "That may reflect a readiness to release, or something that wants more space."
            )
        elif expansion == "contained" or density == "dense":
            title, body = "Still Holding", (
                f"Your drawing stayed {desc}. "
                "That could reflect something not yet ready to let go, or the weight of what is being carried."
            )
        else:
            title, body = "In Between", (
                f"Your drawing moved {desc}. "
                "Release sometimes feels gradual — this may reflect that in-between moment."
            )

    elif mood == "stillness":
        if smoothness == "smooth" and energy == "low":
            title, body = "Quiet Still", (
                f"Your stillness drawing moved {desc}, with slow transitions. "
                "That may reflect a real sense of rest, or the shape stillness takes for you."
            )
        elif energy == "high" or smoothness == "jagged":
            title, body = "Restless Still", (
                f"Your stillness drawing became {desc}. "
                "Stillness doesn't always feel still — this may reflect effort, searching, or difficulty settling."
            )
        else:
            title, body = "Held Quiet", (
                f"Your stillness drawing moved {desc}. "
                "That might reflect how your version of stillness actually looks and feels."
            )

    elif mood == "motion":
        if energy == "high" and expansion == "expansive":
            title, body = "Full Motion", (
                f"Your motion drawing became {desc}, spreading across the space. "
                "That could reflect energy that wants to move freely, expand, or go somewhere."
            )
        elif expansion == "contained":
            title, body = "Contained Drive", (
                f"Your motion drawing moved {desc} but stayed contained. "
                "That may suggest energy that feels directed, bottled up, or channeled inward."
            )
        else:
            title, body = "In Motion", (
                f"Your motion drawing moved {desc}. "
                "The way you drew motion may say something about how movement feels to you right now."
            )

    elif mood == "pressure":
        if density == "dense" or smoothness == "jagged":
            title, body = "Solid Barrier", (
                f"Your wall drawing became {desc}, with concentrated strokes. "
                "That may suggest something that feels real, thick, or hard to pass through."
            )
        elif expansion == "expansive":
            title, body = "Wide Boundary", (
                f"Your wall drawing spread {desc}. "
                "That could reflect a boundary that feels very large, or one that surrounds more than one thing."
            )
        else:
            title, body = "Built Structure", (
                f"Your wall drawing moved {desc}. "
                "The shape of a wall — how tall, how wide, how solid — may reflect what this kind of obstacle feels like."
            )

    elif mood == "sadness":
        if energy == "low" and smoothness == "smooth":
            title, body = "Soft Blue", (
                f"Your sadness drawing moved {desc}, with gentle transitions. "
                "That may reflect quiet grief, distance, or something that has settled."
            )
        elif energy == "high" or smoothness == "jagged":
            title, body = "Active Grief", (
                f"Your sadness drawing became {desc}. "
                "That could reflect sadness that is still active, close to the surface, or looking for expression."
            )
        else:
            title, body = "Carried Weight", (
                f"Your sadness drawing moved {desc}. "
                "There is no single shape for sadness — this may be yours right now."
            )

    elif mood == "hope":
        if expansion == "expansive" and energy != "low":
            title, body = "Open Lift", (
                f"Your hope drawing expanded {desc}, moving outward. "
                "That may reflect possibility, something ahead, or a feeling of opening up."
            )
        elif expansion == "contained" or energy == "low":
            title, body = "Quiet Ember", (
                f"Your hope drawing stayed {desc}. "
                "Hope doesn't always feel loud — this may reflect something small, protected, or still finding its way."
            )
        else:
            title, body = "Warm Light", (
                f"Your hope drawing moved {desc}. "
                "That may reflect the particular quality of hope you are carrying right now."
            )

    elif mood == "overwhelm":
        if energy == "high" and smoothness == "jagged":
            title, body = "Overloaded", (
                f"Your overwhelming drawing became {desc}, with intense bursts. "
                "That may reflect pressure, overload, or many things demanding attention at once."
            )
        elif density == "dense" and expansion == "contained":
            title, body = "Compressed", (
                f"Your overwhelming drawing became {desc}, concentrating inward. "
                "That may suggest weight that feels heavy and hard to expand out of."
            )
        else:
            title, body = "A Lot At Once", (
                f"Your overwhelming drawing moved {desc}. "
                "That could reflect the particular texture of too much, too fast, or too many things."
            )

    else:
        title = "Live Imprint"
        body = (
            f"You were prompted to '{prompt_text}' and your drawing became {desc}. "
            "That movement may reflect something about how this feels right now."
        )

    reflection = f"{body} {style_desc} Does that fit what you were trying to express?"
    questions = _get_questions(mood, energy, smoothness, expansion)
    return title, reflection, questions


def _get_questions(mood: str, energy: str, smoothness: str, expansion: str) -> List[str]:
    q_map: Dict[str, List[str]] = {
        "anger": [
            "What part of the drawing feels most like anger to you?",
            "Does this feel more like release, pressure, or frustration?",
        ],
        "flow": [
            "Where does the drawing feel most like a river, and where does it feel stuck?",
            "What would it look like if the river had more room to move?",
        ],
        "heaviness": [
            "Where does the heaviness seem to live in the drawing?",
            "What would it look like if the drawing had more space around it?",
        ],
        "storm": [
            "Does this storm feel like something building, peaking, or passing?",
            "What is at the center of the storm for you right now?",
        ],
        "safety": [
            "What makes this place feel safe or unsafe?",
            "Would you want to add more structure, warmth, or openness to it?",
        ],
        "release": [
            "What specifically are you trying to let go of in this drawing?",
            "Does the drawing feel more like releasing or still holding on?",
        ],
        "stillness": [
            "What part of the drawing feels most still to you?",
            "Is the stillness something you chose, or something you found?",
        ],
        "motion": [
            "Where does the motion in this drawing want to go?",
            "Does the movement feel free, or is something directing it?",
        ],
        "pressure": [
            "How thick or solid does this wall feel to you?",
            "Is the wall keeping something out, or holding something in?",
        ],
        "sadness": [
            "What part of the drawing feels most true to what sadness feels like for you?",
            "Does the sadness feel close, or like something viewed from a distance?",
        ],
        "hope": [
            "Where in the drawing do you feel the most hope?",
            "What would it take to make this drawing feel more hopeful?",
        ],
        "overwhelm": [
            "What part of the overwhelming feeling does this drawing capture most?",
            "If you could clear one part of the drawing, what would it be?",
        ],
    }
    default = [
        "What part of the drawing feels most true to what you were feeling?",
        "What changed most from your first stroke to your last?",
    ]
    return q_map.get(mood, default)


# ---------------------------------------------------------------------------
# Final session summary
# ---------------------------------------------------------------------------

def get_session_summary(completed_prompts: List[Dict]) -> Tuple[str, str]:
    """
    Generate a final session summary across all completed prompts.
    Returns (title, summary_text).
    """
    if not completed_prompts:
        return "Nothing Captured", "No prompts were completed this session."

    n = len(completed_prompts)
    energies = [p["metrics"].get("movementEnergy", "medium") for p in completed_prompts]
    smoothnesses = [p["metrics"].get("smoothness", "mixed") for p in completed_prompts]
    densities = [p["metrics"].get("density", "moderate") for p in completed_prompts]
    expansions = [p["metrics"].get("expansion", "balanced") for p in completed_prompts]
    stroke_styles = [str(p["metrics"].get("strokeStyle", "balloon")) for p in completed_prompts]

    dom_energy = max(set(energies), key=energies.count)
    dom_smooth = max(set(smoothnesses), key=smoothnesses.count)
    dom_density = max(set(densities), key=densities.count)
    dom_expansion = max(set(expansions), key=expansions.count)
    dom_style = max(set(stroke_styles), key=stroke_styles.count)

    prompt_names = [p["prompt"].get("text", "a prompt") for p in completed_prompts]
    if n <= 3:
        prompt_list = ", ".join(f'"{t}"' for t in prompt_names)
    else:
        prompt_list = ", ".join(f'"{t}"' for t in prompt_names[:3]) + f", and {n - 3} more"

    if dom_energy == "high" and dom_expansion == "contained":
        pattern = "high movement energy with contained shapes"
        insight = (
            "Your forms often became dense rather than expansive, which may suggest "
            "that the feelings you were expressing felt concentrated or hard to release. "
            "What would it look like to draw the same prompts with more space?"
        )
    elif dom_energy == "low" and dom_smooth == "smooth":
        pattern = "slow, smooth movement throughout"
        insight = (
            "Your drawings stayed measured and gentle across most prompts, which may "
            "suggest a tendency to move carefully through feeling, or a session of quieter expression. "
            "What part of these feelings still wants more movement?"
        )
    elif dom_smooth == "jagged" and dom_energy == "high":
        pattern = "fast, jagged movement across prompts"
        insight = (
            "Your drawings were consistently sharp and energetic, which may reflect "
            "strong, active, or restless emotional energy throughout the session. "
            "What would it feel like to draw the same prompts more slowly?"
        )
    elif dom_density == "dense" and dom_expansion == "contained":
        pattern = "dense, concentrated drawing"
        insight = (
            "You tended to fill small areas heavily rather than spreading out, which may "
            "suggest feelings that feel concentrated, pressured, or held in one place. "
            "Where might these drawings want more room?"
        )
    elif dom_expansion == "expansive":
        pattern = "expansive, wide-ranging drawing"
        insight = (
            "Your drawings consistently moved outward and spread across the space, which "
            "may suggest openness, release, or feelings that want more room. "
            "What part of this expansiveness feels most true to you?"
        )
    elif dom_smooth == "smooth" and dom_expansion != "contained":
        pattern = "smooth, flowing movement"
        insight = (
            "Your drawings had a sense of ease and openness across the session, which "
            "may reflect emotional availability or a willingness to let things move. "
            "What helped create that quality?"
        )
    else:
        pattern = f"{dom_energy} energy with {dom_smooth} movement"
        insight = (
            "The overall tone of this session was consistent across your drawings, which "
            "may reflect a steady underlying emotional state. "
            "What surprised you most about how you drew?"
        )

    insight = (
        _style_desc(
            dom_style,
            {"totalStrokes": sum(int(p["metrics"].get("totalStrokes", 0)) for p in completed_prompts)},
        )
        + " "
        + insight
    )
    plural = "prompts" if n > 1 else "prompt"
    summary = (
        f"Across {n} {plural} — {prompt_list} — "
        f"the strongest pattern was {pattern}. {insight}"
    )
    return "Session Pattern", summary
