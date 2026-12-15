"""
Mark Emotional Response Layer.
Determines conversational emotional tone based on user input and LLM response,
and guides Kokoro-82M speech synthesis through:
- Natural sentence segmentation
- Emotionally attuned punctuation & cadence
- Calibrated speaking-speed adjustments
- Expressive pause timing between phrases
"""

from dataclasses import dataclass
import re
from typing import Dict, Optional


class EmotionStyle:
    NEUTRAL = "neutral"
    WARM_FRIENDLY = "warm_friendly"
    REASSURING = "reassuring"
    EXCITED = "excited"
    CURIOUS = "curious"
    CALM_SERIOUS = "calm_serious"
    EMPATHETIC = "empathetic"


@dataclass(frozen=True)
class EmotionProfile:
    style: str
    speed: float
    inter_chunk_pause: float
    description: str


EMOTION_PROFILES: Dict[str, EmotionProfile] = {
    EmotionStyle.NEUTRAL: EmotionProfile(
        style=EmotionStyle.NEUTRAL,
        speed=1.25,
        inter_chunk_pause=0.020,
        description="Balanced, articulate, composed conversational delivery.",
    ),
    EmotionStyle.WARM_FRIENDLY: EmotionProfile(
        style=EmotionStyle.WARM_FRIENDLY,
        speed=1.25,
        inter_chunk_pause=0.020,
        description="Warm, approachable, friendly conversational tone.",
    ),
    EmotionStyle.REASSURING: EmotionProfile(
        style=EmotionStyle.REASSURING,
        speed=1.18,
        inter_chunk_pause=0.035,
        description="Calm, supportive, deliberate pace with soothing cadence.",
    ),
    EmotionStyle.EXCITED: EmotionProfile(
        style=EmotionStyle.EXCITED,
        speed=1.35,
        inter_chunk_pause=0.012,
        description="Dynamic, crisp, energetic pace with bright inflection.",
    ),
    EmotionStyle.CURIOUS: EmotionProfile(
        style=EmotionStyle.CURIOUS,
        speed=1.28,
        inter_chunk_pause=0.020,
        description="Engaged, inquisitive rhythm with rising question cadence.",
    ),
    EmotionStyle.CALM_SERIOUS: EmotionProfile(
        style=EmotionStyle.CALM_SERIOUS,
        speed=1.22,
        inter_chunk_pause=0.030,
        description="Composed, authoritative, measured technical explanation.",
    ),
    EmotionStyle.EMPATHETIC: EmotionProfile(
        style=EmotionStyle.EMPATHETIC,
        speed=1.15,
        inter_chunk_pause=0.040,
        description="Gentle, caring, empathetic delivery with thoughtful pauses.",
    ),
}


# Lexical patterns for emotion intent classification
_EXCITED_PATTERNS = [
    r"\b(?:finally|completed|finished|promoted|passed|won|succeeded|did it|awesome|fantastic|hooray|hurray|celebrate|milestone|breakthrough)\b",
    r"\b(?:great|good|huge|amazing|wonderful|thrilling)\s+(?:news|achievement|job|result|success)\b",
    r"\b(?:so excited|so happy|over the moon|thrilled|cannot believe it)\b",
]

_REASSURING_PATTERNS = [
    r"\b(?:worried|nervous|anxious|scared|stress|stressed|stressful|panic|overwhelmed|afraid)\b",
    r"\b(?:exam|test|interview|deadline|presentation)\s+(?:tomorrow|soon|coming up|today)\b",
    r"\b(?:can(?:not|'t) do this|not ready|impostor|doubt myself)\b",
]

_EMPATHETIC_PATTERNS = [
    r"\b(?:sad|depressed|heartbroken|crying|grief|grieving|hurts|painful|lost my|passed away|died|broken)\b",
    r"\b(?:failed|rejected|fired|let go|bad day|terrible day|awful day|struggling)\b",
    r"\b(?:feel down|feeling down|lonely|hopeless)\b",
]

_CURIOUS_PATTERNS = [
    r"\b(?:wonder why|i wonder|what if|fascinating|intriguing|curious about|curious to know|how come|is it possible that)\b",
    r"\b(?:could it be|have you ever wondered|what would happen if|why does|why do|why is it that)\b",
]

_CALM_SERIOUS_PATTERNS = [
    r"\b(?:what is a|what are|explain|how does|define|difference between)\b.*\b(?:algorithm|tree|graph|search|sort|complexity|system|architecture|network|compiler|database|model|theorem|proof|protocol|concurrency|memory|structure|pointer)\b",
    r"\b(?:binary search|quicksort|mergesort|linked list|hash map|red black|depth first|breadth first|dynamic programming)\b",
    r"\b(?:technical|mathematical|scientific|computational|analytical|formal)\b",
]

_WARM_FRIENDLY_PATTERNS = [
    r"\b(?:good morning|good evening|good afternoon|good day|how are you|how is it going|nice to see you)\b",
    r"\b(?:thank you|thanks a lot|thanks mark|appreciate it|grateful)\b",
    r"\b(?:hello mark|hi mark|hey mark)\b",
]


def detect_emotion_style(user_text: str, response_text: str = "") -> str:
    """
    Determines the appropriate conversational emotional tone based on user prompt and generated response.
    Returns one of EmotionStyle constants.
    """
    u_clean = (user_text or "").lower().strip()
    r_clean = (response_text or "").lower().strip()

    # 1. Empathetic check (high priority to comfort user in distress)
    for pat in _EMPATHETIC_PATTERNS:
        if re.search(pat, u_clean):
            return EmotionStyle.EMPATHETIC

    # 2. Reassuring check (stress, anxiety, upcoming tests)
    for pat in _REASSURING_PATTERNS:
        if re.search(pat, u_clean):
            return EmotionStyle.REASSURING

    # 3. Excited check (celebration, accomplishments, victories)
    for pat in _EXCITED_PATTERNS:
        if re.search(pat, u_clean):
            return EmotionStyle.EXCITED

    # 4. Curious check (thought-provoking wonder)
    for pat in _CURIOUS_PATTERNS:
        if re.search(pat, u_clean):
            return EmotionStyle.CURIOUS

    # 5. Technical / Calm Serious check (algorithms, data structures, deep concepts)
    for pat in _CALM_SERIOUS_PATTERNS:
        if re.search(pat, u_clean):
            return EmotionStyle.CALM_SERIOUS

    # 6. Response-based reinforcement (check opening phrase of generated reply)
    if any(r_clean.startswith(p) for p in ["oh, that's fantastic", "that's amazing", "congratulations", "what wonderful news"]):
        return EmotionStyle.EXCITED
    if any(r_clean.startswith(p) for p in ["hey, don't worry", "don't worry", "take a deep breath", "it's going to be okay"]):
        return EmotionStyle.REASSURING
    if any(r_clean.startswith(p) for p in ["i'm so sorry", "i am deeply sorry", "i'm here for you", "that must be really tough"]):
        return EmotionStyle.EMPATHETIC
    if any(r_clean.startswith(p) for p in ["okay, so here's the interesting part", "the interesting thing is", "let's break down how this works"]):
        return EmotionStyle.CALM_SERIOUS

    # 7. Warm / Friendly check (pleasantries, greetings, gratitude)
    for pat in _WARM_FRIENDLY_PATTERNS:
        if re.search(pat, u_clean):
            return EmotionStyle.WARM_FRIENDLY

    return EmotionStyle.NEUTRAL


def get_emotion_profile(style: Optional[str] = None) -> EmotionProfile:
    """Returns the EmotionProfile for the given style, defaulting to NEUTRAL."""
    if not style:
        return EMOTION_PROFILES[EmotionStyle.NEUTRAL]
    clean_style = style.lower().strip()
    return EMOTION_PROFILES.get(clean_style, EMOTION_PROFILES[EmotionStyle.NEUTRAL])


def shape_text_for_emotion(text: str, style: str) -> str:
    """
    Fine-tunes punctuation, cadence, and pause markers for Kokoro-82M phonemization
    matching the target emotional style without modifying factual content.
    """
    if not text:
        return ""

    s = text.strip()

    if style == EmotionStyle.EXCITED:
        # Give introductory enthusiastic statements clean exclamation points for rising pitch
        s = re.sub(r"^(Oh,\s*that(?:'s|\s+is)\s+fantastic|Congratulations|That(?:'s|\s+is)\s+amazing|You did it)\.", r"\1!", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(fantastic|wonderful|amazing|awesome|brilliant)\.", r"\1!", s, flags=re.IGNORECASE)

    elif style in (EmotionStyle.REASSURING, EmotionStyle.EMPATHETIC):
        # Soften abrupt periods into commas for gentle, connected phrasing
        s = re.sub(r"^(Hey|Don't worry|It's okay)\.\s*", r"\1, ", s, flags=re.IGNORECASE)
        # Ensure 'one step at a time' has a calm, deliberate pause before it
        s = re.sub(r"(\w+)\s+(one step at a time)", r"\1, \2", s, flags=re.IGNORECASE)

    elif style == EmotionStyle.CALM_SERIOUS:
        # Replace hyperactive exclamation points with calm, measured periods
        s = re.sub(r"!+", ".", s)

    elif style == EmotionStyle.CURIOUS:
        # Ensure inquisitive cadence
        if not s.endswith("?") and re.search(r"\b(?:why|how|what if|wonder)\b", s, re.IGNORECASE):
            # If rhetorical question ended in period, retain thoughtful cadence
            pass

    # Normalize excessive spaces and clean up spaces before punctuation
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
