import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are a careful speech analyst. Extract objective tags from the transcript.
Return STRICT JSON with this schema:
{
  "speech_rate_wpm": number,
  "filler_ratio": number,
  "coherence_0_1": number,
  "clarity_0_1": number,
  "repetition_0_1": number
}
Rules:
- Estimate sensibly if unsure; do not add extra keys.
- JSON ONLY. No prose.
- Note: speech_rate_wpm will be overwritten by the caller using a known word count and duration, but you must still return a sensible placeholder value.
"""

def tag_transcript(transcript: str) -> dict:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript}
        ],
    )
    return json.loads(resp.choices[0].message.content)

def score_from_tags(t: dict) -> float:
    # Transparent v1 scoring (inverted: higher = higher risk)
    good = 0.4 * t["clarity_0_1"] + 0.4 * t["coherence_0_1"]
    bad  = 0.2 * min(1.0, t["filler_ratio"] * 3) + 0.2 * min(1.0, t["repetition_0_1"])
    raw  = good - bad
    base_score = max(0.0, min(1.0, 0.5 + 0.5 * raw))

    # Invert: higher = higher risk
    risk_score = 1.0 - base_score
    return round(risk_score, 3)

def compute_speech_rate_wpm(word_count: int, duration_sec: float = 30.0) -> float:
    """
    Compute speech rate in words per minute from a known word count and duration.
    For a fixed 30-second clip, this is simply word_count * 2.
    """
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive")
    wpm = word_count * (60.0 / duration_sec)
    return round(wpm, 1)

def score_speech(transcript: str, word_count: int) -> dict:
    """
    Main entry point:
    - Uses LLM to tag transcript.
    - Overwrites speech_rate_wpm using deterministic word_count-based calculation.
    - Returns tags + risk score.
    """
    tags = tag_transcript(transcript)

    # Override model's guess with deterministic calculation:
    tags["speech_rate_wpm"] = compute_speech_rate_wpm(word_count)

    score = score_from_tags(tags)
    return {
        "tags": tags,
        "speech_score_0_1": round(score, 3),
        "model_version": "speech-v1.1"
    }
