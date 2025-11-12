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
  "pause_frequency_per_min": number,
  "filler_ratio": number,
  "coherence_0_1": number,
  "clarity_0_1": number,
  "repetition_0_1": number
}
Rules:
- Estimate sensibly if unsure; do not add extra keys.
- JSON ONLY. No prose.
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
    good = 0.4*t["clarity_0_1"] + 0.4*t["coherence_0_1"]
    bad  = 0.2*min(1.0, t["filler_ratio"]*3) + 0.2*min(1.0, t["repetition_0_1"])
    raw  = good - bad
    base_score = max(0.0, min(1.0, 0.5 + 0.5*raw))
    
    # Invert: higher = higher risk
    risk_score = 1.0 - base_score
    return round(risk_score, 3)

def score_speech(transcript: str) -> dict:
    tags = tag_transcript(transcript)
    score = score_from_tags(tags)
    return {
        "tags": tags,
        "speech_score_0_1": round(score, 3),
        "model_version": "speech-v1"
    }
