from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from .speech_score import score_speech

app = FastAPI(title="Speech Analysis Service")

class TranscriptIn(BaseModel):
    transcript: str
    word_count: int

    @field_validator("transcript")
    @classmethod
    def _len_guard(cls, v: str):
        v = v.strip()
        if len(v) < 10:
            raise ValueError("transcript too short")
        if len(v) > 5000:
            raise ValueError("transcript too long")
        return v
    
    @field_validator("word_count")
    @classmethod
    def _word_count_guard(cls, v: int):
        if v <= 0:
            raise ValueError("word_count must be > 0")
        if v > 2000:
            raise ValueError("word_count too large for 30s clip")
        return v


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/score-speech")
def score_endpoint(body: TranscriptIn):
    try:
        return score_speech(
            transcript=body.transcript,
            word_count=body.word_count
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
