from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from .speech_score import score_speech

app = FastAPI(title="Speech Analysis Service")

class TranscriptIn(BaseModel):
    transcript: str

    @field_validator("transcript")
    @classmethod
    def _len_guard(cls, v: str):
        v = v.strip()
        if len(v) < 10:
            raise ValueError("transcript too short")
        if len(v) > 5000:
            raise ValueError("transcript too long")
        return v

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.post("/score-speech")
def score_endpoint(body: TranscriptIn):
    try:
        return score_speech(body.transcript)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
