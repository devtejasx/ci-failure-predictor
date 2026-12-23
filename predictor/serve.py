"""HTTP API: uvicorn predictor.serve:app"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import predict as P

app = FastAPI(title="CI failure predictor")


class Failure(BaseModel):
    log: str = Field(min_length=1, max_length=5_000_000)
    job: str = Field("", max_length=500)
    step: str | None = Field(None, max_length=500)
    repo: str = Field("", max_length=200, description="owner/name; lets the model use past reruns of this job")
    seconds: float = Field(0, ge=0)


@app.get("/health")
def health():
    b = P.load()
    return dict(status="ok", model=b["name"], trained=b["trained"], provisional=b["provisional"])


@app.post("/predict")
def predict(f: Failure):
    return P.predict(f.log, f.job, f.step, f.seconds, f.repo)
