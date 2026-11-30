"""FastAPI gateway exposing the agents as REST endpoints."""
import json, shutil, uuid
from pathlib import Path
from typing import Any, Dict, List
import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from ..agents.features import prepare
from ..core.orchestrator import Orchestrator

app = FastAPI(title="Multi-Agent Autonomous AI Data Scientist", version="1.0")
DATA, ART = Path("uploads"), Path("artifacts")
DATA.mkdir(exist_ok=True)
JOBS: Dict[str, Dict[str, Any]] = {}


class RunRequest(BaseModel):
    dataset_id: str
    target: str
    recipes: List[dict] = []


class ChatRequest(BaseModel):
    job_id: str
    question: str


class PredictRequest(BaseModel):
    records: List[Dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok", "jobs": len(JOBS)}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.endswith((".csv", ".xlsx", ".json")):
        raise HTTPException(415, "only CSV, XLSX or JSON files are accepted")
    dataset_id = uuid.uuid4().hex[:10]
    path = DATA / f"{dataset_id}_{file.filename}"
    with path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"dataset_id": dataset_id, "path": str(path)}


def _run(job_id: str, req: RunRequest):
    path = next(DATA.glob(f"{req.dataset_id}_*"))
    orch = Orchestrator()
    JOBS[job_id]["orchestrator"] = orch
    try:
        ctx = orch.run(str(path), req.target, recipes=req.recipes,
                       artifacts=str(ART / job_id))
        JOBS[job_id].update(status="DONE", best=ctx["best_name"],
                            report=ctx["report"]["report_path"])
    except Exception as exc:
        JOBS[job_id].update(status="FAILED",
                            error=getattr(exc, "user_message", str(exc)))


@app.post("/pipeline/run")
def run_pipeline(req: RunRequest, bg: BackgroundTasks):
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"status": "RUNNING"}
    bg.add_task(_run, job_id, req)
    return {"job_id": job_id, "status": "RUNNING"}


@app.get("/pipeline/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id) or {}
    return {k: v for k, v in job.items() if k != "orchestrator"} or \
        {"status": "UNKNOWN"}


@app.post("/chat")
def chat(req: ChatRequest):
    job = JOBS.get(req.job_id)
    if not job or job["status"] != "DONE":
        raise HTTPException(409, "pipeline not finished for this job")
    return job["orchestrator"].ask(req.question)


@app.post("/predict")
def predict(req: PredictRequest, job_id: str):
    reg = ART / job_id / "registry"
    version = (reg / "latest.txt").read_text()
    model = joblib.load(reg / f"model_{version}.joblib")
    meta = json.loads((reg / f"model_{version}.json").read_text())
    X = prepare(pd.DataFrame(req.records), meta)
    for col in meta["features"]:
        if col not in X:
            X[col] = None                       # imputer fills missing fields
    X = X[meta["features"]]
    preds = model.predict(X).tolist()
    classes = meta.get("label_classes")
    if classes:                                 # decode 0..k-1 back to labels
        preds = [classes[int(p)] for p in preds]
    out = {"model": meta["model"], "version": version, "predictions": preds}
    if hasattr(model, "predict_proba"):
        out["probabilities"] = model.predict_proba(X)[:, 1].round(4).tolist()
    return out
