import json, time, warnings; warnings.filterwarnings("ignore")
from fastapi.testclient import TestClient
from aids.api.main import app
from run_demo import RECIPES
client = TestClient(app)
out = {}
out["health"] = client.get("/health").json()
with open("titanic.csv", "rb") as f:
    r = client.post("/upload", files={"file": ("titanic.csv", f, "text/csv")})
out["upload"] = r.json()
bad = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
out["upload_bad"] = [bad.status_code, bad.json()]
r = client.post("/pipeline/run", json={"dataset_id": out["upload"]["dataset_id"], "target": "Survived", "recipes": RECIPES})
out["run"] = r.json(); job = out["run"]["job_id"]
out["status"] = client.get(f"/pipeline/{job}").json()
out["chat"] = client.post("/chat", json={"job_id": job, "question": "What is the survived rate by sex?"}).json()
recs = [{"Pclass": 1, "Name": "Smith, Mrs. Anna", "Sex": "female", "Age": 34, "SibSp": 1, "Parch": 0, "Ticket": "PC 1", "Fare": 80.0, "Cabin": "C85", "Embarked": "C"},
        {"Pclass": 3, "Name": "Kumar, Mr. Ravi", "Sex": "male", "Age": 22, "SibSp": 0, "Parch": 0, "Ticket": "A/5 2", "Fare": 7.25, "Cabin": None, "Embarked": "S"}]
t = time.perf_counter(); r = client.post(f"/predict?job_id={job}", json={"records": recs}); out["predict_ms"] = (time.perf_counter() - t) * 1000
out["predict"] = r.json()
print(json.dumps(out, indent=1))
json.dump(out, open("api_results.json", "w"), indent=1)
