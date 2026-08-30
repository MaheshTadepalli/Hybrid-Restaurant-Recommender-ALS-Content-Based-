from __future__ import annotations

import os
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse


ARTIFACTS_DIR = Path(os.environ.get("RECOMMENDER_ARTIFACTS_DIR", "artifacts"))
app = FastAPI(title="Hybrid Restaurant Recommender")


def _load_model():
    model_path = ARTIFACTS_DIR / "model.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"No trained model at {model_path}. Run scripts/train_evaluate.py first.")
    return joblib.load(model_path)["model"]


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """
    <!doctype html>
    <html>
      <head>
        <title>Hybrid Restaurant Recommender</title>
        <style>
          body { font-family: Inter, system-ui, sans-serif; margin: 32px; background: #fafafa; color: #1f2933; }
          main { max-width: 1180px; margin: auto; }
          form { display: flex; gap: 8px; margin: 18px 0; }
          input, button { font-size: 16px; padding: 10px 12px; border-radius: 6px; border: 1px solid #c9d1d9; }
          button { background: #166534; color: white; border-color: #166534; cursor: pointer; }
          table { border-collapse: collapse; width: 100%; background: white; }
          th, td { border-bottom: 1px solid #e5e7eb; padding: 9px; text-align: left; vertical-align: top; }
          th { background: #f0f4f1; }
          .score { font-variant-numeric: tabular-nums; }
        </style>
      </head>
      <body>
        <main>
          <h1>Hybrid Restaurant Recommender</h1>
          <form onsubmit="loadRecs(event)">
            <input id="userId" placeholder="Yelp user_id" size="40" required />
            <button>Show Top 10</button>
          </form>
          <div id="status"></div>
          <table id="table" hidden>
            <thead><tr><th>Rank</th><th>Restaurant</th><th>Hybrid</th><th>ALS</th><th>Content</th><th>Why</th></tr></thead>
            <tbody></tbody>
          </table>
        </main>
        <script>
          async function loadRecs(event) {
            event.preventDefault();
            const user = document.getElementById('userId').value;
            const status = document.getElementById('status');
            const table = document.getElementById('table');
            status.textContent = 'Loading...';
            table.hidden = true;
            const res = await fetch(`/recommend/${encodeURIComponent(user)}?k=10`);
            if (!res.ok) { status.textContent = await res.text(); return; }
            const data = await res.json();
            const tbody = table.querySelector('tbody');
            tbody.innerHTML = data.recommendations.map(r => `
              <tr>
                <td>${r.rank}</td>
                <td><strong>${r.name}</strong><br>${r.city}, ${r.state}<br>${r.categories}</td>
                <td class="score">${r.score.toFixed(4)}</td>
                <td class="score">${r.als_score.toFixed(4)}</td>
                <td class="score">${r.content_score.toFixed(4)}</td>
                <td>${r.explanation}</td>
              </tr>`).join('');
            status.textContent = `${data.method} recommendations for ${data.user_id}`;
            table.hidden = false;
          }
        </script>
      </body>
    </html>
    """


@app.get("/recommend/{user_id}")
def recommend(user_id: str, k: int = Query(default=10, ge=1, le=50), method: str = Query(default="hybrid")) -> dict:
    model = _load_model()
    recs = model.recommend(user_id, k=k, method=method)
    return {"user_id": user_id, "method": method, "recommendations": recs.to_dict(orient="records")}
