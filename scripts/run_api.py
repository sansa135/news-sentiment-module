"""Start the FastAPI service:  python scripts/run_api.py   (docs at http://127.0.0.1:8001/docs)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run("news_nlp.api:app", host="127.0.0.1", port=8001, reload=False)
