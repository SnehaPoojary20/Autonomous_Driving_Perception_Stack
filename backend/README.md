# Backend

FastAPI service for the perception pipeline. Setup, API and usage are documented in the
[project README](../README.md).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
pytest -v
```
