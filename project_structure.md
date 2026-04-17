
# Project files & where to place them (Heart Disease Prediction)

**Download the dataset:** `heart.csv` (placed in `ml/data/heart.csv`)

Files / folders you should create inside your project folder `Heart-Disease-Prediction/`:

```
Heart-Disease-Prediction/
├─ ml/
│  ├─ data/
│  │  └─ heart.csv          # <- place the downloaded CSV here (this file)
│  ├─ train.py              # training script (creates model.joblib)
│  └─ utils.py              # helper functions (optional)
├─ api/
│  ├─ app.py                # FastAPI server (loads model.joblib and exposes /predict)
│  ├─ schemas.py            # request/response pydantic models
│  ├─ model.joblib          # saved model produced by train.py (after you run training)
│  └─ requirements.txt      # pip packages for API
├─ web/
│  ├─ package.json
│  ├─ src/
│  │  ├─ main.jsx
│  │  ├─ App.jsx
│  │  └─ components/
│  └─ vite.config.js
├─ docker-compose.yml       # optional: run api + web together
├─ README.md
└─ venv/                    # optional: virtual environment folder (if you create one)
```

## Quick note — what to do next (after downloading this CSV)
1. Put `heart.csv` into `ml/data/heart.csv` (create folders if not present).  
2. Create a Python virtual environment in the project root (`python -m venv venv`) and activate it.  
3. Install ML & API packages (pip install pandas scikit-learn joblib fastapi uvicorn jupyterlab).  
4. Copy `train.py` (we will provide this when you ask) into `ml/` and run it to generate `api/model.joblib`.  
5. Copy `api/app.py` and `api/schemas.py` into `api/`. Run API with `uvicorn app:app --reload`.  
6. Optionally run the React frontend in `web/` and point it to `http://localhost:8000` (the API).

**This `heart.csv` is synthetic sample data** created for practice and demo purposes (it looks realistic and works for learning). Do not use it for medical decisions.
