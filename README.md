# Used Car Features Prediction

Predict a used car's **mileage**, **engine power** and **resale price** through a FastAPI service and web dashboard, built end to end from scraped CarDekho listings.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EB5E28)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

| Prediction | Model | Endpoint | Unit |
|---|---|---|---|
| Mileage | Random Forest | `POST /predict/mileage` | kmpl |
| Engine power | Random Forest | `POST /predict/power` | bhp |
| Resale price | XGBoost | `POST /predict/price` | INR |

**Contents:** [Quick start](#quick-start) · [Highlights](#highlights) · [Architecture](#architecture) · [API reference](#api-reference) · [Local development](#local-development) · [Training](#training-pipeline) · [Limitations](#known-limitations)

---

## Quick start

No Python setup is needed. With Docker installed, run:

```bash
docker run -p 8000:8000 sumangouda/car-analytics:latest
```

Then open the interactive dashboard in your browser:

**http://localhost:8000/dashboard**

Other pages served by the same container:

- API docs (Swagger UI): http://localhost:8000/docs
- Health check: http://localhost:8000/health

The image contains only the inference service: the API, the dashboard and the trained models. Scraping and training are not part of it.

### Build the image yourself

The model files are stored with [Git LFS](https://git-lfs.com), so fetch them before building.

```bash
git lfs pull
cd deployment
docker build -t car-analytics .
docker run --rm -p 8000:8000 car-analytics
```

The Docker build uses `deployment/requirements.txt`, a slim list of pinned packages that only the API needs. The root `requirements.txt` covers the whole project, including training and scraping.

---

## Highlights

- **End-to-end workflow:** web scraping, database storage, cleaning, encoding, training, serving and containerization.
- **Consistent preprocessing:** encoding rules are saved with each model and replayed at inference.
- **Shared inference class:** `CarFeaturePredictor` serves all three models from their artifact folders.
- **Tuning and tracking:** 5-fold grid search, with parameters, metrics, plots and models logged to MLflow.
- **Validated API:** Pydantic schemas check types and most categorical values before prediction.
- **Deployable:** the API and dashboard run from a single Docker image.

---

## Architecture

```
CarDekho ──► web_scraping ──► database ──► predictions/fetch_raw_data
                                                   │
                                      process_raw_data (clean + encode)
                                                   │
                                  training + evaluation (MLflow tracking)
                                                   │
                                   deployment/artifacts/<target>/
                                      model.pkl + encoding_metadata.json
                                                   │
                         FastAPI + CarFeaturePredictor ──► JSON API / dashboard
                                                   │
                                          Docker image (deployment/)
```

**Encoding is saved with the model.** Each artifact folder holds an `encoding_metadata.json` that records how every categorical column was transformed during training. At inference time the same transformations are replayed from that file, so training and serving cannot drift apart. Supported encodings are:

- **one-hot** (with a dropped baseline category), for example Fuel, Drive Type, Turbo Charger
- **frequency**, for high-cardinality columns
- **target**, used for the price model's `brand` and `model`
- **label / ordinal**, for example Transmission (Manual = 0, Automatic = 1)

Categories the model never saw fall back to a stored default instead of raising an error. For the price model, the input `car_name` is split into `brand` (first word) and `model` (the rest) before encoding.

---

## API reference

Interactive documentation is available at `/docs` while the service is running.

Request keys must match the aliases below, including the spaces.

**`POST /predict/power`**
```json
{
  "Engine": 796,
  "No. of Cylinders": 3,
  "Transmission": "Manual",
  "Emission Norm Compliance": 4,
  "Valves Per Cylinder": 4,
  "Engine Type": "I3",
  "Fuel": "Petrol",
  "Drive Type": "FWD"
}
```
Response:

```json
{
  "status": "success",
  "predicted_power": 69.86,
  "unit": "bhp"
}
```

<details>
<summary><code>POST /predict/mileage</code> example</summary>

```json
{
  "Engine": 796,
  "Kerb Weight": 750,
  "Transmission": "Manual",
  "Power": 47,
  "No. of Cylinders": 3,
  "Registration Year": 2019,
  "Fuel": "Petrol"
}
```
Response:

```json
{
  "status": "success",
  "predicted_mileage": 24.6,
  "unit": "kmpl"
}
```

</details>

<details>
<summary><code>POST /predict/price</code> example</summary>

```json
{
  "Mileage": 21.2,
  "Engine": 1197,
  "Kerb Weight": 890,
  "Power": 82,
  "Registration Year": 2019,
  "Kms Driven": 45000,
  "Seats": 5,
  "Transmission": "Manual",
  "Drive Type": "FWD",
  "car_name": "Maruti Suzuki Swift",
  "Turbo Charger": "No",
  "Ownership": 1,
  "Fuel": "Petrol",
  "No. of Cylinders": 4
}
```

Response:

```json
{
  "status": "success",
  "predicted_price": 471164.75,
  "unit": "INR"
}
```

</details>

Allowed categories for the price model: `Transmission` is `Automatic` or `Manual`, `Drive Type` is `FWD`, `RWD` or `AWD`, `Turbo Charger` is `No`, `Yes` or `Twin`, and `Fuel` is `CNG`, `Diesel`, `LPG` or `Petrol`.

The request fields for `/predict/mileage` and `/predict/power` are listed on the `/docs` page.

---

## Local development

### Prerequisites

- Python 3.14 (the version the pinned dependencies were developed and tested with)
- `pip`
- [Git LFS](https://git-lfs.com), for the trained model files

### Install

```bash
git clone https://github.com/SumanGouda/predict-used-car-features.git
cd predict-used-car-features
git lfs install
git lfs pull

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### Start the API

The trained models are included in `deployment/artifacts/`, so you can start the API directly. Run it from inside `deployment/`, because the app imports its modules from that folder:

```bash
cd deployment
uvicorn app:app --reload
```

Then open http://127.0.0.1:8000/dashboard for the dashboard, or http://127.0.0.1:8000/docs for the API docs.

---

## Training pipeline

Datasets, the database and the feature lists are not committed, so a fresh clone needs some setup first.

```bash
pip install beautifulsoup4 splinter tqdm   # scraper and progress bar
```

1. **Scrape.** Set `city`, `target_cars` and `total_pages` in `web_scraping/main.py`, then run `python web_scraping/main.py`.
2. **Store.** Set the same `city` in `web_scraping/save_to_db.py`, then run `python web_scraping/save_to_db.py`.
3. **Choose features.** Create `predictions/data/price/features.txt` with one database column name per line.
4. **Process and train**, from the project root:

```bash
python predictions/fetch_raw_data.py
python predictions/process_raw_data.py
python -m predictions.activate_train_pipeline
```

These scripts are configured for the price model. For mileage or power, switch the imported settings in each script to the matching `_MILEAGE` or `_POWER` constants.

To browse training runs:

```bash
# PowerShell: $env:MLFLOW_ALLOW_FILE_STORE="true"
export MLFLOW_ALLOW_FILE_STORE=true
mlflow ui
```

To deploy a new model, copy its `model.pkl` and `encoding_metadata.json` into `deployment/artifacts/<target>/` and rebuild the image.

---

## Project structure

```
.
├── config/                  # Project settings
├── web_scraping/            # CarDekho scraper and database handlers
│   ├── core/cardekho_scraper.py
│   ├── utils/db_handler.py
│   ├── main.py
│   └── save_to_db.py
├── predictions/             # Data and training pipeline
│   ├── fetch_raw_data.py
│   ├── process_raw_data.py
│   ├── activate_train_pipeline.py
│   └── core/                # training, evaluation, pipeline
├── utils/                   # Cleaners, preprocessing, EDA, model helpers, MLflow registry
├── deployment/              # The API and its Docker setup
│   ├── app.py               # FastAPI routes and dashboard routes
│   ├── inference.py         # CarFeaturePredictor
│   ├── schemas.py           # Pydantic request models
│   ├── artifacts/           # mileage/, power/, price/
│   ├── templates/           # Dashboard HTML
│   ├── static/              # Dashboard CSS
│   ├── Dockerfile
│   ├── .dockerignore
│   └── requirements.txt     # API-only dependencies
├── tests/                   # pytest suites
└── requirements.txt         # Full project dependencies
```

---

## Testing

```bash
pytest
```

---

## Known limitations

- Brand and model are derived by splitting `car_name` at the first space. Some training names include variant text, so the price model's brand list contains non-brands such as `VXI` or `Diesel`. Enter names as `<Brand> <Model>`, for example `Maruti Suzuki Swift`.
- The scraper and training scripts are configured by editing the source files.
- `tests/test_train_pipeline.py` is out of date with `run_pipeline`, which now requires `exp_name`.

---

## Tech stack

| Area | Tools |
|---|---|
| Data collection and storage | Splinter, Beautiful Soup, SQLite |
| Data processing and EDA | pandas, NumPy, Matplotlib, Seaborn |
| Modelling and tracking | scikit-learn, XGBoost, MLflow |
| Serving | FastAPI, Pydantic, Jinja2, Docker |
| Testing | pytest |
