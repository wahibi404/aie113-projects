# Raqib: Fraud Detection Service

[![Raqib CI](https://github.com/wahibi404/aie113-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/wahibi404/aie113-projects/actions/workflows/ci.yml)

An API that scores card transactions for fraud and returns the three inputs that most affected each score. Group project for *Software Engineering Practices for AI Systems* at SDAIA Academy.

[شرح المشروع بالعربية](PROJECT.ar.md) · [Project journal](JOURNAL.md)

## Results

The data has 284,807 real, anonymised card transactions, of which 492 are fraud. It is split by time (60% training, 20% validation, 20% test), so the model never trains on later transactions.

| Test set metric | Value |
|---|---|
| Precision | 83.6% (56 of 67 alerts were fraud) |
| Recall | 74.7% (56 of 75 frauds were caught) |
| Alert threshold | 0.4, chosen on the validation set |

## How it works

1. `scripts/train.py` trains a scikit-learn `HistGradientBoostingClassifier`, picks the threshold, and saves the model.
2. `raqib/service.py` scores a transaction. It then replaces each input with its typical value to see how much the score drops.
3. `raqib/api.py` serves the result through FastAPI and rejects invalid input with a 422 error.

| Endpoint | Purpose |
|---|---|
| `POST /score` | Fraud score, decision, and top three reasons |
| `GET /health` | The API is running |
| `GET /ready` | The model is loaded |
| `GET /docs` | Interactive documentation |

Decisions are `allow`, `review` (from 0.4), and `block` (from 0.9). `block` means urgent human review. The service does not stop any card.

## Run it

With Docker. The build downloads the data and trains the model, so it needs internet access:

```bash
docker compose up --build
```

Then open http://127.0.0.1:8000/docs. The `payment` object in [`tests/golden.json`](tests/golden.json) is a complete example request.

<details>
<summary>Without Docker (Python 3.11, macOS or Linux)</summary>

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-service.txt
mkdir -p tracks/fraud/data
curl -L https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv -o tracks/fraud/data/creditcard.csv
OMP_NUM_THREADS=1 python scripts/train.py
OMP_NUM_THREADS=1 python -m pytest -q
uvicorn raqib.api:app
```

</details>

## Tests and CI

GitHub Actions trains the model, runs the linter and tests, builds the Docker image, and sends a real request to the running container. The tests compare 5,000 scores with saved reference values. A separate workflow scans the repository history for secrets.

## Limitations

- The data is from 2013 and is used here for learning, not for real banking decisions.
- The meaning of inputs `V1` to `V28` is hidden, so the reasons cannot be put in business terms.
- The reasons show how the score reacts to one input at a time. They do not prove cause.

## Credits

The dataset choice, model settings, and starting notebook come from the [course repository](https://github.com/snow10100/aie113-projects). The original course instructions are in [COURSE.md](COURSE.md).
