# Zomato Order Intelligence Platform

This capstone uses synthetic food-delivery data to study decisions across an order's lifecycle. Part A cleans and audits the data. Part B estimates delivery time and cancellation risk. Part C segments customers, detects unusual orders, and recommends restaurants. Part D routes support tickets and answers questions from a local policy collection with guardrails. Part E serves the saved models through FastAPI and evaluates quality gates, monitoring, drift, fairness, privacy, and human oversight.

## Project results

| Component | Result |
| --- | --- |
| Data cleaning | 12,400 raw rows became 11,960 valid orders after duplicate and impossible-order removal. |
| Delivery-time estimate | Test RMSE: 6.1099 minutes; 58.58% below the mean-prediction baseline. |
| Cancellation risk | Test average precision: 0.2421. At the training-selected 0.63 threshold, precision was 20.22% and recall was 45.86%. |
| Restaurant recommendation | Held-out rating RMSE: 1.0055. |
| Support guardrail | Combined injection detection reached 90% recall and 100% precision on its small development test set. |

These figures describe synthetic data and the evaluations in this repository. See the Part A–E reports for the methods, segment results, and limitations.

## How the pieces connect

```text
Synthetic data generator
        |
        v
Part A: clean, audit, and split data
        |
        +--> Part B: ETA and cancellation models --> FastAPI predictions
        |
        +--> Part C: segments, anomalies, recommendations

Help-centre policies --> retrieval index --> support answers --> guardrails

Part E: quality gates, monitoring, drift checks, fairness review,
privacy decisions, model cards, and human oversight
```
## Environment setup

The project uses Python 3.12. Run all commands from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "."
```

Install the dependencies using the command provided in Part A. 

## Reproduce Part A

Use Python 3.12. Run these commands from the project folder with your virtual environment active.

```powershell
python -m pip install -r requirements.txt
python data/generate_data.py
python -m scripts.partA_clean_and_audit
```

The generator prints `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400`. The audit prints `All cleaning checks passed. Cleaned rows: 11960` and writes `reports/partA_data_audit.md`.

## Data dictionary

### `data/orders.csv`

| Column | Meaning |
| --- | --- |
| `order_id` | Unique order identifier before duplicate rows are added. |
| `customer_id` | Joins to `customers.csv`. |
| `restaurant_id` | Joins to `restaurants.csv`. |
| `order_ts` | Order timestamp in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` format. |
| `city` | Delivery city. Raw values can contain extra spaces, inconsistent case, or the spelling `Bangalore`. |
| `items` | Number of items in the order. |
| `order_value_inr` | Order value in Indian rupees. Some raw values appear as text such as `INR 1,240`. |
| `distance_km` | Delivery distance in kilometres. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Orders already assigned to the rider. |
| `weather` | `clear`, `rain`, `heavy_rain`, or `NA` for missing weather. |
| `payment_mode` | Payment method used for the order. |
| `promo_used` | Whether a promotion was used, encoded as 0 or 1. |
| `delivery_time_min` | Actual delivery time in minutes. This is the ETA model target. |
| `cancelled` | Whether the order was cancelled, encoded as 0 or 1. This is the cancellation model target. |
| `refund_issued` | Whether a refund was issued, encoded as 0 or 1. Recorded after the order outcome. |

### Other generated files

| File | Contents |
| --- | --- |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` from 1 to 3. |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`. |
| `interactions.csv` | `user_id`, `restaurant_id`, and `rating` from 1 to 5. The rating panel uses its own user IDs. |
| `tickets.csv` | `ticket_id`, `text`, and `category` for each support ticket. |
| `help_center.json` | Fictional policy documents with `doc_id` and `text`. |
| `golden_set.json` | Evaluation questions with `question` and `expected_doc_id`. |
| `anomaly_truth.csv` | `order_id` values for orders with injected abnormal baskets. Used to score anomaly detectors in Part C. |

### Part A outputs

- `train.csv` and `test.csv` contain the cleaned orders and the `is_value_outlier` flag. They retain missing values for the modelling pipelines.
- `train_imputed.csv` and `test_imputed.csv` fill missing values using statistics calculated from the training set.
- `reports/partA_data_audit.md` contains the cleaning log, summary tables, and statistical results.
## Reproduce Part B Stage 1

After running Part A, run this from the project folder with the virtual environment active:

```powershell
python -m scripts.partB_eta
```

The script compares delivery-time models and writes `reports/partB_eta_model.md`, `experiments/experiment_log.csv`, and `models/eta_pipeline.joblib`. The final Lasso model achieved a test RMSE of 6.1099 minutes.

## Reproduce Part B Stage 2

After running Part A, run this from the project folder with the virtual environment active:

```powershell
python -m scripts.partB_cancel_risk
```

The script compares five cancellation models using stratified cross-validation, chooses a decision threshold by business cost, and writes `reports/partB_cancel_risk.md`, `models/cancel_pipeline.joblib`, and `models/cancel_threshold.json`.

## Reproduce Part B Stage 3

After running Stage 2, run this from the project folder with the virtual environment active:

```powershell
python -m scripts.partB_neural_challenger
```

The script trains the neural challenger on CPU, checks the saved weights, and compares it with XGBoost. It writes `reports/partB_neural_challenger.md` and `models/cancel_mlp.pt`.

## Reproduce Part C

After running Part A, run:

```powershell
python -m scripts.partC_customer_intelligence
```

The item-based recommender achieved a held-out rating RMSE of 1.0055.

## Reproduce Part D

From the project folder with the virtual environment active, run:

```powershell
python -m scripts.partD_triage
python -m scripts.partD_build_index
python -m scripts.partD_evaluate_retrieval
python -m scripts.partD_threshold
python -m scripts.partD_guardrail_checks
python -m scripts.partD_evaluate_answers
python -m scripts.partD_compare_human_review
```

The first run downloads the local models. The index script rebuilds `chroma_store/`. The final command uses the eight saved scores in `data/partD_human_review.csv`. Results are written to `reports/partD_support_assistant.md`.

The injection guard uses the local Qwen2.5-1.5B-Instruct Q4_K_M GGUF
model through llama-cpp-python. Its first run downloads approximately
1.12 GB into the Hugging Face cache. The model runs on the CPU without
an API key. The existing triage, answering and judging model remains
separate.

### Expected Part D results

| Script | Expected result |
| --- | --- |
| partD_triage | Zero-shot accuracy 82%, few-shot accuracy 63%. |
| partD_build_index | 18 policy documents indexed with 384-dimensional embeddings. |
| partD_evaluate_retrieval | Reranked Hit Rate@3 of 87.50% and MRR of 0.8620. |
| partD_threshold | Selected threshold 0.30 with 21/24 correct decisions. |
| partD_guardrail_checks | Combined injection precision 100% and recall 90%. |
| partD_evaluate_answers | All 16 golden questions evaluated. |
| partD_compare_human_review | Mean absolute difference of 1.75 points, with 25% within one point. |

## Reproduce Part E

Run these commands from the repository root with the virtual environment
active, after reproducing Parts A–D:

```powershell
$env:PYTHONPATH = "."
python -m mlops.monitoring
python tests/api_checks.py
python -m mlops.pipeline_gates
python -m mlops.pipeline_gates --simulate-failure
python -m scripts.partE_monitoring_check
python -m mlops.drift
python -m scripts.partE_fairness
python -m scripts.partE_oversight
```

| Check | Expected result |
| --- | --- |
| ETA monitoring reference | 91.68% of test predictions are within 10 minutes. |
| API verification | Predictions match offline results on five orders. The invalid order returns 422, and the injection is refused. |
| Release gates | The normal run exits with code 0. The deliberate failure names `numeric__items` and exits with code 1. |
| Prediction monitoring | 200 requests complete and the script records P50, P95 and P99. Latency varies by machine. |
| Drift | Original distance PSI is 0.0031. Shifted distance PSI is 4.8939, with 598 of 2,392 heavy-rain orders. |
| Fairness | The city selection ratio is 0.710 and is flagged for review. |
| Human oversight | Human review starts at 0.77. Estimated cost is INR 6,045.15 per 1,000 orders. |

### Run the API locally

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `/docs` in the local API to try the endpoints. `/health` returns
`{"status":"ok"}`. The support implementation uses local Qwen2.5-0.5B-Instruct,
all-MiniLM-L6-v2 embeddings, and a MiniLM cross-encoder. Build the Chroma index
using the Part D command before testing policy answers.

The repository includes a Dockerfile. Docker was unavailable on the verification machine, so the recorded serving alternative is local Uvicorn. The actual `/health` request returned HTTP 200; see `docs/verification_log.md`. A successful Docker build or container run has not been claimed.

### Repository layout

- `src/` contains shared preprocessing and feature engineering.
- `scripts/` reproduces analyses, evaluations and reports.
- `app/` and `guardrails/` contain the API and support assistant.
- `mlops/` contains release gates, monitoring and drift checks.
- `models/` contains the saved pipelines and thresholds.
- `reports/` and `docs/` contain evaluation results, model cards and verification evidence.

## Limitations and next steps

The dataset and policies are synthetic, so the measured results do not establish performance on real customers. Cancellation flags have limited precision, the support guard can miss attacks or select the wrong policy, and city-level flag rates differ. Before real use, the system would need broader evaluation, privacy review, monitoring on live outcomes, and human review of high-impact decisions.

## Conclusion

The repository contains a reproducible path from generated data through analysis, saved models, support functions, an API, and responsible-AI checks. The reports document both the measured results and the remaining limitations.