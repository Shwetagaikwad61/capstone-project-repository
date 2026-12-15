# Zomato Order Intelligence Platform

This capstone uses synthetic food-delivery data. Part A cleans the raw orders, creates repeatable training and test splits, and audits delivery times and cancellations.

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