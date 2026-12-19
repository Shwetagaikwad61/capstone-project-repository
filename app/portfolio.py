from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, HTTPException

router = APIRouter()


@router.get("/recommendations/{profile}")
@lru_cache(maxsize=3)
def recommendations(profile: int):
    from scripts.partC_customer_intelligence import fit_recommender, predict_rating

    if profile not in (1, 2, 3):
        raise HTTPException(404, "Unknown sample profile")
    ids = pd.read_csv("data/restaurants.csv").restaurant_id.tolist()
    fitted = fit_recommender(pd.read_csv("data/interactions.csv"), ids)
    rated = fitted[0].loc[profile].dropna().index
    scores = {i: predict_rating(profile, i, fitted) for i in ids if i not in rated}
    return sorted(scores, key=lambda i: (-round(scores[i], 6), i))[:5]


@router.get("/insights")
@lru_cache(maxsize=1)
def insights():
    orders = pd.concat([pd.read_csv(f"data/{split}.csv") for split in ("train", "test")])
    return {
        "city": orders.groupby("city").delivery_time_min.mean().round(2).to_dict(),
        "weather": orders.groupby("weather").delivery_time_min.mean().round(2).to_dict(),
        "monthly": (orders.groupby(orders.order_ts.str[:7]).cancelled.mean() * 100).round(2).to_dict(),
    }
