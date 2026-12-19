import { useState } from "react";
import { api } from "./api";
export default function Checkout({ shop, shops, select, city, location }) {
  const [qty, count] = useState(1),
    [coupon, apply] = useState(""),
    [result, set] = useState(null);
  const promo = Number(coupon.toUpperCase().trim() === "WISE10");
  const total = +(shop.price * qty * (1 - promo * 0.1)).toFixed(2);
  async function run(e) {
    e.preventDefault();
    const fields = Object.fromEntries(new FormData(e.target));
    const order = {
      restaurant_id: shop.id,
      city,
      order_ts: new Date(Date.now() + 19800000).toISOString().slice(0, 19),
      items: qty,
      order_value_inr: total,
      distance_km: shop.distance,
      promo_used: promo,
      ...fields,
    };
    set("busy");
    try {
      const [eta, risk] = await Promise.all(
        ["eta", "cancel-risk"].map((p) => api("predict/" + p, order)),
      );
      set({ ...eta, ...risk });
    } catch {
      set("error");
    }
  }
  return (
    <>
      <h2>Smart checkout</h2>
      <form
        className="grid md:grid-cols-2 gap-6 items-start"
        onSubmit={run}
        onChange={() => set(null)}
      >
        <fieldset disabled={result === "busy"} className="panel grid gap-4">
          <img
            className="w-full h-44 object-cover rounded-xl"
            src={"/" + shop.category + ".jpg"}
            alt={shop.dish}
          />
          <label>
            Restaurant
            <select
              value={shop.id}
              onChange={(e) =>
                select(shops.find((s) => s.id === +e.target.value))
              }
            >
              {shops.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          </label>
          <p>
            {shop.cuisine} · ★ {shop.rating} · {shop.distance} km
          </p>
          <div>Delivery location {location}</div>
          <label>
            {shop.dish} · ₹{shop.price} each
            <select value={qty} onChange={(e) => count(+e.target.value)}>
              {Array.from({ length: 10 }, (_, i) => (
                <option key={i} value={i + 1}>
                  {i + 1} × serving
                </option>
              ))}
            </select>
          </label>
          <label>
            Weather
            <select name="weather">
              <option value="clear">Clear</option>
              <option value="rain">Rain</option>
              <option value="heavy_rain">Heavy rain</option>
            </select>
          </label>
          <label>
            Payment method
            <select name="payment_mode">
              {["upi", "card", "cod", "wallet"].map((k) => (
                <option key={k} value={k}>
                  {k.toUpperCase()}
                </option>
              ))}
            </select>
          </label>
          <label>
            Apply coupon
            <input
              value={coupon}
              onChange={(e) => apply(e.target.value)}
              placeholder="Try WISE10"
            />
            {coupon && (promo ? "10% applied" : "Invalid code")}
          </label>
        </fieldset>
        <div className="panel space-y-5" aria-live="polite">
          <h3>Delivery prediction</h3>
          <p>
            {qty} × {shop.dish} · {city}
          </p>
          <h3>Order total · ₹{total}</h3>
          {result?.eta_minutes != null && (
            <>
              <h2>{result.eta_minutes.toFixed(1)} minutes</h2>
              <p>
                Cancellation risk ·{" "}
                {(100 * result.cancel_probability).toFixed(1)}%
              </p>
              <progress
                className="w-full accent-red-500"
                value={result.cancel_probability}
                max="1"
              />
              <div style={{ color: result.flag ? "#ba2432" : "#267e3e" }}>
                {result.cancel_probability >= 0.77
                  ? "Request human review"
                  : result.flag
                    ? "Confirm before dispatch"
                    : "No confirmation required"}
              </div>
            </>
          )}
          {result === "error" && (
            <p>Prediction unavailable. Check FastAPI and retry.</p>
          )}
          <button className="primary" disabled={result === "busy"}>
            {result === "busy" ? "Predicting…" : "Predict delivery"}
          </button>
          <small>
            Lasso ETA · XGBoost cancellation risk{" "}
            {result?.model_version && "· v" + result.model_version}
          </small>
        </div>
      </form>
    </>
  );
}
