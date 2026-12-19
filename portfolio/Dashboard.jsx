import { useState } from "react";
import {
  BarChart,
  Bar,
  Tooltip,
  XAxis,
  YAxis,
  ResponsiveContainer,
} from "recharts";
import { useData } from "./api";
const segments = [
  ["High-value late-night diners", 338, 5.08, 647.27, 15],
  ["Occasional low-spend customers", 842, 3.06, 280.62, 10.1],
  ["Frequent promo users", 620, 9.01, 421.31, 45.1],
];
function Chart({ title, values }) {
  return (
    <div className="panel">
      <h3>{title}</h3>
      {values ? (
        <ResponsiveContainer width="100%" height={220}>
          <BarChart
            layout="vertical"
            data={Object.entries(values).map(([name, value]) => ({
              name,
              value,
            }))}
          >
            <XAxis type="number" fontSize={11} />
            <YAxis type="category" dataKey="name" width={105} fontSize={11} />
            <Tooltip />
            <Bar dataKey="value" fill="#e23744" radius={[0, 6, 6, 0]} />
          </BarChart>
        </ResponsiveContainer>
      ) : (
        <p>Waiting for data</p>
      )}
    </div>
  );
}
export default function Dashboard() {
  const [ai, show] = useState(false),
    [simulate, toggle] = useState(false),
    [refresh, reload] = useState(0);
  const { data, error } = useData("insights");
  const info = useData("info").data;
  const metrics = useData("metrics?t=" + refresh);
  const live = metrics.data;
  return (
    <div className="space-y-6">
      <h2>Operations analytics</h2>
      <div className="filters">
        {["Business insights", "Responsible AI"].map((s, i) => (
          <button key={s} aria-pressed={ai === !!i} onClick={() => show(!!i)}>
            {s}
          </button>
        ))}
      </div>
      {!ai ? (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {Object.entries({
              "Cleaned orders": "11,960",
              Customers: "1,800",
              Restaurants: 240,
              "Training mean": "53.92 min",
              "ETA improvement": "58.58%",
              "ETA test RMSE": "6.11 min",
              "Injection recall": "90%",
            }).map(([k, v]) => (
              <div className="panel" key={k}>
                {k}
                <h2>{v}</h2>
              </div>
            ))}
          </div>
          <h3>Customer segments</h3>
          <div className="grid md:grid-cols-3 gap-4">
            {segments.map(([name, n, f, v, p]) => (
              <div key={name} className="panel">
                <h3>{name}</h3>
                <h2>{n}</h2>
                {f} orders on average · ₹{v} per order
                <small>{p}% promo usage</small>
              </div>
            ))}
          </div>
          {error && <p>Order aggregates unavailable. Check FastAPI.</p>}
          <div className="grid lg:grid-cols-2 gap-5">
            <Chart title="Delivery by city · min" values={data?.city} />
            <Chart title="Weather impact · min" values={data?.weather} />
            <Chart title="Monthly cancellations · %" values={data?.monthly} />
            <Chart
              title="Segment size"
              values={{ "Late night": 338, Occasional: 842, Promo: 620 }}
            />
            <Chart
              title="ETA test RMSE · min"
              values={{ Baseline: 14.7496, Lasso: 6.1099 }}
            />
            <Chart
              title="Anomalies found · of 120"
              values={{ "Z-score": 120, "Isolation Forest": 117 }}
            />
          </div>
        </>
      ) : (
        <>
          <div className="panel">
            <h3 className="accent">Review required · fairness ratio 0.710</h3>
            <p>
              Investigate differences in cancellation flags across cities. Check
              Bengaluru recall and small sample sizes before changing
              thresholds.
            </p>
            <p>
              Confirm orders from 63% risk. Route scores of 77% or higher to an
              agent.
            </p>
          </div>
          <div className="panel">
            <h3>
              {info
                ? "Models loaded · v" + info.models.eta.version
                : "Model status unavailable"}
            </h3>
            <p>
              91.68% of test ETAs were within 10 minutes. This is a historical
              accuracy measure.
            </p>
            <p>
              Support checks for prompt injection. Chat history stays in memory
              until reload. Avoid sharing personal information.
            </p>
          </div>
          <div className="filters">
            <button aria-pressed={simulate} onClick={() => toggle(!simulate)}>
              Simulate drift
            </button>
            <button onClick={() => reload(refresh + 1)}>
              Refresh API metrics
            </button>
          </div>
          <p>
            {simulate
              ? "Simulated alert · Check distance and weather inputs. Investigate PSI above 0.20."
              : "Held-out test · No significant drift detected."}
          </p>
          <div className="grid lg:grid-cols-2 gap-5">
            <Chart
              title="Selection rates · %"
              values={{
                Bengaluru: 14.86,
                Delhi: 12.44,
                Hyderabad: 13.62,
                Mumbai: 17.52,
                Pune: 15.43,
              }}
            />
            <Chart
              title="Population stability index"
              values={{
                Distance: simulate ? 4.8939 : 0.0031,
                Weather: simulate ? 0.2326 : 0.0007,
                Items: 0.0007,
                Value: 0.0017,
                Promo: 0,
              }}
            />
            {live?.latency_samples ? (
              <Chart title="Prediction latency · ms" values={live.latency_ms} />
            ) : (
              <p>
                {metrics.error
                  ? "API offline"
                  : "Run a prediction to measure API latency."}
              </p>
            )}
            {live && (
              <div className="panel">
                <h3>
                  {live.total_predictions} predictions · {live.total_errors}{" "}
                  errors
                </h3>
                Recent cancellation flag rate ·{" "}
                {live.cancel_flag_rate_last_100 == null
                  ? "No samples"
                  : (100 * live.cancel_flag_rate_last_100).toFixed(1) + "%"}
              </div>
            )}
          </div>
        </>
      )}
      <small>
        Historical figures from Parts A–E · Synthetic orders · API metrics cover
        the current server process.
      </small>
    </div>
  );
}
