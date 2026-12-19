const paths = {
  GET: /^(insights|metrics|info|recommendations\/[123])$/,
  POST: /^(predict\/(eta|cancel-risk)|support\/ask)$/,
};

module.exports = async function handler(req, res) {
  const route = req.query.route;
  if (typeof route !== "string" || !paths[req.method]?.test(route)) {
    return res.status(404).end();
  }
  const origin = process.env.ORDERWISE_API_ORIGIN;
  if (!origin?.startsWith("https://")) {
    return res.status(503).json({ detail: "Set ORDERWISE_API_ORIGIN" });
  }
  res.setHeader("Cache-Control", "no-store");
  try {
    const upstream = await fetch(new URL("/" + route, origin), {
      method: req.method,
      headers: { "Content-Type": "application/json" },
      body: req.method === "POST" ? JSON.stringify(req.body) : undefined,
      redirect: "error",
    });
    return res.status(upstream.status).json(await upstream.json());
  } catch {
    return res.status(502).json({ detail: "Service unavailable" });
  }
};
