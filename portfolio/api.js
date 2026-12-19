import { useEffect, useState } from "react";
export async function api(path, body) {
  const res = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!res.ok) throw Error("Request failed");
  return res.json();
}
export function useData(path) {
  const [result, set] = useState({});
  useEffect(() => {
    let current = true;
    if (path)
      api(path)
        .then((data) => current && set({ path, data }))
        .catch(() => current && set({ path, error: true }));
    return () => {
      current = false;
    };
  }, [path]);
  return result.path === path ? result : {};
}
