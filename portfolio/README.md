# OrderWise

Open the repository root in VS Code. The original HTML demo remains at http://127.0.0.1:8000/demo. The React app lives in this directory.

## Start the demo

Use two PowerShell terminals from the repository root. The first uses the project's Python virtual environment. For a new checkout follow the root README to install dependencies, prepare the trained pipelines and build the policy index. Policy retrieval and answer generation require the Part D model files and chroma_store.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

In the second terminal use Node 22.16 or compatible. The first line selects the temporary Node installation on this machine when present. Skip it with a system Node installation.

```powershell
if (Test-Path "$env:TEMP\orderwise-tools\node-v22.16.0-win-x64\node.exe") {
    $env:Path = "$env:TEMP\orderwise-tools\node-v22.16.0-win-x64;$env:Path"
}
Set-Location portfolio
npm.cmd ci
npm.cmd run dev
```

Open http://127.0.0.1:5173. Select a dish, save a favourite, open the restaurant and try WISE10. Change the weather and compare predictions. The profile icon switches among three sample customers. Open Analytics after predicting to see latency under Responsible AI. The first policy question can take longer while local models load.

## Editing and testing

- Edit navigation and discovery in main.jsx, checkout in Checkout.jsx, support in Chat.jsx, analytics in Dashboard.jsx and layout in style.css.
- restaurants.csv is a snapshot of data/restaurants.csv. Refresh with `Copy-Item data/restaurants.csv portfolio/restaurants.csv` from the repo root. Names, one-item menus, prices, distance, listing ETA and coupon are illustrative. City feeds prediction. All cities share the catalogue because the dataset has no restaurant city.
- Checkout uses India time. No orders or payments are submitted. Favourites use local storage. The conversation lasts until reload and each question goes independently to FastAPI. Browser masking covers email addresses and long digit sequences. The backend also applies existing guardrails.
- Report KPIs, segments, fairness, drift and model evaluation are snapshots from Parts A–E. Orders and live process statistics come from the API.
- From the repo root run `.\.venv\Scripts\python.exe -m unittest tests.test_portfolio` and `.\.venv\Scripts\python.exe -m tests.api_checks`. Run `npm.cmd run build` inside portfolio for production.

## Hosting

Use portfolio as the Vercel project root with the Vite preset and dist output. Host FastAPI separately with the trained models, data, policies and index available. Set the server-side environment variable ORDERWISE_API_ORIGIN to that service's HTTPS origin. The function in api routes only the demo endpoints. Vite uses its local proxy in development. Test support on the host because model cold starts may exceed the hosting timeout. Protect the operations and inference endpoints before sharing beyond a private demo.

## Photography

- [hero](https://images.unsplash.com/photo-1504674900247-0877df9cc836)
- [Biryani](https://images.unsplash.com/photo-1563379091339-03b21ab4a4f8)
- [Pizza](https://images.unsplash.com/photo-1513104890138-7c749659a591)
- [Burgers](https://images.unsplash.com/photo-1568901346375-23c9450c58cd)
- [Dosa](https://images.unsplash.com/photo-1668236543090-82eba5ee5976)
- [Momos](https://images.unsplash.com/photo-1534422298391-e4f8c172dddb)
- [Chinese](https://images.unsplash.com/photo-1585032226651-759b368d7246)
- [Thali](https://images.unsplash.com/photo-1546833999-b9f581a1996d)
- [Desserts](https://images.unsplash.com/photo-1551024601-bec78aea704b)
