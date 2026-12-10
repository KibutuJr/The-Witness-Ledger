# The Witness Ledger — Interactive Research Dashboard

This is the presentation dashboard for the completed G0→G1→G2 research findings. It is a dependency-free, self-contained HTML page: metrics and chart data are embedded, so no CDN, npm install, API key or backend is needed.

## Run locally

From the `The_Witness_Ledger` project root:

```powershell
python -m http.server 8000
```

Open `http://localhost:8000/` (the project-root `index.html`) or `http://localhost:8000/dashboard/`.

## Deploy to GitHub Pages

Publish the repository root from the main branch. The root `index.html` is the dashboard entry point.

## Deploy to Vercel

Import the repository, select **Other** as the framework preset, leave the build command empty, and use `.` as the output directory. The root `index.html` serves the dashboard. No build step is required.

## Features

- Metric selector and training-arm filter for G0/G1/G2 trajectories.
- Generation snapshot comparison and sortable/filterable results table.
- Training selection and token-budget comparison.
- Provenance, methodology, limitations, literature and next-step sections.
- Presentation mode, CSV/JSON exports and print-to-PDF.

The previous results dashboard is preserved at `dashboard/legacy/index.html`. The earlier project console remains under `ui/index.html`.
