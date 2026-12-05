# Deployment Guide

This project is a **Python + Streamlit** application. It cannot run on a plain
static HTML site (for example, a normal web-hosting folder with only `.html`
files). Your host must be able to run Python and install `requirements.txt`.

If your "HCL site" is a static site, upload the files there only as a download
or project archive. To make the dashboard itself live, use a Python host such
as **Streamlit Community Cloud** or **Render** (instructions below).

---

## 1. Files you need

The complete project is in the zip:

```text
Retail_Sales_EDA_Dashboard_Project.zip
```

It contains:

```text
streamlit_app/app.py
streamlit_app/pages/1_Upload_and_Analyze.py
src/
data/
docs/
notebooks/
outputs/
scripts/
README.md
DEPLOYMENT.md
requirements.txt
```

The real `.streamlit/secrets.toml` is **not** included (for security). Create
your own on the host or locally.

---

## 2. Install and run locally

```powershell
cd "Retail Sales EDA and Insights Dashboard (EDA)"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

Create `.streamlit/secrets.toml` locally:

```toml
LLM_PROVIDER = "gemini"
LLM_API_KEY = "PASTE_YOUR_KEY_HERE"
LLM_MODEL = "gemini-3.5-flash-lite"
```

> Never commit `secrets.toml` to GitHub. It is already in `.gitignore`.

---

## 3. Option A - Streamlit Community Cloud (free public link)

1. Push the project to GitHub.
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **New app**.
4. Select your repository and branch (`main`).
5. Main file path: `streamlit_app/app.py`.
6. Open **Advanced settings -> Secrets** and paste:

```toml
LLM_PROVIDER = "gemini"
LLM_API_KEY = "PASTE_YOUR_KEY_HERE"
LLM_MODEL = "gemini-3.5-flash-lite"
```

7. Click **Deploy**. You get a public `*.streamlit.app` link.

---

## 4. Option B - Render

Current live example: <https://retail-sales-eda-and-insights.onrender.com>

Create a **Web Service** from the GitHub repository and use:

- **Runtime:** Python 3
- **Build command:**

  ```bash
  pip install -r requirements.txt
  ```

- **Start command:**

  ```bash
  streamlit run streamlit_app/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
  ```

- **Environment variables:**

  ```text
  LLM_PROVIDER = gemini
  LLM_API_KEY  = your_key_here
  LLM_MODEL    = gemini-3.5-flash-lite
  ```

The app reads `st.secrets` first, then environment variables, so the same code
works locally and on Render.

---

## 5. Option C - Any other Python host

Requirements:

- Python 3.10 or newer
- Run `pip install -r requirements.txt`
- Start the app with:

  ```bash
  streamlit run streamlit_app/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
  ```

- Set `LLM_PROVIDER`, `LLM_API_KEY`, and `LLM_MODEL` as environment variables.

Platforms that work: Render, Railway, Fly.io, PythonAnywhere, a VPS, or any
Docker/Python host.

---

## 6. Troubleshooting

- **`ModuleNotFoundError`** -> run `pip install -r requirements.txt`.
- **AI Q&A says the key is missing** -> set `LLM_API_KEY` in the host's
  environment variables or `st.secrets`.
- **AI model 404** -> use `LLM_MODEL = "gemini-3.5-flash-lite"`.
- **App sleeps / takes time to wake** -> free Render services spin down after
  inactivity; the first request can take 30-60 seconds.
- **Charts look crowded** -> use a wider browser window; charts are responsive.
