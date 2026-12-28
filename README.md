# Atlas Marketing Intelligence Assistant

An internal AI-powered marketing analytics, strategy knowledge (RAG), and automated HTML email reporting assistant built for **Northstar Systems**.

## 1. Project Overview

The Northstar Systems Marketing Team manages digital advertising campaigns across four channels (**Search Ads**, **Social Media**, **Email**, and **Display Ads**) and four regions (**North**, **South**, **East**, **West**). Because campaign metrics live in structured CSV/Excel files while guidelines, CPL benchmarks, and review policies live in PDF documents, marketing analysts spend significant time doing manual calculations, document searches, and repetitive email reporting.

**Atlas Marketing Intelligence Assistant** solves this by combining:
- **Structured Data Validation & Pandas Analytics** for 100% mathematically verified marketing KPIs, aggregated Cost per Lead (CPL), monthly spend trends, and channel comparisons.
- **Retrieval-Augmented Generation (RAG)** with local embeddings (`sentence-transformers/all-MiniLM-L6-v2`), **FAISS**, **LangChain**, and **DeepSeek / Groq** for strictly document-grounded strategy answers.
- **Independent Fixed-Format HTML Reporting** generated directly from the uploaded campaign dataset.
- **Local n8n Webhook Automation** for request validation and automated HTML email delivery.

---

## 2. Architecture

```text
                       ┌────────────────────────────────────┐
                       │         Gradio Web UI (app.py)     │
                       │  CSV/Excel Upload | PDF/TXT Upload │
                       │  Q&A Tab | Dashboard | Report Tab  │
                       └─────────────────┬──────────────────┘
                                         │
                       ┌─────────────────▼──────────────────┐
                       │       Backend Engine (backend.py)  │
                       ├────────────────────────────────────┤
                       │  Smart Question Router             │
                       │   ├─ Structured Data ──► Pandas    │
                       │   │    (Verified KPIs & Agg. CPL)  │
                       │   └─ Strategy Policy ──► FAISS RAG │
                       │        (Local Embeddings + LLM)    │
                       │                                    │
                       │  Fixed-Format HTML Report Builder  │
                       └─────────────────┬──────────────────┘
                                         │ HTTP POST (JSON)
                       ┌─────────────────▼──────────────────┐
                       │       Local n8n Workflow           │
                       │  Webhook ─► IF Validation          │
                       │   ├─ Valid   ─► Send Email ─► 200  │
                       │   └─ Invalid ─► Return Error ─► 400│
                       └────────────────────────────────────┘
```

---

## 3. Repository Structure

```text
Atlas_Marketing_Intelligence/
├── app.py                  # Gradio user interface (uploads, Q&A, dashboard, report & email)
├── backend.py              # Data validation, pandas KPI engine, FAISS RAG, router, HTML report, n8n client
├── requirements.txt        # Pinned Python dependencies (Python 3.11 / 3.12 recommended)
├── .env.example            # Environment variable placeholders (safe to commit)
├── .gitignore              # Excludes .env, .venv/, __pycache__/, and local vector caches
├── README.md               # Project documentation, n8n config, and video link
├── sample_data/
│   ├── marketing_campaigns.csv
│   └── marketing_strategy.pdf
└── screenshots/
    ├── 01_app_interface.png
    ├── 02_rag_answer.png
    ├── 03_marketing_analysis.png
    ├── 04_generated_report.png
    ├── 05_n8n_workflow.png
    ├── 06_n8n_success_execution.png
    ├── 07_email_received.png
    └── 08_error_handling.png
```

---

## 4. Setup & Installation

### Prerequisites
- **Python 3.11 or 3.12**
- **Local n8n** (via Docker or `npx n8n`)
- A **DeepSeek API Key** or **Groq API Key**

### Step 1: Clone & Create Virtual Environment
```bash
git clone <your-github-repo-url>
cd Atlas_Marketing_Intelligence
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables
Copy `.env.example` to `.env` and fill in your API key (never commit `.env` to Git):
```bash
cp .env.example .env
```

Edit `.env`:
```env
# Option 1: DeepSeek
DEEPSEEK_API_KEY=your_real_deepseek_api_key
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_API_BASE=https://api.deepseek.com

# Option 2: Groq (optional; used automatically if set to a real key)
GROQ_API_KEY=your_real_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
GROQ_API_BASE=https://api.groq.com/openai/v1

# Local Embeddings & n8n Webhook
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
N8N_WEBHOOK_URL=http://localhost:5678/webhook/atlas-marketing-report
```

### Step 3: Run the Gradio Application
```bash
python app.py
```
Open **`http://127.0.0.1:7860`** in your browser.

---

## 5. Local n8n Workflow Configuration

Start local n8n on port `5678`:
```bash
npx n8n
# or via Docker:
# docker run -it --rm --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

Create a workflow named **`Atlas Marketing Report Emailer`** with the following 5 nodes:

1. **Webhook (`Webhook - Receive Report`)**
   - **HTTP Method:** `POST`
   - **Path:** `atlas-marketing-report`
   - **Respond:** `Using 'Respond to Webhook' Node`
   - **Expected JSON Payload:**
     ```json
     {
       "recipient": "manager@northstarsystems.com",
       "report_title": "Atlas Marketing Performance Report",
       "html_report": "<!DOCTYPE html>..."
     }
     ```
2. **If (`If - Validate Email and Report`)** — Combine: `AND`
   - **Condition 1:** `{{ $json.body.recipient }}` `matches regex` `^[^\s@]+@[^\s@]+\.[^\s@]+$`
   - **Condition 2:** `{{ $json.body.html_report }}` `is not empty`
3. **Send Email (`Send Email - HTML Report`)** — Connected to `If` **TRUE** branch
   - **Credential:** Local SMTP / Gmail App Password (stored securely in n8n credentials)
   - **To Email:** `{{ $json.body.recipient }}`
   - **Subject:** `{{ $json.body.report_title || 'Atlas Marketing Performance Report' }}`
   - **Email Format:** `HTML`
   - **HTML Body:** `{{ $json.body.html_report }}`
4. **Respond to Webhook (`Respond to Webhook - Success`)** — Connected after `Send Email`
   - **Response Code:** `200`
   - **JSON Body:** `{"status": "success", "message": "Atlas Marketing Performance Report delivered successfully."}`
5. **Respond to Webhook (`Respond to Webhook - Error`)** — Connected to `If` **FALSE** branch
   - **Response Code:** `400`
   - **JSON Body:** `{"status": "error", "message": "Invalid recipient email address or empty HTML report."}`

Save and toggle the workflow **Active**.

---

## 6. Example Questions & Verified Sample Results

### Structured Data Questions (Routed to Pandas Analytics)
- *"What is the total advertising spend?"* → **INR 1,718,479**
- *"How many total leads and conversions were generated?"* → **5,799 leads** and **1,237 conversions**
- *"Which campaign generated the highest number of conversions?"* → **Email - Upgrade Offer** (316 conversions)
- *"Which advertising channel has the lowest cost per lead?"* → **Email** (**INR 141.50** CPL = INR 113,202 / 800 leads)
- *"How did advertising expenditure change across August, September, and October?"* → August **INR 655,000** → September **INR 522,897** → October **INR 540,582**
- *"Compare total conversions for Search Ads and Social Media."* → Search Ads **483** vs Social Media **320**

### Strategy & Policy Questions (Routed to FAISS Document RAG)
- *"What is the internal CPL benchmark for Search Ads?"* → **INR 450** (`[Page 2]`)
- *"What should the Marketing Team review when a campaign exceeds its CPL benchmark?"* → Review **audience targeting**, **landing-page clarity**, and **follow-up workflow** before recommending a budget increase (`[Page 2]`).
- *"What is Northstar Systems' customer lifetime value and exact revenue forecast for next month?"* → Clearly states: *"This information cannot be verified from the uploaded marketing strategy document."*

---

## 7. Responsible AI, Security & Known Limitations

- **Source of Numerical Truth:** All marketing KPIs, sums, and aggregated CPL calculations (`Total Channel Spend / Total Channel Leads`) are computed strictly by `pandas` — never estimated by the LLM.
- **Zero Hardcoded Secrets:** API keys, SMTP passwords, and webhook URLs are stored in `.env` (gitignored) and local n8n credentials; only `.env.example` placeholders are committed.
- **No Fabricated Facts:** The RAG prompt enforces strict grounding and refuses to invent customer lifetime value, profitability, or future forecasts.
- **Known Limitations:**
  - Scanned image-only PDFs without extractable text require OCR (not supported).
  - Session state is held in memory; restarting `app.py` clears uploaded files.
  - Designed for local execution and local n8n workflows rather than cloud deployment or live ad-platform API sync.

---

## 15-Minute Video Explanation

- **Video Walkthrough Link:** [Watch the 15-Minute Project Walkthrough on Google Drive](https://drive.google.com/file/d/10KEgbyoJJSzyBtKBYBG4Cwk8xpzBKLxr/view?usp=drive_link)
