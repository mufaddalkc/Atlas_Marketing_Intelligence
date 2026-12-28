import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from functools import lru_cache
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import json
import re
import requests

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

REQUIRED_COLUMNS = [
    "record_id",
    "week_start",
    "campaign",
    "channel",
    "region",
    "impressions",
    "clicks",
    "leads",
    "conversions",
    "spend_inr",
    "attributed_revenue_inr",
]

NUMERIC_COLUMNS = [
    "impressions",
    "clicks",
    "leads",
    "conversions",
    "spend_inr",
    "attributed_revenue_inr",
]

TEXT_DIMENSION_COLUMNS = ["record_id", "campaign", "channel", "region"]

def load_and_validate_campaign_data(file_path: str) -> tuple[pd.DataFrame, dict]:
    if not file_path:
        raise ValueError("No campaign data file provided. Please upload a CSV or Excel file.")
    
    path = Path(file_path)
    if not path.exists():
        raise ValueError(f"File not found: {path.name}")
    
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise ValueError(f"Could not read CSV file '{path.name}': {exc}") from exc
    elif suffix in {".xls", ".xlsx"}:
        try:
            df = pd.read_excel(path)
        except Exception as exc:
            raise ValueError(f"Could not read Excel file '{path.name}': {exc}") from exc
    
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Please upload a CSV (.csv) or Excel (.xlsx/.xls) file."
        )
    
    df.columns = [str(col).strip() for col in df.columns]
    df = df.dropna(how="all").copy()

    if df.empty:
        raise ValueError("The uploaded campaign dataset is empty. Please upload a file with valid records.")
    
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}"
        )
    
    for col in TEXT_DIMENSION_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
        invalid_text = df[col].isin(["", "nan", "None", "NaN"])
        if invalid_text.any():
            bad_count = int(invalid_text.sum())
            raise ValueError(f"Column '{col}' has {bad_count} missing or blank value(s).")
    
    parsed_dates = pd.to_datetime(df["week_start"], errors="coerce")
    if parsed_dates.isna().any():
        bad_count = int(parsed_dates.isna().sum())
        raise ValueError(
            f"Column 'week_start' has {bad_count} invalid or missing date(s). "
            "Expected YYYY-MM-DD format."
        )
    df["week_start"] = parsed_dates

    for col in NUMERIC_COLUMNS:
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        if numeric_series.isna().any():
            bad_count = int(numeric_series.isna().sum())
            raise ValueError(
                f"Column '{col}' contains {bad_count} missing or non-numeric value(s)."
            )
        if (numeric_series < 0).any():
            neg_count = int((numeric_series < 0).sum())
            raise ValueError(
                f"Column '{col}' contains {neg_count} negative value(s), which is invalid."
            )
        df[col] = numeric_series
    
    df = df.reset_index(drop=True)

    date_min = df["week_start"].min().strftime("%Y-%m-%d")
    date_max = df["week_start"].max().strftime("%Y-%m-%d")

    overview = {
        "filename": path.name,
        "total_records": int(len(df)),
        "columns": list(df.columns),
        "date_min": date_min,
        "date_max": date_max,
        "reporting_period": f"{date_min} to {date_max}",
        "campaigns": sorted(df["campaign"].unique().tolist()),
        "channels": sorted(df["channel"].unique().tolist()),
        "regions": sorted(df["region"].unique().tolist()),
        "missing_values_count": int(df[REQUIRED_COLUMNS].isna().sum().sum()),
    }

    return df, overview

def format_dataset_overview(overview: dict) -> str:
    return (
        f"### Campaign Dataset Loaded: `{overview['filename']}`\n"
        f"- **Total Records:** {overview['total_records']} campaign-week observations\n"
        f"- **Reporting Period:** {overview['reporting_period']}\n"
        f"- **Campaigns ({len(overview['campaigns'])}):** {', '.join(overview['campaigns'])}\n"
        f"- **Channels ({len(overview['channels'])}):** {', '.join(overview['channels'])}\n"
        f"- **Regions ({len(overview['regions'])}):** {', '.join(overview['regions'])}\n"
        f"- **Data Completeness:** {overview['missing_values_count']} missing values in required fields (Validated)"
    )

def format_inr(amount: float | None, decimals: int = 2) -> str:
    if amount is None:
        return "N/A"
    if decimals == 0:
        return f"INR {amount:,.0f}"
    return f"INR {amount:,.{decimals}f}"

def compute_marketing_metrics(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        raise ValueError("No validated campaign dataset loaded for analysis.")
    
    total_spend = float(df["spend_inr"].sum())
    total_leads = int(df["leads"].sum())
    total_conversions = int(df["conversions"].sum())
    total_impressions = int(df["impressions"].sum())
    total_clicks = int(df["clicks"].sum())
    total_attributed_revenue = float(df["attributed_revenue_inr"].sum())

    overall_cpl = round(total_spend / total_leads, 2) if total_leads > 0 else None
    overall_conv_rate = round((total_conversions / total_leads) * 100, 2) if total_leads > 0 else None
    overall_roas = round(total_attributed_revenue / total_spend, 2) if total_spend > 0 else None

    date_min = df["week_start"].min().strftime("%Y-%m-%d")
    date_max = df["week_start"].max().strftime("%Y-%m-%d")

    camp_grp = (
        df.groupby("campaign", as_index=False)
        .agg(
            channel=("channel", "first"),
            spend_inr=("spend_inr", "sum"),
            leads=("leads", "sum"),
            conversions=("conversions", "sum"),
            attributed_revenue_inr=("attributed_revenue_inr", "sum"),
        )
        .sort_values(by="conversions", ascending=False)
    )

    campaign_summary = []
    for _, row in camp_grp.iterrows():
        leads = int(row["leads"])
        spend = float(row["spend_inr"])
        convs = int(row["conversions"])
        rev = float(row["attributed_revenue_inr"])
        campaign_summary.append({
            "campaign": row["campaign"],
            "channel": row["channel"],
            "spend_inr": round(spend, 2),
            "leads": leads,
            "conversions": convs,
            "attributed_revenue_inr": round(rev, 2),
            "cpl_inr": round(spend / leads, 2) if leads > 0 else None,
            "lead_to_conversion_rate_pct": round((convs / leads) * 100, 2) if leads > 0 else None,
        })
    
    highest_conversion_campaign = campaign_summary[0]

    chan_grp = (
        df.groupby("channel", as_index=False)
        .agg(
            spend_inr=("spend_inr", "sum"),
            leads=("leads", "sum"),
            conversions=("conversions", "sum"),
            attributed_revenue_inr=("attributed_revenue_inr", "sum"),
        )
    )

    channel_summary = []
    for _, row in chan_grp.iterrows():
        leads = int(row["leads"])
        spend = float(row["spend_inr"])
        convs = int(row["conversions"])
        rev = float(row["attributed_revenue_inr"])
        channel_summary.append({
            "channel": row["channel"],
            "spend_inr": round(spend, 2),
            "leads": leads,
            "conversions": convs,
            "attributed_revenue_inr": round(rev, 2),
            "cpl_inr": round(spend / leads, 2) if leads > 0 else None,
            "lead_to_conversion_rate_pct": round((convs / leads) * 100, 2) if leads > 0 else None,
        })
    
    valid_cpl_channels = [c for c in channel_summary if c["cpl_inr"] is not None]
    valid_cpl_channels.sort(key=lambda x: x["cpl_inr"])
    invalid_cpl_channels = [c for c in channel_summary if c["cpl_inr"] is None]
    channel_summary_by_cpl = valid_cpl_channels + invalid_cpl_channels

    lowest_cpl_channel = valid_cpl_channels[0] if valid_cpl_channels else None

    highest_conversion_channel = max(channel_summary, key=lambda x: x["conversions"])

    temp_df = df.copy()
    temp_df["month_period"] = temp_df["week_start"].dt.to_period("M")
    month_grp = (
        temp_df.groupby("month_period", as_index=False)
        .agg(
            spend_inr=("spend_inr", "sum"),
            leads=("leads", "sum"),
            conversions=("conversions", "sum"),
            attributed_revenue_inr=("attributed_revenue_inr", "sum"),
        )
        .sort_values(by="month_period")
    )

    monthly_summary = []
    for _, row in month_grp.iterrows():
        leads = int(row["leads"])
        spend = float(row["spend_inr"])
        convs = int(row["conversions"])
        period = row["month_period"]
        monthly_summary.append({
            "month_key": str(period),
            "month_label": period.strftime("%B %Y"),
            "spend_inr": round(spend, 2),
            "leads": leads,
            "conversions": convs,
            "cpl_inr": round(spend / leads, 2) if leads > 0 else None,
        })
    

    reg_grp = (
        df.groupby("region", as_index=False)
        .agg(
            spend_inr=("spend_inr", "sum"),
            leads=("leads", "sum"),
            conversions=("conversions", "sum"),
        )
        .sort_values(by="conversions", ascending=False)
    )
    region_summary = [
        {
            "region": row["region"],
            "spend_inr": round(float(row["spend_inr"]), 2),
            "leads": int(row["leads"]),
            "conversions": int(row["conversions"]),
        }
        for _, row in reg_grp.iterrows()
    ]

    return {
        "reporting_period": f"{date_min} to {date_max}",
        "totals": {
            "spend_inr": round(total_spend, 2),
            "leads": total_leads,
            "conversions": total_conversions,
            "impressions": total_impressions,
            "clicks": total_clicks,
            "attributed_revenue_inr": round(total_attributed_revenue, 2),
            "overall_cpl_inr": overall_cpl,
            "overall_conversion_rate_pct": overall_conv_rate,
            "overall_roas": overall_roas,
        },
        "highest_conversion_campaign": highest_conversion_campaign,
        "lowest_cpl_channel": lowest_cpl_channel,
        "highest_conversion_channel": highest_conversion_channel,
        "campaign_summary": campaign_summary,
        "channel_summary": channel_summary_by_cpl,
        "monthly_summary": monthly_summary,
        "region_summary": region_summary,
    }

def format_metrics_summary(metrics: dict) -> str:
    t = metrics["totals"]
    top_camp = metrics["highest_conversion_campaign"]
    best_chan = metrics["lowest_cpl_channel"]
    top_conv_chan = metrics["highest_conversion_channel"]

    lines = [
        f"### Core Marketing Performance ({metrics['reporting_period']})",
        f"- **Total Advertising Spend:** {format_inr(t['spend_inr'], 0)}",
        f"- **Total Leads:** {t['leads']:,}",
        f"- **Total Conversions:** {t['conversions']:,}",
        f"- **Overall Aggregated CPL:** {format_inr(t['overall_cpl_inr'])}",
        f"- **Highest-Conversion Campaign:** {top_camp['campaign']} ({top_camp['conversions']:,} conversions, {format_inr(top_camp['spend_inr'], 0)} spend)",
        f"- **Lowest-CPL Channel:** {best_chan['channel']} ({format_inr(best_chan['cpl_inr'])} CPL)" if best_chan else "- **Lowest-CPL Channel:** N/A",
        f"- **Highest-Conversion Channel:** {top_conv_chan['channel']} ({top_conv_chan['conversions']:,} conversions)",
        "",
        "#### Channel Efficiency (Aggregated CPL = Total Spend / Total Leads)",
    ]
    for c in metrics["channel_summary"]:
        lines.append(
            f"- **{c['channel']}:** Spend {format_inr(c['spend_inr'], 0)} | Leads {c['leads']:,} | Conversions {c['conversions']:,} | CPL {format_inr(c['cpl_inr'])}"
        )

    lines.append("")
    lines.append("#### Monthly Marketing Spend (by `week_start`)")
    for m in metrics["monthly_summary"]:
        lines.append(
            f"- **{m['month_label']}:** Spend {format_inr(m['spend_inr'], 0)} | Leads {m['leads']:,} | Conversions {m['conversions']:,} | CPL {format_inr(m['cpl_inr'])}"
        )

    return "\n".join(lines)


# RAG 
@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def load_and_index_strategy_document(file_path: str) -> dict:
    if not file_path:
        raise ValueError("No strategy document provided. Please upload a PDF or TXT file.")

    path = Path(file_path)
    if not path.exists():
        raise ValueError(f"Document file not found: {path.name}")
    
    suffix = path.suffix.lower()
    raw_docs: list[Document] = []

    if suffix == ".txt":
        try:
            text = path.read_text(encoding="utf-8-sig").strip()
        except Exception as exc:
            raise ValueError(f"Could not read TXT file '{path.name}': {exc}") from exc
        if text:
            raw_docs.append(Document(page_content=text, metadata={"source": path.name, "page": 1}))

    elif suffix == ".pdf":
        try:
            reader = PdfReader(str(path))
        except Exception as exc:
            raise ValueError(f"Could not read PDF file '{path.name}': {exc}") from exc

        if reader.is_encrypted:
            raise ValueError(f"PDF '{path.name}' is encrypted. Please upload an unencrypted PDF.")

        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                raw_docs.append(
                    Document(page_content=text, metadata={"source": path.name, "page": page_num})
                )
    else:
        raise ValueError(
            f"Unsupported document format '{suffix}'. Please upload a PDF (.pdf) or TXT (.txt) file."
        )
    
    if not raw_docs:
        raise ValueError(
            f"No readable text found in '{path.name}'. Scanned image PDFs without text cannot be indexed."
        )
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = f"C{idx}"
    
    vector_store = FAISS.from_documents(chunks, get_embedding_model())

    return {
        "filename": path.name,
        "page_count": len(raw_docs),
        "chunk_count": len(chunks),
        "vector_store": vector_store,
        "chunks": chunks,
    }

def retrieve_strategy_passages(rag_index: dict, question: str, k: int = 4) -> list[dict]:
    if not rag_index or "vector_store" not in rag_index:
        raise ValueError("No marketing strategy document is indexed. Please upload a PDF or TXT file first.")
    
    docs = rag_index["vector_store"].similarity_search(question, k=k)
    passages = []
    for idx, doc in enumerate(docs, start=1):
        passages.append({
            "id": f"D{idx}",
            "source": doc.metadata.get("source", "strategy_document"),
            "page": doc.metadata.get("page", 1),
            "chunk_id": doc.metadata.get("chunk_id", f"C{idx}"),
            "text": doc.page_content,
        })
    return passages

@lru_cache(maxsize=1)
def get_chat_model():
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and groq_key not in {"replace_with_your_key", "your_groq_api_key_here"}:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            api_key=groq_key,
            base_url=os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1"),
            temperature=0,
            max_tokens=2048,
            max_retries=2,
            timeout=60,
        )

    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if deepseek_key and deepseek_key not in {"replace_with_your_key", "your_deepseek_api_key_here"}:
        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            api_key=deepseek_key,
            api_base=os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
            temperature=0,
            max_tokens=2048,
            max_retries=2,
            timeout=60,
        )

    raise ValueError(
        "No valid API key found. Please set GROQ_API_KEY or DEEPSEEK_API_KEY in your .env file."
    )


RAG_QA_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are Atlas Marketing Intelligence Assistant for Northstar Systems.\n"
        "Answer the user's question STRICTLY using ONLY the retrieved document passages below.\n"
        "Rules:\n"
        "1. Never invent benchmarks, numbers, policies, forecasts, or customer lifetime value.\n"
        "2. If the answer is NOT explicitly supported by the retrieved passages, clearly state:\n"
        "   'This information cannot be verified from the uploaded marketing strategy document.'\n"
        "3. Cite the supporting passage IDs and page numbers in your answer (e.g., [D1, Page 2]).\n"
        "4. Keep the answer concise, structured, and business-friendly."
    ),
    (
        "human",
        "Retrieved Document Passages:\n{context}\n\n"
        "User Question: {question}"
    ),
])


def answer_strategy_question(rag_index: dict, question: str) -> str:
    """
    Retrieves relevant passages from the indexed strategy document and generates
    a strictly document-grounded answer using LangChain + Groq/DeepSeek.
    """
    passages = retrieve_strategy_passages(rag_index, question, k=4)

    context_blocks = [
        f"[{p['id']} | Source: {p['source']} | Page {p['page']}]\n{p['text']}"
        for p in passages
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    chain = RAG_QA_PROMPT | get_chat_model() | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question})
    return answer.strip()

STRATEGY_KEYWORDS = [
    "benchmark", "guideline", "guidelines", "policy", "policies", "strategy",
    "objective", "objectives", "target audience", "audience", "review",
    "recommend", "recommendation", "definition", "define", "roas",
    "catalogue", "catalog", "primarily promote", "promote", "forecast",
    "lifetime value", "clv", "ltv", "profitability", "exceeds", "two weeks",
    "consecutive", "budget change", "rules", "what should",
]

DATA_KEYWORDS = [
    "total", "spend", "expenditure", "how much", "how many", "leads",
    "conversions", "highest", "lowest", "best", "worst", "compare",
    "august", "september", "october", "monthly", "month", "cpl for",
    "cost per lead", "channel generated", "which campaign", "which channel",
    "revenue", "impressions", "clicks", "region",
]

def route_question(question: str) -> str:
    q = question.lower().strip()

    strategy_hits = sum(1 for kw in STRATEGY_KEYWORDS if kw in q)
    data_hits = sum(1 for kw in DATA_KEYWORDS if kw in q)

    if strategy_hits > 0 and (strategy_hits >= data_hits or any(
        term in q for term in ["benchmark", "review", "guideline", "policy", "define", "forecast", "lifetime value", "promote"]
    )):
        return "strategy"

    if data_hits > 0:
        return "data"
    
    return "strategy"

DATA_QA_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are Atlas Marketing Intelligence Assistant for Northstar Systems.\n"
        "Answer the user's question STRICTLY using ONLY the verified pandas-calculated metrics JSON below.\n"
        "Rules:\n"
        "1. NEVER invent, estimate, or alter any numerical figure. Use ONLY exact values from the JSON.\n"
        "2. Present all financial amounts in INR (e.g., INR 1,718,479).\n"
        "3. Never describe attributed_revenue_inr as profit; it is estimated campaign-attributed revenue.\n"
        "4. When discussing Channel CPL, mention that it is calculated as Total Channel Spend / Total Channel Leads (aggregated, not averaged per row).\n"
        "5. Keep the answer clear, concise, and structured with bullet points where helpful."
    ),
    (
        "human",
        "Verified Pandas Metrics JSON:\n{metrics_json}\n\n"
        "User Question: {question}"
    ),
])

def answer_data_question(df: pd.DataFrame, question: str) -> str:
    metrics = compute_marketing_metrics(df)
    metrics_json = json.dumps(metrics, indent=2)

    chain = DATA_QA_PROMPT | get_chat_model() | StrOutputParser()
    answer = chain.invoke({"metrics_json": metrics_json, "question": question})
    return answer.strip()

def answer_question(question: str, df: pd.DataFrame | None, rag_index: dict | None,) -> tuple[str, str]:
    if not question or not question.strip():
        return "Please enter a question to ask the Atlas Marketing Intelligence Assistant.", "No Question"

    route = route_question(question)

    if route == "data":
        if df is None or df.empty:
            return (
                "This question requires campaign performance data. "
                "Please upload a valid CSV or Excel campaign dataset first.",
                "Pandas Analytics (Missing Dataset)",
            )
        answer = answer_data_question(df, question)
        return answer, "Pandas Analytics Engine (Structured Data)"

    if rag_index is None:
        return (
            "This question requires the marketing strategy document. "
            "Please upload a valid PDF or TXT strategy document first.",
            "Document RAG (Missing Document)",
        )
    answer = answer_strategy_question(rag_index, question)
    return answer, "Document RAG (Marketing Strategy)"

def generate_html_report(df: pd.DataFrame) -> str:
    """
    Generates an independent, fixed-format, email-ready HTML marketing report
    directly from the currently uploaded campaign dataset.
    """
    metrics = compute_marketing_metrics(df)
    t = metrics["totals"]
    top_camp = metrics["highest_conversion_campaign"]
    best_chan = metrics["lowest_cpl_channel"]
    top_conv_chan = metrics["highest_conversion_channel"]
    monthly = metrics["monthly_summary"]

    # Build data-grounded Business Findings
    findings = [
        f"<strong style='color:#111827;'>{top_camp['campaign']}</strong> ({top_camp['channel']}) was the top-performing campaign with "
        f"<strong style='color:#111827;'>{top_camp['conversions']:,} conversions</strong> from {top_camp['leads']:,} leads on "
        f"{format_inr(top_camp['spend_inr'], 0)} spend.",
    ]
    if best_chan:
        findings.append(
            f"<strong style='color:#111827;'>{best_chan['channel']}</strong> delivered the lowest aggregated Cost per Lead at "
            f"<strong style='color:#111827;'>{format_inr(best_chan['cpl_inr'])}</strong> "
            f"({format_inr(best_chan['spend_inr'], 0)} total spend / {best_chan['leads']:,} total leads)."
        )
    findings.append(
        f"At the channel level, <strong style='color:#111827;'>{top_conv_chan['channel']}</strong> generated the highest total conversions "
        f"(<strong style='color:#111827;'>{top_conv_chan['conversions']:,}</strong>)."
    )
    if len(monthly) >= 2:
        peak_month = max(monthly, key=lambda m: m["spend_inr"])
        lowest_month = min(monthly, key=lambda m: m["spend_inr"])
        findings.append(
            f"Monthly advertising expenditure peaked in <strong style='color:#111827;'>{peak_month['month_label']}</strong> "
            f"({format_inr(peak_month['spend_inr'], 0)}) and was lowest in "
            f"<strong style='color:#111827;'>{lowest_month['month_label']}</strong> ({format_inr(lowest_month['spend_inr'], 0)})."
        )

    findings_html = "\n".join(
        f"<li style='margin-bottom:6px;color:#111827;'>{item}</li>" for item in findings
    )

    channel_rows_html = "\n".join(
        f"<tr style='background:#ffffff;color:#111827;'>"
        f"<td style='padding:8px;border:1px solid #d1d5db;color:#111827;background:#ffffff;'>{c['channel']}</td>"
        f"<td style='padding:8px;border:1px solid #d1d5db;text-align:right;color:#111827;background:#ffffff;'>{format_inr(c['spend_inr'], 0)}</td>"
        f"<td style='padding:8px;border:1px solid #d1d5db;text-align:right;color:#111827;background:#ffffff;'>{c['leads']:,}</td>"
        f"<td style='padding:8px;border:1px solid #d1d5db;text-align:right;color:#111827;background:#ffffff;'>{c['conversions']:,}</td>"
        f"<td style='padding:8px;border:1px solid #d1d5db;text-align:right;font-weight:bold;color:#111827;background:#ffffff;'>{format_inr(c['cpl_inr'])}</td>"
        f"</tr>"
        for c in metrics["channel_summary"]
    )

    monthly_rows_html = "\n".join(
        f"<tr style='background:#ffffff;color:#111827;'>"
        f"<td style='padding:8px;border:1px solid #d1d5db;color:#111827;background:#ffffff;'>{m['month_label']}</td>"
        f"<td style='padding:8px;border:1px solid #d1d5db;text-align:right;color:#111827;background:#ffffff;'>{format_inr(m['spend_inr'], 0)}</td>"
        f"<td style='padding:8px;border:1px solid #d1d5db;text-align:right;color:#111827;background:#ffffff;'>{m['leads']:,}</td>"
        f"<td style='padding:8px;border:1px solid #d1d5db;text-align:right;color:#111827;background:#ffffff;'>{m['conversions']:,}</td>"
        f"<td style='padding:8px;border:1px solid #d1d5db;text-align:right;color:#111827;background:#ffffff;'>{format_inr(m['cpl_inr'])}</td>"
        f"</tr>"
        for m in monthly
    )

    best_chan_text = (
        f"{best_chan['channel']} ({format_inr(best_chan['cpl_inr'])} CPL)"
        if best_chan else "N/A (No valid leads)"
    )

    html = f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"><title>Atlas Marketing Performance Report</title></head>
<body style="font-family:Arial,Helvetica,sans-serif;color:#111827;background-color:#f9fafb;padding:20px;margin:0;">
  <div style="max-width:720px;margin:0 auto;background:#ffffff;color:#111827;border:1px solid #e5e7eb;border-radius:8px;overflow:hidden;font-family:Arial,Helvetica,sans-serif;">
    <div style="background:#1e3a8a;color:#ffffff;padding:20px 24px;">
      <h1 style="margin:0;font-size:22px;color:#ffffff;">Atlas Marketing Performance Report</h1>
      <p style="margin:6px 0 0 0;font-size:13px;color:#dbeafe;">
        Northstar Systems &nbsp;|&nbsp; Reporting Period: <strong style="color:#ffffff;">{metrics['reporting_period']}</strong>
      </p>
    </div>

    <div style="padding:24px;background:#ffffff;color:#111827;">
      <h2 style="font-size:16px;color:#1e3a8a;margin-top:0;border-bottom:2px solid #e5e7eb;padding-bottom:6px;">
        Executive KPI Summary
      </h2>
      <table style="width:100%;border-collapse:collapse;margin-bottom:20px;font-size:14px;background:#ffffff;color:#111827;">
        <tr>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#f3f4f6;color:#111827;width:40%;"><strong style="color:#111827;">Advertising Spend</strong></td>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#ffffff;color:#111827;"><strong style="color:#111827;">{format_inr(t['spend_inr'], 0)}</strong></td>
        </tr>
        <tr>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#f3f4f6;color:#111827;"><strong style="color:#111827;">Lead Generation</strong></td>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#ffffff;color:#111827;"><strong style="color:#111827;">{t['leads']:,}</strong> leads</td>
        </tr>
        <tr>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#f3f4f6;color:#111827;"><strong style="color:#111827;">Conversions</strong></td>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#ffffff;color:#111827;"><strong style="color:#111827;">{t['conversions']:,}</strong> conversions</td>
        </tr>
        <tr>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#f3f4f6;color:#111827;"><strong style="color:#111827;">Leading Campaign</strong></td>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#ffffff;color:#111827;"><strong style="color:#111827;">{top_camp['campaign']}</strong> ({top_camp['conversions']:,} conversions)</td>
        </tr>
        <tr>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#f3f4f6;color:#111827;"><strong style="color:#111827;">Leading Channel by CPL</strong></td>
          <td style="padding:10px;border:1px solid #e5e7eb;background:#ffffff;color:#111827;"><strong style="color:#111827;">{best_chan_text}</strong></td>
        </tr>
      </table>

      <h2 style="font-size:16px;color:#1e3a8a;border-bottom:2px solid #e5e7eb;padding-bottom:6px;">
        Business Findings
      </h2>
      <ul style="font-size:14px;line-height:1.5;padding-left:20px;margin-bottom:20px;color:#111827;">
        {findings_html}
      </ul>

      <h2 style="font-size:16px;color:#1e3a8a;border-bottom:2px solid #e5e7eb;padding-bottom:6px;">
        Channel Efficiency &amp; Conversions (Aggregated CPL)
      </h2>
      <table style="width:100%;border-collapse:collapse;margin-bottom:20px;font-size:13px;background:#ffffff;color:#111827;">
        <thead>
          <tr style="background:#eff6ff;color:#1e3a8a;">
            <th style="padding:8px;border:1px solid #d1d5db;text-align:left;background:#eff6ff;color:#1e3a8a;">Channel</th>
            <th style="padding:8px;border:1px solid #d1d5db;text-align:right;background:#eff6ff;color:#1e3a8a;">Spend (INR)</th>
            <th style="padding:8px;border:1px solid #d1d5db;text-align:right;background:#eff6ff;color:#1e3a8a;">Leads</th>
            <th style="padding:8px;border:1px solid #d1d5db;text-align:right;background:#eff6ff;color:#1e3a8a;">Conversions</th>
            <th style="padding:8px;border:1px solid #d1d5db;text-align:right;background:#eff6ff;color:#1e3a8a;">Aggregated CPL</th>
          </tr>
        </thead>
        <tbody>
          {channel_rows_html}
        </tbody>
      </table>

      <h2 style="font-size:16px;color:#1e3a8a;border-bottom:2px solid #e5e7eb;padding-bottom:6px;">
        Monthly Advertising Spend Trend
      </h2>
      <table style="width:100%;border-collapse:collapse;margin-bottom:16px;font-size:13px;background:#ffffff;color:#111827;">
        <thead>
          <tr style="background:#eff6ff;color:#1e3a8a;">
            <th style="padding:8px;border:1px solid #d1d5db;text-align:left;background:#eff6ff;color:#1e3a8a;">Month</th>
            <th style="padding:8px;border:1px solid #d1d5db;text-align:right;background:#eff6ff;color:#1e3a8a;">Spend (INR)</th>
            <th style="padding:8px;border:1px solid #d1d5db;text-align:right;background:#eff6ff;color:#1e3a8a;">Leads</th>
            <th style="padding:8px;border:1px solid #d1d5db;text-align:right;background:#eff6ff;color:#1e3a8a;">Conversions</th>
            <th style="padding:8px;border:1px solid #d1d5db;text-align:right;background:#eff6ff;color:#1e3a8a;">Monthly CPL</th>
          </tr>
        </thead>
        <tbody>
          {monthly_rows_html}
        </tbody>
      </table>

      <p style="font-size:11px;color:#4b5563;margin-top:16px;border-top:1px solid #e5e7eb;padding-top:10px;">
        Generated automatically by Atlas Marketing Intelligence Assistant using verified pandas calculations.
        Channel CPL = Total Channel Spend / Total Channel Leads.
      </p>
    </div>
  </div>
</body>
</html>"""
    return html


EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def is_valid_email(email: str) -> bool:
    return bool(email and EMAIL_REGEX.match(email.strip()))


def send_report_via_n8n(
    recipient_email: str,
    html_report: str,
    report_title: str = "Atlas Marketing Performance Report",
    webhook_url: str | None = None,
) -> tuple[bool, str]:
    """
    Sends the generated HTML marketing report to the local n8n webhook via HTTP POST.
    Validates inputs and returns clear (success, feedback_message) status.
    """
    url = (webhook_url or os.getenv("N8N_WEBHOOK_URL", "")).strip()
    if not url:
        return False, "Error: N8N_WEBHOOK_URL is not configured in .env."

    recipient = (recipient_email or "").strip()
    report_body = (html_report or "").strip()

    if not report_body:
        return False, "Error: Report is empty. Please upload campaign data and generate the report before sending."
    if not is_valid_email(recipient):
        return False, f"Error: Invalid recipient email address '{recipient}'. Please enter a valid email."

    payload = {
        "recipient": recipient,
        "report_title": report_title,
        "html_report": report_body,
    }

    try:
        response = requests.post(url, json=payload, timeout=20)
    except requests.exceptions.ConnectionError:
        return (
            False,
            f"Error: Could not connect to n8n webhook at {url}. Make sure local n8n is running and the workflow is active.",
        )
    except requests.exceptions.Timeout:
        return False, "Error: Request to n8n webhook timed out. Please check your local n8n workflow."
    except Exception as exc:
        return False, f"Error sending request to n8n: {exc}"

    try:
        data = response.json()
    except ValueError:
        data = {"message": response.text.strip()}

    if response.status_code >= 400 or str(data.get("status", "")).lower() == "error":
        msg = data.get("message") or f"n8n rejected the request (HTTP {response.status_code})."
        return False, f"Email Delivery Failed: {msg}"

    msg = data.get("message") or f"Report successfully delivered to {recipient} via n8n."
    return True, f"Success: {msg}"



