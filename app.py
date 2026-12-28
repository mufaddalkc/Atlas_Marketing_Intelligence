# ==============================================================================
# ATLAS MARKETING INTELLIGENCE ASSISTANT - GRADIO UI (app.py)
# ==============================================================================
import os
import gradio as gr
import backend


# ------------------------------------------------------------------------------
# UI EVENT HANDLERS
# ------------------------------------------------------------------------------
def handle_campaign_upload(file_path):
    """Loads & validates CSV/Excel file, updates overview and analytics dashboard."""
    if not file_path:
        return None, "Please upload a CSV or Excel campaign performance file.", "*Upload campaign data to view KPIs.*"
    try:
        df, overview = backend.load_and_validate_campaign_data(file_path)
        overview_md = backend.format_dataset_overview(overview)
        metrics = backend.compute_marketing_metrics(df)
        metrics_md = backend.format_metrics_summary(metrics)
        return df, overview_md, metrics_md
    except Exception as exc:
        return None, f"**Validation Error:** {exc}", f"**Validation Error:** {exc}"


def handle_strategy_upload(file_path):
    """Extracts, chunks, embeds, and indexes the PDF/TXT strategy document in FAISS."""
    if not file_path:
        return None, "Please upload a PDF or TXT marketing strategy document."
    try:
        rag_index = backend.load_and_index_strategy_document(file_path)
        status_md = (
            f"### Strategy Document Indexed: `{rag_index['filename']}`\n"
            f"- **Pages Extracted:** {rag_index['page_count']}\n"
            f"- **Searchable Chunks (FAISS):** {rag_index['chunk_count']}\n"
            f"- **Status:** Ready for document-grounded RAG questions"
        )
        return rag_index, status_md
    except Exception as exc:
        return None, f"**Document Error:** {exc}"


def handle_ask_question(question, df, rag_index):
    """Routes the user's question to Pandas Analytics or Document RAG."""
    try:
        answer, route_label = backend.answer_question(question, df, rag_index)
        return route_label, answer
    except Exception as exc:
        return "Error", f"**Error processing question:** {exc}"


def handle_generate_report(df):
    """Generates the independent fixed-format HTML report from current campaign data."""
    if df is None:
        return (
            "",
            "<p style='color:#b91c1c;padding:12px;'>Please upload a valid campaign CSV/Excel file first.</p>",
            "**Error:** Cannot generate report because no valid campaign dataset is uploaded.",
        )
    try:
        html_report = backend.generate_html_report(df)
        return (
            html_report,
            html_report,
            "**Success:** Atlas Marketing Performance Report generated from current verified pandas calculations.",
        )
    except Exception as exc:
        return "", "", f"**Report Generation Error:** {exc}"


def handle_send_email(recipient_email, html_report, webhook_url):
    """Sends the generated HTML report to the local n8n webhook for email delivery."""
    ok, feedback = backend.send_report_via_n8n(
        recipient_email=recipient_email,
        html_report=html_report,
        report_title="Atlas Marketing Performance Report",
        webhook_url=webhook_url,
    )
    prefix = "SUCCESS" if ok else "ERROR"
    return f"**[{prefix}]** {feedback}"


# ------------------------------------------------------------------------------
# GRADIO INTERFACE LAYOUT
# ------------------------------------------------------------------------------
EXAMPLE_QUESTIONS = [
    ["What is the total advertising spend?"],
    ["Which campaign generated the highest number of conversions?"],
    ["Which advertising channel has the lowest cost per lead?"],
    ["How did advertising expenditure change across August, September, and October?"],
    ["Compare total conversions for Search Ads and Social Media."],
    ["What is the internal CPL benchmark for Search Ads?"],
    ["What should the Marketing Team review when a campaign exceeds its CPL benchmark?"],
    ["What is Northstar Systems' customer lifetime value and exact revenue forecast for next month?"],
]

with gr.Blocks(title="Atlas Marketing Intelligence Assistant", theme=gr.themes.Soft()) as demo:
    # Per-session state
    df_state = gr.State(None)
    rag_state = gr.State(None)
    report_html_state = gr.State("")

    gr.Markdown(
        "# Atlas Marketing Intelligence Assistant\n"
        "**Northstar Systems** — Internal AI-Powered Marketing Analytics, Strategy RAG & Automated Email Reporting"
    )

    # ---- SECTION 1: FILE UPLOADS (FR-01, FR-02, FR-03, FR-07) ----
    with gr.Row():
        with gr.Column():
            csv_upload = gr.File(
                label="1. Upload Campaign Performance Data (CSV / Excel)",
                file_types=[".csv", ".xlsx", ".xls"],
                type="filepath",
            )
            csv_status = gr.Markdown("*No campaign dataset uploaded yet.*")

        with gr.Column():
            doc_upload = gr.File(
                label="2. Upload Marketing Strategy Document (PDF / TXT)",
                file_types=[".pdf", ".txt"],
                type="filepath",
            )
            doc_status = gr.Markdown("*No strategy document uploaded yet.*")

    # ---- SECTION 2: MAIN WORKFLOW TABS ----
    with gr.Tabs():
        # TAB 1: NATURAL LANGUAGE Q&A + ROUTING
        with gr.Tab("Ask Atlas (Q&A)"):
            with gr.Row():
                question_box = gr.Textbox(
                    label="Ask a Marketing Data or Strategy Question",
                    placeholder="e.g., Which advertising channel has the lowest cost per lead? OR What is the CPL benchmark for Search Ads?",
                    lines=2,
                    scale=4,
                )
                ask_btn = gr.Button("Ask Atlas", variant="primary", scale=1)

            route_box = gr.Textbox(label="Routed Processing Component", interactive=False)
            answer_output = gr.Markdown(label="Atlas Answer")

            gr.Examples(
                examples=EXAMPLE_QUESTIONS,
                inputs=[question_box],
                label="Try Example Questions (Click any row)",
            )

        # TAB 2: PANDAS ANALYTICS SUMMARY (FR-05 & FR-06)
        with gr.Tab("Marketing Analytics Dashboard"):
            gr.Markdown(
                "Verified KPIs calculated directly by **pandas** "
                "(Aggregated CPL = Total Channel Spend / Total Channel Leads)."
            )
            analytics_output = gr.Markdown("*Upload a valid campaign CSV/Excel file above to view metrics.*")

        # TAB 3: FIXED-FORMAT HTML REPORT & n8n EMAIL DELIVERY (FR-08 & FR-09)
        with gr.Tab("Performance Report & Email (n8n)"):
            gr.Markdown(
                "Generate a standardized **Atlas Marketing Performance Report** independently from the current uploaded dataset, "
                "and deliver it automatically via your local **n8n webhook**."
            )
            generate_btn = gr.Button("Generate Marketing Performance Report", variant="primary")

            with gr.Row():
                recipient_input = gr.Textbox(
                    label="Recipient Email Address",
                    placeholder="manager@northstarsystems.com",
                    scale=2,
                )
                webhook_input = gr.Textbox(
                    label="n8n Webhook URL",
                    value=os.getenv("N8N_WEBHOOK_URL", "http://localhost:5678/webhook/atlas-marketing-report"),
                    scale=3,
                )
                send_btn = gr.Button("Send Email via n8n", variant="secondary", scale=1)

            feedback_box = gr.Markdown(label="Report & Email Status Feedback")
            report_preview = gr.HTML(label="HTML Report Preview")

    # ---- WIRE UP EVENTS ----
    csv_upload.change(
        fn=handle_campaign_upload,
        inputs=[csv_upload],
        outputs=[df_state, csv_status, analytics_output],
    )
    doc_upload.change(
        fn=handle_strategy_upload,
        inputs=[doc_upload],
        outputs=[rag_state, doc_status],
    )
    ask_btn.click(
        fn=handle_ask_question,
        inputs=[question_box, df_state, rag_state],
        outputs=[route_box, answer_output],
    )
    question_box.submit(
        fn=handle_ask_question,
        inputs=[question_box, df_state, rag_state],
        outputs=[route_box, answer_output],
    )
    generate_btn.click(
        fn=handle_generate_report,
        inputs=[df_state],
        outputs=[report_html_state, report_preview, feedback_box],
    )
    send_btn.click(
        fn=handle_send_email,
        inputs=[recipient_input, report_html_state, webhook_input],
        outputs=[feedback_box],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
