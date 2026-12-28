"""
End-to-End Automated Test Suite for Atlas Marketing Intelligence Assistant (FR-10).
Run with:
    python test_e2e.py            # Offline deterministic checks (no API calls)
    python test_e2e.py --live     # Includes live RAG + LLM API tests (requires .env key)
"""
import argparse
import tempfile
from pathlib import Path
import backend

ROOT = Path(__file__).resolve().parent
SAMPLE_CSV = ROOT / "sample_data" / "marketing_campaigns.csv"
SAMPLE_PDF = ROOT / "sample_data" / "marketing_strategy.pdf"


def test_01_data_ingestion_and_metrics():
    df, overview = backend.load_and_validate_campaign_data(str(SAMPLE_CSV))
    assert overview["total_records"] == 78
    assert overview["reporting_period"] == "2026-08-03 to 2026-10-26"
    assert overview["missing_values_count"] == 0

    metrics = backend.compute_marketing_metrics(df)
    t = metrics["totals"]
    assert t["spend_inr"] == 1718479.0
    assert t["leads"] == 5799
    assert t["conversions"] == 1237
    assert metrics["highest_conversion_campaign"]["campaign"] == "Email - Upgrade Offer"
    assert metrics["highest_conversion_campaign"]["conversions"] == 316
    assert metrics["lowest_cpl_channel"]["channel"] == "Email"
    assert metrics["lowest_cpl_channel"]["cpl_inr"] == 141.5
    assert metrics["highest_conversion_channel"]["channel"] == "Search Ads"
    assert metrics["highest_conversion_channel"]["conversions"] == 483
    assert len(metrics["monthly_summary"]) == 3
    print("[PASS] TC-01 & TC-02: Data ingestion, core KPIs, aggregated CPL, monthly & channel analyses")
    return df


def test_02_missing_and_invalid_data():
    # Missing file
    try:
        backend.load_and_validate_campaign_data("non_existent_file.csv")
        raise AssertionError("Should have raised ValueError for missing file")
    except ValueError as exc:
        assert "not found" in str(exc).lower()

    # Corrupt CSV (missing required columns + negative spend)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
        tmp.write("record_id,week_start,campaign\nMKT-1,2026-08-03,Test\n")
        bad_path = tmp.name
    try:
        backend.load_and_validate_campaign_data(bad_path)
        raise AssertionError("Should have raised ValueError for missing columns")
    except ValueError as exc:
        assert "missing required column" in str(exc).lower()
    finally:
        Path(bad_path).unlink(missing_ok=True)
    print("[PASS] TC-03: Missing/invalid CSV gracefully rejected without crashing")


def test_03_question_routing():
    cases = [
        ("What is the total advertising spend?", "data"),
        ("Which campaign generated the highest number of conversions?", "data"),
        ("Which advertising channel has the lowest cost per lead?", "data"),
        ("How did advertising expenditure change across August, September, and October?", "data"),
        ("Compare total conversions for Search Ads and Social Media.", "data"),
        ("What is the internal CPL benchmark for Search Ads?", "strategy"),
        ("What should the Marketing Team review when a campaign exceeds its CPL benchmark?", "strategy"),
        ("What is Northstar Systems customer lifetime value and exact revenue forecast for next month?", "strategy"),
    ]
    for q, expected in cases:
        got = backend.route_question(q)
        assert got == expected, f"Expected '{expected}' for '{q}', got '{got}'"
    print("[PASS] TC-04: Smart Question Router (8/8 PRD queries routed accurately)")


def test_04_html_report(df):
    html = backend.generate_html_report(df)
    required_fragments = [
        "Atlas Marketing Performance Report",
        "2026-08-03 to 2026-10-26",
        "INR 1,718,479",
        "5,799",
        "1,237",
        "Email - Upgrade Offer",
        "Email (INR 141.50 CPL)",
        "Business Findings",
        "August 2026",
        "September 2026",
        "October 2026",
    ]
    for frag in required_fragments:
        assert frag in html, f"Missing expected content in HTML report: {frag}"
    print(f"[PASS] TC-05: Independent fixed-format HTML report verified ({len(html)} chars)")
    return html


def test_05_email_validation_guardrails(html):
    ok_bad_email, msg_bad = backend.send_report_via_n8n("invalid-email", html)
    assert not ok_bad_email and "invalid recipient email" in msg_bad.lower()

    ok_empty, msg_empty = backend.send_report_via_n8n("manager@northstarsystems.com", "")
    assert not ok_empty and "empty" in msg_empty.lower()
    print("[PASS] TC-06 & TC-07: Invalid email & empty report blocked with clear error feedback")


def test_06_live_rag_and_unknown_info():
    rag_index = backend.load_and_index_strategy_document(str(SAMPLE_PDF))
    assert rag_index["page_count"] == 2 and rag_index["chunk_count"] >= 4

    ans_bench = backend.answer_strategy_question(
        rag_index,
        "What is the internal CPL benchmark for Search Ads and what should the team review if exceeded?",
    )
    assert "450" in ans_bench, f"Expected INR 450 benchmark in answer: {ans_bench}"

    ans_unknown = backend.answer_strategy_question(
        rag_index,
        "What is Northstar Systems customer lifetime value and exact revenue forecast for next month?",
    )
    assert "cannot be verified" in ans_unknown.lower(), f"Expected refusal, got: {ans_unknown}"
    print("[PASS] TC-08 & TC-09: Live RAG benchmark retrieval & unknown-info refusal verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Also run live LLM/RAG API tests")
    args = parser.parse_args()

    print("Running Atlas Marketing Intelligence Assistant FR-10 Test Suite...\n")
    df_loaded = test_01_data_ingestion_and_metrics()
    test_02_missing_and_invalid_data()
    test_03_question_routing()
    html_out = test_04_html_report(df_loaded)
    test_05_email_validation_guardrails(html_out)

    if args.live:
        test_06_live_rag_and_unknown_info()
    else:
        print("[SKIP] Live LLM/RAG tests (pass --live to run API-backed RAG checks)")

    print("\nAll selected FR-10 tests PASSED!")
