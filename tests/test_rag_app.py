import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import MagicMock
import urllib.request

import docx
import openpyxl
import pandas as pd
import pytest
import sentence_transformers
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import rag_app as app  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Pure Logic & Helper Unit Tests
# ---------------------------------------------------------------------------


def test_global_data_tables_complete():
    assert len(app.P2P_WORKFLOW_MATRIS) == 6
    assert len(app.SCHEDULE_DATA) == 8
    assert len(app.QUIZ_QUESTIONS) == 5
    assert len(app.XLEDGER_WORKFLOW_MAP) == 3
    assert len(app.PAYROLL_CHECKLIST) == 6
    assert len(app.RECONCILIATION_CHECKLIST) == 7
    assert len(app.KONTOPLAN_DATA) >= 18

    for q in app.QUIZ_QUESTIONS:
        assert q["Fasit"] in q["Alternativer"]
        assert q["Forklaring"].strip()


def test_simple_bm25_ranking_and_refit_reset():
    bm25 = app.SimpleBM25()
    bm25.fit([
        "Regler for EHF faktura og 3-veismatching i Xledger.",
        "Feriepenger og arbeidsgiveravgift på konto 2740.",
    ])
    scores = bm25.get_scores("EHF faktura Xledger")
    assert len(scores) == 2
    assert scores[0] > scores[1]

    # Refitting on a new corpus must reset previous state
    bm25.fit(["Bare ett dokument om MVA."])
    assert bm25.corpus_size == 1
    assert len(bm25.doc_len) == 1
    assert len(bm25.get_scores("MVA")) == 1


def test_expand_query_merges_lonn_synonyms():
    expanded = app.expand_query("lønn og bdm")
    assert "skattetrekk" in expanded
    assert "timeliste" in expanded
    assert "budsjettdisponeringsmyndighet" in expanded


def test_smart_chunk_text_splits_large_paragraph():
    words = " ".join(f"ord{i}" for i in range(600))
    chunks = app.smart_chunk_text(words, chunk_size=250, overlap=50)
    assert len(chunks) == 3
    assert len(chunks[0].split()) == 250


def test_calculate_eu_rates_215_day_rule():
    dagsats, timesats, krav_nok = app.calculate_eu_rates(900000.0, 50.0)
    assert dagsats == pytest.approx(900000.0 / 215.0)
    assert timesats == pytest.approx((900000.0 / 215.0) / 7.5)
    assert krav_nok == pytest.approx(50.0 * ((900000.0 / 215.0) / 7.5))


def test_export_helpers_generate_valid_office_files():
    sample_results = [
        {
            "filename": "test_regelverk.pdf",
            "page": "12",
            "text": "Terskelverdi for innkjøp og BDM-kontroll.",
            "score": 0.92,
            "v_score": 0.90,
            "k_score": 0.95,
        }
    ]

    word_bytes = app.generate_word_report("Terskelverdier", sample_results, "Sammendrag")
    assert word_bytes
    doc = docx.Document(io.BytesIO(word_bytes))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Terskelverdier" in full_text
    assert "Sammendrag" in full_text

    excel_bytes = app.generate_excel_export(sample_results)
    assert excel_bytes
    wb = openpyxl.load_workbook(io.BytesIO(excel_bytes))
    assert "RAG_Treff" in wb.sheetnames
    ws = wb["RAG_Treff"]
    assert ws["B2"].value == "test_regelverk.pdf"

    payroll_doc_bytes = app.generate_payroll_word_protocol(
        "T1-2026", 100000.0, 100000.0, 50000.0, 50000.0, 10000.0, 10000.0, "", "Tester"
    )
    p_doc = docx.Document(io.BytesIO(payroll_doc_bytes))
    assert len(p_doc.tables) == 1

    rec_doc_bytes = app.generate_reconciliation_word_protocol(
        "Konto 1920", 1000.0, 1000.0, 0.0, "", "Tester"
    )
    r_doc = docx.Document(io.BytesIO(rec_doc_bytes))
    assert len(r_doc.tables) == 1


def test_demo_data_generators():
    df_a, df_b = app.get_demo_reconciliation_data()
    assert pytest.approx(df_a["Beløp_NOK"].sum() - df_b["Beløp_Bank"].sum()) == -1250.0

    df_hb, df_altinn = app.get_demo_payroll_data()
    assert set(df_hb["Konto"]) == {2700, 2740, 5000, 5800}
    assert len(df_altinn) == 4

    df_xl = app.get_demo_xledger_data()
    dups = df_xl[df_xl.duplicated(subset=["Org_Nr"], keep=False)]
    assert len(dups) == 2


def test_missing_api_keys_raise_clear_errors(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Google Gemini API-nøkkel"):
        app.generate_gemini_chat("Hei", api_key="")

    with pytest.raises(ValueError, match="Anthropic Claude API-nøkkel"):
        app.generate_claude_chat("Hei", api_key="")


# ---------------------------------------------------------------------------
# 2. Streamlit AppTest End-to-End UI Protocols (Tests 1–6)
# ---------------------------------------------------------------------------


def _run_app() -> AppTest:
    return AppTest.from_file(str(ROOT_DIR / "rag_app.py"), default_timeout=30).run()


def test_1_home_dashboard_navigation_and_metrics():
    at = _run_app()
    assert not at.exception
    assert at.session_state["main_category_radio_v30"] == "🏠 Hjem & Dashbord"
    assert len(at.metric) == 4

    expected_routes = [
        ("btn_shortcut_rag_v30", "🔍 Oppslag & Veiledning"),
        ("btn_shortcut_payroll_v30", "⚙️ Daglig Drift & Kontroll"),
        ("btn_shortcut_mva_v30", "⚙️ Daglig Drift & Kontroll"),
        ("btn_shortcut_email_v30", "🔍 Oppslag & Veiledning"),
    ]
    for btn_key, target_category in expected_routes:
        at.session_state["main_category_radio_v30"] = "🏠 Hjem & Dashbord"
        at.run()
        at.button(key=btn_key).click().run()
        assert not at.exception
        assert at.session_state["main_category_radio_v30"] == target_category


def test_2_rag_search_gemini_missing_key_and_mocked_exports(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = _run_app()
    at.radio(key="main_category_radio_v30").set_value("🔍 Oppslag & Veiledning").run()
    at.radio(key="radio_ai_provider_v30").set_value("✨ Google Gemini (Sky-API)").run()
    at.selectbox(key="select_gemini_model_v30").select("Gemini Flash Lite (Lav kostnad)").run()
    assert not at.exception
    assert any("Mangler Gemini API-nøkkel" in w.value for w in at.sidebar.warning)

    preset_q = "🛒 P2P: Hva er terskelverdiene og reglene for innkjøp og avrop på rammeavtaler ved UiA?"
    at.selectbox(key="select_preset_query_v30").select(preset_q).run()
    assert not at.exception
    assert at.session_state["key_main_search_query_input_v30"] == (
        "Hva er terskelverdiene og reglene for innkjøp og avrop på rammeavtaler ved UiA?"
    )

    # Test quick button callback also updates search input cleanly
    at.button(key="btn_bdm_v30").click().run()
    assert not at.exception
    assert "BDM" in at.session_state["key_main_search_query_input_v30"]

    # Now test full hybrid search + Gemini response + Word/Excel download buttons with mocks
    fake_collection = MagicMock()
    fake_collection.count.return_value = 1
    fake_collection.get.return_value = {
        "ids": ["doc_1"],
        "documents": ["Innkjøp over kr 200 000 skal følge UiAs anskaffelsesregler og rammeavtaler."],
        "metadatas": [{"filename": "innkjopspolicy.pdf", "page": "4"}],
    }
    fake_collection.query.return_value = {
        "ids": [["doc_1"]],
        "distances": [[0.15]],
        "documents": [["Innkjøp over kr 200 000 skal følge UiAs anskaffelsesregler og rammeavtaler."]],
        "metadatas": [[{"filename": "innkjopspolicy.pdf", "page": "4"}]],
    }
    fake_client = MagicMock()
    fake_client.get_collection.return_value = fake_collection

    fake_embedder = MagicMock()
    fake_embedder.encode.return_value = pd.DataFrame([[0.1, 0.2, 0.3]]).to_numpy()

    orig_exists = os.path.exists
    monkeypatch.setattr(app.chromadb, "PersistentClient", lambda path: fake_client)
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda p: True if "chroma_db_index_v30" in str(p) else orig_exists(p),
    )
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda name: fake_embedder)

    class _FakeHTTPResponse:
        def __init__(self, payload_dict):
            self._data = json.dumps(payload_dict).encode("utf-8")

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=120: _FakeHTTPResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Mocked Gemini svar med kilde [innkjopspolicy.pdf, side 4]."}
                            ]
                        }
                    }
                ]
            }
        ),
    )

    at_mocked = _run_app()
    at_mocked.radio(key="main_category_radio_v30").set_value("🔍 Oppslag & Veiledning").run()
    at_mocked.radio(key="radio_ai_provider_v30").set_value("✨ Google Gemini (Sky-API)").run()
    at_mocked.text_input(key="key_sidebar_gemini_key_input_v30").set_value("dummy-key").run()
    at_mocked.selectbox(key="select_preset_query_v30").select(preset_q).run()

    assert not at_mocked.exception
    assert any("Mocked Gemini svar" in m.value for m in at_mocked.markdown)
    dl_labels = [b.label for b in at_mocked.get("download_button")]
    assert "📄 Last ned Word-rapport (.docx)" in dl_labels
    assert "📊 Last ned Excel-kildeliste (.xlsx)" in dl_labels


def test_3_p2p_mva_stornering_and_payroll():
    at = _run_app()
    at.radio(key="main_category_radio_v30").set_value("⚙️ Daglig Drift & Kontroll").run()
    assert not at.exception

    # P2P matrix has 6 phases
    assert len(at.dataframe[0].value) == 6

    # MVA stornering generator
    at.number_input(key="num_feil_belop_v30").set_value(45000.0)
    at.text_input(key="txt_feil_konto_v30").set_value("Konto 6700 / Prosjekt 10045")
    at.text_input(key="txt_korrekt_konto_v30").set_value("Konto 6700 / Prosjekt 10099")
    at.button(key="btn_stornering_v30").click().run()
    assert not at.exception
    assert any("STEG 1: STORNERING" in c.value and "45,000.00" in c.value for c in at.code)

    # Payroll demo data
    at.button(key="btn_demo_payroll_v30").click().run()
    assert not at.exception
    assert any(s.value == "Demo-data for Lønnsavstemming lastet inn!" for s in at.success)
    assert "demo_hb" in at.session_state
    assert "demo_altinn" in at.session_state


def test_4_reconciliation_eu_calculator_and_schedule():
    at = _run_app()
    at.radio(key="main_category_radio_v30").set_value("⚖️ Periode- & Balanseavstemming").run()
    assert not at.exception

    # Load reconciliation demo data
    at.button(key="btn_demo_rec_v30").click().run()
    assert not at.exception
    metric_values = [m.value for m in at.metric]
    assert "kr 575,550.00" in metric_values
    assert "kr 576,800.00" in metric_values
    assert "kr -1,250.00" in metric_values

    # EU calculator: 900,000 NOK / 50 hours
    at.number_input(key="num_eu_arslonn_v30").set_value(900000.0).run()
    at.number_input(key="num_eu_timer_v30").set_value(50.0).run()
    assert not at.exception
    assert any("4,186.05" in info.value and "558.14" in info.value and "27,906.98" in info.value for info in at.info)

    # Schedule table has 8 deadlines
    assert any(len(df.value) == 8 for df in at.dataframe)


def test_5_xledger_datavask_and_case_quiz():
    at = _run_app()
    at.radio(key="main_category_radio_v30").set_value("🚀 Fremtid & Kompetanse").run()
    assert not at.exception

    # Masterdata datavask
    at.button(key="btn_demo_xledger_v30").click().run()
    assert not at.exception
    assert any("2 potensielle duplikater på Org.Nr" in w.value for w in at.warning)

    # Case-Quiz rotation and checking answer
    at.button(key="btn_gen_quiz_q_v30").click().run()
    assert not at.exception
    q_idx = at.session_state["quiz_idx"]
    assert q_idx == 1
    correct_ans = app.QUIZ_QUESTIONS[q_idx]["Fasit"]

    at.radio(key="radio_quiz_v30").set_value(correct_ans).run()
    at.button(key="btn_check_quiz_v30").click().run()
    assert not at.exception
    assert any("Riktig!" in s.value for s in at.success)


def test_6_popup_chatbot_widget_memory(monkeypatch):
    class _FakeOllamaResponse:
        def __init__(self, payload_dict):
            self._data = json.dumps(payload_dict).encode("utf-8")

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=180: _FakeOllamaResponse(
            {"message": {"content": "EHF-faktura matches i 3 steg mot ordre og varemottak."}}
        ),
    )

    at = _run_app()
    assert not at.exception
    assert len(at.session_state["popup_messages"]) == 1

    at.chat_input(key="popup_chat_input_v30").set_value(
        "Hva er reglene for EHF-faktura og 3-veismatching i Xledger?"
    ).run()
    assert not at.exception
    msgs = at.session_state["popup_messages"]
    assert len(msgs) == 3
    assert msgs[1]["role"] == "user"
    assert msgs[2]["role"] == "assistant"
    assert "3 steg" in msgs[2]["content"]
