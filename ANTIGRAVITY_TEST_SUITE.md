# 🚀 Anti-Gravity Test Suite & Brukertest-protokoll
## UiA Kontorassistent v30 — Arbeidsstasjon for Statlig Økonomistyring

> **Dokumentstatus:** Aktiv Test- & Utviklingsspesifikasjon (v30)  
> **System Under Test (SUT):** `rag_app.py` (UiA Kontorassistent v30)  
> **Målgruppe:** Saksbehandlere, controllere, BDM-holdere og økonomiingeniører ved Universitetet i Agder (UiA)  
> **Standard:** Anti-Gravity Zero-Defect Framework (Multi-LLM, RAG Precision & Resilient Streamlit Architecture)

---

## 📑 Innholdsfortegnelse
1. [🎯 Formål & Systemoversikt](#-formål--systemoversikt)
2. [📋 Brukertest-scenarier (UAT Test Protocols)](#-brukertest-scenarier-uat-test-protocols)
   - [Test 1: 🏠 Hjem & Dashbord Navigasjon](#test-1--hjem--dashbord-navigasjon)
   - [Test 2: 🔍 RAG-Søk, Gemini 3.1 Flash Lite & Eksporter](#test-2--rag-søk-gemini-31-flash-lite--eksporter)
   - [Test 3: ⚙️ P2P, MVA-Korreksjon & Lønnsavstemming](#test-3--p2p-mva-korreksjon--lønnsavstemming)
   - [Test 4: ⚖️ Balanseavstemming (§ 3.3.6) & EU-Kalkulator](#test-4--balanseavstemming--336--eu-kalkulator)
   - [Test 5: 🚀 Xledger 2027 Datavask & Case-Quiz](#test-5--xledger-2027-datavask--case-quiz)
   - [Test 6: 💬 Pop-up Chatbot Widget & Kontekstminne](#test-6--pop-up-chatbot-widget--kontekstminne)
3. [🧪 Edge Case & Feilhåndteringsmatrise (Stress Testing)](#-edge-case--feilhåndteringsmatrise-stress-testing)
4. [💡 Implementerte Forbedringer (Enhancements v1–v30)](#-implementerte-forbedringer-enhancements-v1v30)
5. [🚀 CI/CD, Deployment & Automatisert Testkjøring](#-cicd-deployment--automatisert-testkjøring)

---

## 🎯 Formål & Systemoversikt

**UiA Kontorassistent** er en spesialbygd digital assistent for statlig økonomistyring ved Universitetet i Agder. Applikasjonen kombinerer **hybrid-søk (Vektordensitet + BM25)** i UiAs regelverk og håndbøker med **Multi-LLM støtte** (Google Gemini, Ollama, OpenAI, Anthropic Claude).

Dette Anti-Gravity testdokumentet har som formål å sikre **100 % feilfri drift (Zero-Defect Standard)**, verifisere at alle interaktive UI-elementer og callbacks fungerer uten krash, samt dokumentere de nyeste forbedringene i applikasjonen.

---

## 📋 Brukertest-scenarier (UAT Test Protocols)

### Test 1: 🏠 Hjem & Dashbord Navigasjon
* **Testmål:** Verifisere at de interaktive snarveisknappene navigerer direkte til riktig modul via `on_click` callbacks uten `StreamlitWidgetAlreadyInstantiatedError`.
* **Testskritt:**
  1. Start appen og velg modulgruppe `🏠 Hjem & Dashbord`.
  2. Klikk på knappen `🚀 Åpne Regnskapssøk` under *🔍 RAG Regnskapssøk*.
  3. Klikk på `🚀 Åpne Lønnsmodul` under *💸 A-Melding & Lønn*.
  4. Klikk på `🚀 Åpne MVA & Bilag` under *🧾 MVA & Korreksjon*.
  5. Klikk på `🚀 Åpne E-postgenerator` under *✉️ Fakultetstøtte*.
* **Forventet resultat:**  
  - Siden rendres umiddelbart og bytter modulgruppe i sidemenyen uten feilmeldinger.  
  - Systemstatus-metrikkene (Søkbare segmenter, AI-motor, Neste periodefrist, Xledger mål-år) viser korrekte oppdaterte tall.

---

### Test 2: 🔍 RAG-Søk, Gemini 3.1 Flash Lite & Eksporter
* **Testmål:** Teste hybrid RAG-søk med kildehenvisninger, Gemini 3.1 Flash Lite og nedlasting av Word/Excel-rapporter.
* **Testskritt:**
  1. Velg modulgruppe `🔍 Oppslag & Veiledning` og gå til fane 1 `🔍 RAG-Søk & Rutineoppslag`.
  2. Velg forhåndsdefinert spørsmål: *"🛒 P2P: Hva er terskelverdiene og reglene for innkjøp og avrop på rammeavtaler ved UiA?"*.
  3. Velg AI-motor `✨ Google Gemini (Sky-API)` i sidemenyen og velg modell `Gemini Flash Lite (Lav kostnad)`.
  4. Skriv inn spørsmålet og trykk [Enter].
  5. Verifiser kildeutdragene og det AI-genererte svaret.
  6. Klikk på knappene `📄 Last ned Word-rapport (.docx)` og `📊 Last ned Excel-kildeliste (.xlsx)`.
* **Forventet resultat:**  
  - Gemini 3.1 Flash Lite returnerer et strukturert svar på norsk med kildehenvisninger.  
  - Word- og Excel-filene genereres og lastes ned uten korrupsjon.

---

### Test 3: ⚙️ P2P, MVA-Korreksjon & Lønnsavstemming
* **Testmål:** Verifisere internkontrolltabeller, automatisk storneringsgenerator og A-meldingssjekkliste.
* **Testskritt:**
  1. Velg modulgruppe `⚙️ Daglig Drift & Kontroll`.
  2. Fane 1 (*🛒 P2P & EHF*): Sjekk at `P2P_WORKFLOW_MATRIS` tabellen vises med alle 6 faser uten `NameError`.
  3. Fane 2 (*🧾 MVA & Bilag*): Fyll ut feilført beløp (f.eks. kr 45 000), feil konto/prosjekt og trykk `📋 Generer Storneringsforslag`.
  4. Fane 3 (*💸 Lønnsavstemming*): Klikk `📥 Last inn demo-data for Lønnsavstemming`.
* **Forventet resultat:**  
  - Storneringsgeneratoren viser korrekte posteringer (debet/kredit) iht. SRS 3 og to-stegs feilretting.  
  - Demo-data for A-melding (A07) og Hovedbok (konto 2700, 2740, 5800) vises i oversiktlige tabeller.

---

### Test 4: ⚖️ Balanseavstemming (§ 3.3.6) & EU-Kalkulator
* **Testmål:** Teste avstemmingsmotoren og Horizon Europe dagsatsberegner.
* **Testskritt:**
  1. Velg modulgruppe `⚖️ Periode- & Balanseavstemming`.
  2. Fane 1 (*⚖️ Avstemming*): Klikk `📥 Last inn demo-data (Hovedbok vs. Bank)`.
  3. Fane 2 (*🇪🇺 BOA & EU*): Endre *Årslønn i NOK* til `900 000` og *Registrerte timer* til `50`.
  4. Fane 3 (*📅 Årshjul*): Sjekk at `SCHEDULE_DATA` tabellen viser alle 8 rapporteringsfrister.
* **Forventet resultat:**  
  - Balanseavstemmingsmotoren beregner automatisk differansen mellom Fil A og Fil B.  
  - EU-kalkulatoren beregner dagsats ($Årslønn / 215$) og timesats ($Dagsats / 7.5$) med eksakt refusjonsbeløp.

---

### Test 5: 🚀 Xledger 2027 Datavask & Case-Quiz
* **Testmål:** Verifisere masterdata-duplikatsøk og 5-spørsmåls case-quiz.
* **Testskritt:**
  1. Velg modulgruppe `🚀 Fremtid & Kompetanse`.
  2. Fane 1 (*🔄 Xledger 2027*): Klikk `📥 Last inn demo-data for Masterdata Datavask`.
  3. Fane 2 (*🎯 Case-Quiz*): Klikk `🎲 Generer Nytt Sjekk-spørsmål`, velg et svaralternativ og klikk `Sjekk Svar`.
* **Forventet resultat:**  
  - Duplikatsøket avdekker leverandører med samme Org.Nr.  
  - Quizen roterer feilfritt mellom spørsmålene og viser fasit med juridisk/regnskapsmessig begrunnelse.

---

### Test 6: 💬 Pop-up Chatbot Widget & Kontekstminne
* **Testmål:** Teste den flytende popover chat-botten øverst i grensesnittet.
* **Testskritt:**
  1. Klikk på knappen `💬 Pop-up Chatbot Assistent` øverst til høyre.
  2. Skriv inn spørsmålet: *"Hva er reglene for EHF-faktura og 3-veismatching i Xledger?"*.
  3. Trykk [Enter].
* **Forventet resultat:**  
  - Chatbotten slår opp i vektordatabasen, henter relevante utdrag og svarer direkte i pop-up vinduet uten feil.

---

## 🧪 Edge Case & Feilhåndteringsmatrise (Stress Testing)

| Feilscenario / Stress-Test | Beskrivelse | Beskyttelsesmekanisme i v30 | Status |
| :--- | :--- | :--- | :--- |
| **Mangler API-nøkkel** | Bruker velger Gemini / OpenAI uten å skrive nøkkel | Automatisk sjekk mot `st.secrets["GEMINI_API_KEY"]` med vennlig advarsel i UI | 🟢 PASSERT |
| **Mangler Lokal Vektor-DB** | Første oppstart uten indeksert ChromaDB | Dynamisk fallback til `./data` og knapp for å re-indeksere uten krash | 🟢 PASSERT |
| **Streamlit Widget Collision** | Endring av `session_state` etter at widget rendres | Implementert `on_click` callbacks (`set_nav_category`) før render | 🟢 PASSERT |
| **Missing Variable (NameError)** | Udefinerte tabellvariabler ved fanebytte | Globale variabler (`P2P_WORKFLOW_MATRIS`, `SCHEDULE_DATA`, `QUIZ_QUESTIONS`) | 🟢 PASSERT |
| **UnboundLocalError** | `get_ai_response` kalt før definisjon | Modulinnstillinger og AI-funksjoner defineres øverst i `main()` | 🟢 PASSERT |

---

## 💡 Implementerte Forbedringer (Enhancements v1–v30)

- [x] **v1–v15:** Grunnleggende Streamlit RAG-pipeline, PyPDF2/Pandoc ekstraksjon og ChromaDB hybrid-søk.
- [x] **v16:** UX/UI redesign med 5 strukturerte modulgrupper og custom UiA-profilering.
- [x] **v17:** Hovedmeny flyttet øverst i venstre sidemeny.
- [x] **v18:** Verifiserte regelverkslenker (DFØ, Lovdata, Altinn) og 12 forhåndsdefinerte fagspørsmål.
- [x] **v19–v20:** Integrasjon av Google Gemini REST API og `gemini-3.1-flash-lite`.
- [x] **v21–v24:** Pop-up Chatbot widget (`st.popover`) og UnboundLocalError reparasjoner.
- [x] **v25–v26:** Fikset `P2P_WORKFLOW_MATRIS` og `SCHEDULE_DATA` udefinerte variabler.
- [x] **v27–v28:** `on_click` callback-navigasjon på Hjem-skjermen for å forhindre Streamlit State-feil.
- [x] **v29:** Verifiserte og oppdaterte eksterne lenker for DFØ Kontoplan, SRS og Lovdata.
- [x] **v30:** Komplett `QUIZ_QUESTIONS` datastruktur og feilfri Case-Quiz modul.

---

## 🚀 CI/CD, Deployment & Automatisert Testkjøring

### 🛠️ GitHub Actions Workflow (`.github/workflows/test.yml`)
```yaml
name: Anti-Gravity Automated Test Suite

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python 3.12
        uses: actions/setup-python@v4
        with:
          python-version: "3.12"
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
      - name: Validate Python Syntax & Imports
        run: |
          python -m py_compile rag_app.py
          python -c "import rag_app as app; print('Module imported successfully!')"
      - name: Run Automated Test Suite
        run: |
          pytest -v tests/test_rag_app.py
```

### 💻 Lokal Testkjøring i PowerShell
```powershell
# 1. Valider at koden kompilerer uten syntaksfeil
python -m py_compile rag_app.py

# 2. Kjør automatiserte enhets- og AppTest-tester
pytest -v tests/test_rag_app.py

# 3. Start applikasjonen lokalt for brukertest
streamlit run rag_app.py
```
