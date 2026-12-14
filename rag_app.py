import os
import glob
import re
import math
from collections import Counter
import io
import json
import urllib.request
import pandas as pd
import streamlit as st

# --- IMPORTS FOR VECTOR DB & BM25 ---
try:
    from sentence_transformers import SentenceTransformer
    import chromadb
    HAS_VECTOR_LIBS = True
except ImportError:
    HAS_VECTOR_LIBS = False

# Loaders
try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import docx
except ImportError:
    docx = None

try:
    import pptx
except ImportError:
    pptx = None

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None


# --- OLLAMA LOCAL AI INTEGRATION ---

# --- GOOGLE GEMINI & CLAUDE AI INTEGRATION ---

def generate_gemini_chat(prompt, api_key, model="gemini-3.1-flash-lite", host="https://generativelanguage.googleapis.com", system_instruction=None):
    """Kaller Google Gemini REST API (https://generativelanguage.googleapis.com) med API-nøkkel."""
    if not api_key or not api_key.strip():
        try:
            import streamlit as st
            api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
        except Exception:
            api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key or not api_key.strip():
        raise ValueError("Vennligst oppgi en gyldig Google Gemini API-nøkkel i sidemenyen eller i st.secrets / GEMINI_API_KEY.")
        
    clean_model = model.strip()
    if not clean_model.startswith('models/'):
        clean_model = f'models/{clean_model}'
        
    url = f"{host.rstrip('/')}/v1beta/{clean_model}:generateContent?key={api_key.strip()}"
    
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}]
    }
    
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction.strip()}]}
        
    try:
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=120) as response:
            res_data = json.loads(response.read().decode('utf-8'))
            candidates = res_data.get('candidates', [])
            if candidates:
                parts = candidates[0].get('content', {}).get('parts', [])
                if parts:
                    return parts[0].get('text', '')
            return ''
    except Exception as e:
        raise RuntimeError(f"Gemini API-feil (Sjekk API-nøkkel og modell '{model}'): {e}")


def generate_claude_chat(prompt, api_key, model="claude-3-5-sonnet-20241022", system_instruction=None):
    """Kaller Anthropic Claude REST API med API-nøkkel."""
    if not api_key or not api_key.strip():
        raise ValueError("Vennligst oppgi en gyldig Anthropic Claude API-nøkkel i sidemenyen.")
        
    url = "https://api.anthropic.com/v1/messages"
    payload = {
        "model": model.strip(),
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": prompt}]
    }
    if system_instruction:
        payload["system"] = system_instruction.strip()
        
    try:
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={
            'Content-Type': 'application/json',
            'x-api-key': api_key.strip(),
            'anthropic-version': '2023-06-01'
        }, method='POST')
        with urllib.request.urlopen(req, timeout=120) as response:
            res_data = json.loads(response.read().decode('utf-8'))
            content_blocks = res_data.get('content', [])
            if content_blocks:
                return content_blocks[0].get('text', '')
            return ''
    except Exception as e:
        raise RuntimeError(f"Claude API-feil (Sjekk API-nøkkel og modell '{model}'): {e}")


def generate_ollama_chat(prompt, model="llama3.1:latest", host="http://localhost:11434", system_instruction=None):
    """Kaller lokalt Ollama API (http://localhost:11434) for 100% privat, lokal RAG."""
    url = f"{host.rstrip('/')}/api/chat"
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})
    
    payload = {
        "model": model,
        "messages": messages,
        "stream": False
    }
    
    try:
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=180) as response:
            res_data = json.loads(response.read().decode('utf-8'))
            return res_data.get('message', {}).get('content', '')
    except Exception as e:
        raise RuntimeError(f"Ollama-feil (sjekk om 'ollama serve' kjører på {host}): {e}")


# --- SIMPLE BM25 SEARCH ENGINE ---

class SimpleBM25:
    """Enkel og effektiv BM25-implementasjon for hybrid-søk uten eksterne avhengigheter."""
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_len = []
        self.avg_doc_len = 0
        self.doc_freqs = []
        self.idf = {}
        self.corpus_size = 0
        self.documents = []

    def _tokenize(self, text):
        text = text.lower()
        tokens = re.findall(r'\b[a-zæøå0-9\-]+\b', text)
        return tokens

    def fit(self, corpus):
        self.documents = corpus
        self.corpus_size = len(corpus)
        self.doc_len = []
        self.avg_doc_len = 0
        self.doc_freqs = []
        self.idf = {}
        if self.corpus_size == 0:
            return
        
        total_len = 0
        df = Counter()
        
        for doc in corpus:
            tokens = self._tokenize(doc)
            self.doc_len.append(len(tokens))
            total_len += len(tokens)
            
            unique_tokens = set(tokens)
            for token in unique_tokens:
                df[token] += 1
                
        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 1
        
        for token, freq in df.items():
            self.idf[token] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def get_scores(self, query):
        query_tokens = self._tokenize(query)
        scores = [0.0] * self.corpus_size
        
        for token in query_tokens:
            if token not in self.idf:
                continue
            idf = self.idf[token]
            
            for doc_idx, doc in enumerate(self.documents):
                tokens = self._tokenize(doc)
                freq = tokens.count(token)
                if freq == 0:
                    continue
                
                doc_l = self.doc_len[doc_idx]
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * (doc_l / self.avg_doc_len))
                scores[doc_idx] += idf * (numerator / denominator)
                
        return scores


# --- DOCUMENT EXTRACTION HELPERS ---

def extract_text_from_pdf(filepath):
    pages = []
    if pypdf is None:
        return pages
    try:
        reader = pypdf.PdfReader(filepath)
        for idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"page": idx + 1, "text": text.strip()})
    except Exception as e:
        st.warning(f"Kunne ikke lese PDF {os.path.basename(filepath)}: {e}")
    return pages

def extract_text_from_docx(filepath):
    if docx is None:
        return []
    try:
        doc = docx.Document(filepath)
        full_text = []
        for p in doc.paragraphs:
            if p.text.strip():
                full_text.append(p.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_str = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
                if row_str:
                    full_text.append(row_str)
        text = "\n".join(full_text)
        return [{"page": 1, "text": text}] if text else []
    except Exception as e:
        st.warning(f"Kunne ikke lese DOCX {os.path.basename(filepath)}: {e}")
        return []

def extract_text_from_xlsx(filepath):
    chunks = []
    try:
        excel_file = pd.ExcelFile(filepath)
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(filepath, sheet_name=sheet_name)
            if not df.empty:
                text = f"Fane/Ark: {sheet_name}\n" + df.to_string(index=False)
                chunks.append({"page": sheet_name, "text": text})
    except Exception as e:
        st.warning(f"Kunne ikke lese Excel {os.path.basename(filepath)}: {e}")
    return chunks

def extract_text_from_pptx(filepath):
    if pptx is None:
        return []
    chunks = []
    try:
        prs = pptx.Presentation(filepath)
        for idx, slide in enumerate(prs.slides):
            slide_text = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text.append(shape.text.strip())
            text = "\n".join(slide_text)
            if text:
                chunks.append({"page": f"Slide {idx + 1}", "text": text})
    except Exception as e:
        st.warning(f"Kunne ikke lese PPTX {os.path.basename(filepath)}: {e}")
    return chunks

def extract_text_from_html(filepath):
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if BeautifulSoup:
            soup = BeautifulSoup(content, "html.parser")
            text = soup.get_text(separator="\n")
        else:
            text = re.sub(r'<[^>]+>', ' ', content)
        return [{"page": 1, "text": text.strip()}] if text.strip() else []
    except Exception as e:
        st.warning(f"Kunne ikke lese HTML {os.path.basename(filepath)}: {e}")
        return []

def extract_text_from_md_txt(filepath):
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return [{"page": 1, "text": text.strip()}] if text.strip() else []
    except Exception as e:
        st.warning(f"Kunne ikke lese tekstfil {os.path.basename(filepath)}: {e}")
        return []


def load_all_documents(folder_path):
    all_chunks = []
    files = [f for f in glob.glob(os.path.join(folder_path, "*")) if os.path.isfile(f)]

    if not files:
        return all_chunks

    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, filepath in enumerate(files):
        fname = os.path.basename(filepath)
        ext = os.path.splitext(fname)[1].lower()
        
        status_text.text(f"Prosesserer fil ({i+1}/{len(files)}): {fname}")
        progress_bar.progress((i + 1) / len(files))
        
        extracted = []
        if ext == ".pdf":
            extracted = extract_text_from_pdf(filepath)
        elif ext == ".docx":
            extracted = extract_text_from_docx(filepath)
        elif ext == ".xlsx":
            extracted = extract_text_from_xlsx(filepath)
        elif ext == ".pptx":
            extracted = extract_text_from_pptx(filepath)
        elif ext in [".html", ".htm"]:
            extracted = extract_text_from_html(filepath)
        elif ext in [".md", ".txt"]:
            extracted = extract_text_from_md_txt(filepath)
        
        for item in extracted:
            all_chunks.append({
                "filename": fname,
                "filepath": filepath,
                "page_or_section": str(item["page"]),
                "text": item["text"]
            })
            
    status_text.text(f"Ferdig! Importerte {len(all_chunks)} segmenter fra {len(files)} filer.")
    return all_chunks


def smart_chunk_text(text, chunk_size=250, overlap=50):
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = []
    current_word_count = 0
    
    for p in paragraphs:
        p_words = p.split()
        if not p_words:
            continue
            
        if current_word_count + len(p_words) <= chunk_size:
            current_chunk.append(p)
            current_word_count += len(p_words)
        else:
            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
            if len(p_words) > chunk_size:
                start = 0
                while start < len(p_words):
                    end = start + chunk_size
                    chunks.append(" ".join(p_words[start:end]))
                    start += (chunk_size - overlap)
                current_chunk = []
                current_word_count = 0
            else:
                current_chunk = [p]
                current_word_count = len(p_words)
                
    if current_chunk:
        chunks.append("\n\n".join(current_chunk))
        
    return chunks if chunks else [text]


# --- VECTOR DB & EMBEDDINGS ---

@st.cache_resource
def get_embedding_model():
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    return SentenceTransformer(model_name)

def build_vector_db(folder_path, db_dir):
    if not HAS_VECTOR_LIBS:
        st.error("Påkrevde biblioteker (chromadb, sentence-transformers) mangler.")
        return None
    
    st.info("Starter skanning og indeksering av dokumenter...")
    raw_docs = load_all_documents(folder_path)
    
    if not raw_docs:
        st.warning("Ingen tekst kunne ekstraheres fra mappen.")
        return None
    
    model = get_embedding_model()
    
    client = chromadb.PersistentClient(path=db_dir)
    try:
        client.delete_collection("statlig_okonomi_v30")
    except Exception:
        pass
    
    collection = client.create_collection("statlig_okonomi_v30", metadata={"hnsw:space": "cosine"})
    
    documents, metadatas, ids = [], [], []
    
    doc_id = 0
    for doc in raw_docs:
        text_chunks = smart_chunk_text(doc["text"], chunk_size=250, overlap=50)
        for chunk_idx, chunk in enumerate(text_chunks):
            doc_id += 1
            chunk_id = f"doc_{doc_id}"
            documents.append(chunk)
            metadatas.append({
                "filename": doc["filename"],
                "page": doc["page_or_section"],
                "chunk_idx": chunk_idx
            })
            ids.append(chunk_id)
            
    st.info(f"Genererer presise embeddings for {len(documents)} tekst-chunks...")
    embeddings = model.encode(documents, show_progress_bar=False).tolist()
    
    batch_size = 100
    for i in range(0, len(documents), batch_size):
        collection.add(
            documents=documents[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
            ids=ids[i:i+batch_size]
        )
        
    st.success(f"Vektor-database v30 bygget! Totalt {len(documents)} presise søkbare segmenter.")
    return collection


# --- NORWEGIAN SYNONYM EXPANSION ---

SYNONYM_MAP = {
    "terskelverdi": ["terskelverdi", "terskelverdier", "terskelverdiene", "beløpsgrense", "beløpsgrenser", "anskaffelsesgrense", "200 000", "500 000", "1 630 000"],
    "bdm": ["bdm", "budsjettdisponeringsmyndighet", "disponeringsmyndighet", "fullmakt", "skriftlig delegering"],
    "p2p": ["p2p", "purchase-to-pay", "bestilling til betaling", "fakturabehandling", "treveismatching", "mottakskontroll", "ehf", "peppol"],
    "ehf": ["ehf", "peppol", "peppol bis billing", "elektronisk handelsformat", "elma", "aksesspunkt", "faktura i staten"],
    "srs": ["srs", "statlige regnskapsstandarder", "srs 9", "srs 10", "srs 3", "srs 25", "kontoplan", "r-102"],
    "agio": ["agio", "disagio", "valuta", "valutagevinst", "valutatap", "kursendring", "euro"],
    "cfs": ["cfs", "certificate on the financial statements", "revisjonsattestasjon", "horisont europa", "430 000 eur"],
    "mva": ["mva", "merverdiavgift", "omvendt avgiftsplikt", "snudd avregning", "mva-kompensasjon", "25%"],
    "korreksjon": ["korreksjon", "korreksjonsbilag", "stornere", "stornering", "srs 3", "feilretting", "ompostering"],
    "avstemming": ["avstemming", "balanseavstemming", "bankavstemming", "reskontroavstemming", "uavstemt", "reconciliation", "bestemmelsene 3.3.6"],
    "kontoplan": ["kontoplan", "statens kontoplan", "r-102", "kontoklasse", "arts-konto", "kontoklasser"],
    "xledger": ["xledger", "unit4", "ubw", "systembytte", "ERP-system", "2027", "migrering", "masterdata"],
    "lønn": ["lønn", "lønnsavstemming", "lønnsarbeid", "a-melding", "a07", "a08", "skattetrekk", "arbeidsgiveravgift", "aga", "konto 2700", "konto 2740", "konto 5800", "konto 580", "nav", "nav-refusjon", "sykepengerefusjon", "spk", "feriepenger", "timeliste", "faste og variable ytelser", "srs 25"],
    "a-melding": ["a-melding", "a07", "a08", "skattetrekk", "arbeidsgiveravgift", "aga", "altinn", "skatteetaten"]
}

def expand_query(query_text):
    tokens = query_text.lower().split()
    expanded = list(tokens)
    for t in tokens:
        clean_t = re.sub(r'[^\w\s]', '', t)
        if clean_t in SYNONYM_MAP:
            expanded.extend(SYNONYM_MAP[clean_t])
    return " ".join(dict.fromkeys(expanded))


# --- DATA TABLES & SCHEDULES ---


PAYROLL_CHECKLIST = [
    {
        "Konto / Postering": "💰 Skattetrekk (Konto 2700 / Skattekonto)",
        "Frekvens": "Månedlig / Per Termin",
        "Krav iht. SRS 25 & Bestemmelsene § 3.3.6": "Bokført skattetrekk i Hovedbok skal stemme overens med innrapportert skattetrekk på A-meldingen (A07) fra Altinn. Månedlig innbetaling til skattekonto avstemmes.",
        "Dokumentasjonskrav": "A-melding A07/A08 avstemmingsrapport, Hovedboksutskrift konto 2700, Kvittering for innbetaling."
    },
    {
        "Konto / Postering": "🏢 Arbeidsgiveravgift / AGA (Konto 2740)",
        "Frekvens": "Månedlig / Per Termin",
        "Krav iht. SRS 25 & Bestemmelsene § 3.3.6": "Beregnet AGA i Hovedbok avstemmes mot A-meldingens beregnede avgift per sone. Sjekk at frikort, skattefrie ytelser og refusjoner er korrekt fratrukket.",
        "Dokumentasjonskrav": "A-melding terminrapport, Beregningsgrunnlag for AGA fra lønnssystemet, Hovedbok konto 2740."
    },
    {
        "Konto / Postering": "💼 Bruttolønn & Ytelser (Konto 5000 - 5290)",
        "Frekvens": "Månedlig",
        "Krav iht. SRS 25": "Akkumulert bruttolønn, faste/variable tillegg, overtid og diett i Hovedbok avstemmes mot Lønnsjournal og A-meldingens samlede inntektsrapportering.",
        "Dokumentasjonskrav": "Månedlig lønnsjournal, A07 sammerammende rapport, Hovedbokstotaler Klasse 5."
    },
    {
        "Konto / Postering": "🏥 NAV Sykepenge- & Foreldrepengerefusjon (Konto 5800)",
        "Frekvens": "Månedlig / Løpende",
        "Krav iht. SRS 25 & UiA-Rutine": "Søkte K27-refusjoner hos NAV avstemmes mot innbetalt beløp på bankkonto 1920/1960 og kredittering på konto 5800 Refusjon av sykepenger. Avvik/avslag følges opp.",
        "Dokumentasjonskrav": "NAV refusjonsliste / Altinn K27-vedtak, Kontoutskrift bank, Hovedbok konto 5800."
    },
    {
        "Konto / Postering": "🏖️ Feriepengeavsetning (Konto 2940 / 5290)",
        "Frekvens": "Månedlig / Årsavslutning",
        "Krav iht. SRS 25 & Ferieloven": "Opptjente feriepenger beregnes og avsettes månedlig. Ved årsavslutning avstemmes samlet feriepengeforpliktelse per ansatt pluss tilhørende AGA på konto 2940.",
        "Dokumentasjonskrav": "Feriepengeliste per ansatt fra lønnssystemet, Avstemmingsskjema for feriepenger og AGA."
    },
    {
        "Konto / Postering": "🏛️ SPK Pensjonsinnskudd (Konto 5420)",
        "Frekvens": "Månedlig",
        "Krav iht. SRS 25": "Arbeidsgivers og ansattes pensjonsinnskudd til Statens Pensjonskasse (SPK) avstemmes mot SPK-faktura og rapportert medlemsmasse.",
        "Dokumentasjonskrav": "SPK medlemsliste, Månedlig premiefaktura fra SPK, Hovedbok konto 5420."
    }
]

RECONCILIATION_CHECKLIST = [
    {"Konto / Område": "🏦 Bankinnskudd (Konto 192 / 196)", "Frekvens": "Månedlig", "Krav § 3.3.6": "Saldo i hovedbok avstemmes mot kontoutskrift fra Norges Bank / statens konsernkontoordning. Spesifisere åpne poster.", "Vedlegg": "Kontoutskrift, avstemmingsskjema, åpne poster i bank."},
    {"Konto / Område": "👥 Reskontro Kundefordringer (Konto 150)", "Frekvens": "Månedlig", "Krav § 3.3.6": "Sum åpen reskontro avstemmes mot hovedbok. Aldersfordelt saldoliste gjennomgås for tap på fordringer.", "Vedlegg": "Aldersfordelt kundesaldoliste, avviksnotat."},
    {"Konto / Område": "🛒 Reskontro Leverandørgjeld (Konto 240)", "Frekvens": "Månedlig", "Krav § 3.3.6": "Sum åpen leverandørreskontro samsvarer med hovedbok. Sjekk ubenyttede kreditnotat.", "Vedlegg": "Aldersfordelt leverandørsaldoliste."},
    {"Konto / Område": "📊 BOA-tilskudd & Forskudd (Konto 218)", "Frekvens": "Tertialvis", "Krav § 3.3.6 & SRS 10": "Mottatt forhåndsbetaling i Bidragsforskning avstemmes mot påløpte uspesifiserte prosjektkostnader.", "Vedlegg": "Prosjektvis avstemmingsrapport fra BOA-modulen."},
    {"Konto / Område": "🇪🇺 EU-Gjennomstrømning (Konto 250)", "Frekvens": "Månedlig", "Krav § 3.3.6 & SRS 10": "Gjeld ved koordinatorrolle i EU-prosjekter avstemmes. Partneres midler skal ALDRI resultatføres.", "Vedlegg": "Prosjektspesifikk oppstilling over EU-transjer per partner."},
    {"Konto / Område": "💰 Skattetrekk & AGA (Konto 270 / 274)", "Frekvens": "Termin (2.mnd)", "Krav § 3.3.6": "Skyldig skattetrekk og AGA avstemmes mot A-melding og skattekonto.", "Vedlegg": "A-melding avstemmingsrapport (A07/A08) mot hovedbok."},
    {"Konto / Område": "🏥 Sykepengerefusjon NAV (Konto 580)", "Frekvens": "Månedlig", "Krav SRS 25": "Krav sendt NAV avstemmes mot innbetalt refusjon og utbetalt lønn i sykemeldingsperioder.", "Vedlegg": "NAV refusjonsoppstilling og hovedbokskonto 580."}
]


P2P_WORKFLOW_MATRIS = [
    {
        "Fase": "Fase 1: Behov & Avrop",
        "Aktivitet": "Sjekke om avrop kan skje på eksisterende rammeavtale. Vurdere terskelverdi (200k/500k kr).",
        "Krav iht. Reglement & UiA-Policy": "Forhåndsgodkjenning fra BDM-forvalter før innkjøpsavtale inngås.",
        "Ansvarlig": "Bestiller / Enhetsleder"
    },
    {
        "Fase": "Fase 2: Bestilling & Kontrakt",
        "Aktivitet": "Utsendelse av EHF Ordering eller godkjent innkjøpsordre til leverandør.",
        "Krav iht. Reglement & UiA-Policy": "Korrekt kontering (konto, prosjekt, delprosjekt) og BDM-sjekk.",
        "Ansvarlig": "Innkjøper / Bestiller"
    },
    {
        "Fase": "Fase 3: Varemottak",
        "Aktivitet": "Registrere mottatte varer/tjenester elektronisk i innkjøpssystemet.",
        "Krav iht. Reglement & UiA-Policy": "Faktisk verifikasjon jf. Bestemmelsene § 2.5 (mottakskontroll).",
        "Ansvarlig": "Attestant / Varemottaker"
    },
    {
        "Fase": "Fase 4: Fakturamottak (EHF)",
        "Aktivitet": "Mottak av EHF 3.0 / Peppol BIS Billing i aksesspunkt med automatisk 3-veismatching.",
        "Krav iht. Reglement & UiA-Policy": "Automatisk matching mot ordre og varemottak. Avvik sperres.",
        "Ansvarlig": "System / Regnskap"
    },
    {
        "Fase": "Fase 5: Attestasjon & Kontering",
        "Aktivitet": "Faglig og matematisk kontroll av faktura, MVA-beregning (snudd avregning ved utland) og art.",
        "Krav iht. Reglement & UiA-Policy": "Attestant bekrefter at leveransen er i samsvar med avtale.",
        "Ansvarlig": "Attestant (Faglig ansvarlig)"
    },
    {
        "Fase": "Fase 6: BDM-Godkjenning & Utbetaling",
        "Aktivitet": "Endelig BDM-godkjenning, remittering til bank og bokføring i hovedbok.",
        "Krav iht. Reglement & UiA-Policy": "To-manns-prinsippet: BDM skal være en annen enn attestant. Egenattestasjon forbudt.",
        "Ansvarlig": "BDM-forvalter / Regnskap"
    }
]

XLEDGER_WORKFLOW_MAP = [
    {
        "Prosess": "🛒 P2P & EHF Fakturamatching",
        "Unit4 (Nåværende)": "Faktura mottas i EHF, godkjennes i UBW workflow, manuell matching mot innkjøpsordre.",
        "Xledger (2027)": "Helautomatisert 3-veismatching direkte i skyen. Avvik utløser automatisk sperre for utbetaling.",
        "Kontrollpunkt ved UiA": "Attestant må verifisere varemottak elektronisk før Xledger frigjør fakturaen til BDM-godkjenning."
    },
    {
        "Prosess": "✍️ BDM & Attestasjon (Funksjonsskille)",
        "Unit4 (Nåværende)": "Fullmakter styres i UBW brukeradministrator. Fare for manuell overstyring ved fravær.",
        "Xledger (2027)": "Strenge automatiske regeltilpassede BDM-matriser. Egenattestasjonssperre er innebygd i kjernen.",
        "Kontrollpunkt ved UiA": "Sikre at skriftlig videredelegering fra Universitetsdirektøren lagres i Xledger-rollene."
    },
    {
        "Prosess": "⚖️ Automatisk Balanseavstemming",
        "Unit4 (Nåværende)": "Manuelle avstemmingsark i Excel mot hovedbok, bank og reskontro.",
        "Xledger (2027)": "Innebygde avstemmingsdashbord med automatisk kilde-til-hovedbok konsistenssjekk.",
        "Kontrollpunkt ved UiA": "Månedlig avstemming av kontoklasse 1-8 og R-102 rapportering til DFØ."
    }
]

YEAR_SCHEDULE_DATA = [
    {"Frist": "15. desember", "Aktivitet": "Vedtaksbehandling av Internt Budsjett for kommende år i Universitetsstyret", "Ansvarlig": "Universitetsstyret / Økonomidirektør", "Kategori": "Budsjett"},
    {"Frist": "31. desember", "Aktivitet": "Skjæringsdag for påløpte kostnader, timelister, varemottak og valutakurs (Norges Bank)", "Ansvarlig": "Alle enheter / Controller", "Kategori": "Årsavslutning"},
    {"Frist": "15. januar", "Aktivitet": "Mottak av årlig Tildelingsbrev fra KD. Balanseavstemming per 31.12 fullføres.", "Ansvarlig": "Økonomiavd. / BAO-leder", "Kategori": "Styring"},
    {"Frist": "31. januar", "Aktivitet": "Avslutning av hovedbok, SRS-omkontering, periodisering, feriepengeavsetning og tapsavsetning (konto 786)", "Ansvarlig": "Regnskapssjef / Controller", "Kategori": "Regnskap"},
    {"Frist": "15. februar", "Aktivitet": "Endelig oversendelse av Årsregnskap med noter til Kunnskapsdepartementet og DFØ", "Ansvarlig": "Universitetsdirektør / Regnskapssjef", "Kategori": "Rapportering"},
    {"Frist": "15. mars", "Aktivitet": "Oversendelse og publisering av komplett Årsrapport (Del I–VI) til KD og Riksrevisjonen", "Ansvarlig": "Universitetsstyret / Direktør", "Kategori": "Rapportering"},
    {"Frist": "1. mai / Tertial 1", "Aktivitet": "T1 Tertialrapportering og avviksanalyse mot periodisert budsjett. Revisjonsberetning publiseres.", "Ansvarlig": "Økonomiseksjonen / Styret", "Kategori": "Tertial"},
    {"Frist": "1. september / Tertial 2", "Aktivitet": "T2 Tertialrapportering, revidert årsprognose og gjennomgang av BOA-risikomatrise", "Ansvarlig": "Økonomiseksjonen / Styret", "Kategori": "Tertial"}
]

SCHEDULE_DATA = YEAR_SCHEDULE_DATA


QUIZ_QUESTIONS = [
    {
        "Spørsmål": "En forsker ved UiA har bestilt laboratorieutstyr til kr 450 000 uten forutgående innkjøpsavrop eller attestasjon. Hvilke internkontrollprinsipper har blitt brutt?",
        "Alternativer": [
            "Kun MVA-oppgavefristen har blitt brutt.",
            "To-manns-prinsippet og forutgående BDM-godkjenning jf. Bestemmelsene § 2.5 og Anskaffelsesforskriften.",
            "SRS 25 om ytelser til ansatte.",
            "Ingen regler er brutt så lenge leverandøren har sendt EHF-faktura."
        ],
        "Fasit": "To-manns-prinsippet og forutgående BDM-godkjenning jf. Bestemmelsene § 2.5 og Anskaffelsesforskriften.",
        "Forklaring": "Alle innkjøp skal godkjennes av en person med BDM-fullmakt FØR bestillingen foretas, og attestasjon/varemottak skal gjennomføres av en uavhengig attestant (to-manns-prinsippet)."
    },
    {
        "Spørsmål": "Hva er korrekt regnskapsmessig håndtering iht. SRS 3 dersom det avdekkes at en faktura på kr 35 000 ble ført på feil BOA-prosjekt i forrige periode?",
        "Alternativer": [
            "Slette bilaget fra databasen før perioden stenges.",
            "Endre beløpet i hovedboken manuelt uten bilag.",
            "Opprette et nytt korreksjonsbilag der opprinnelig postering storneres i sin helhet, og ny korrekt bokføring foretas med henvisning til opprinnelig bilagsnummer.",
            "Føre beløpet mot konto 806 Agio."
        ],
        "Fasit": "Opprette et nytt korreksjonsbilag der opprinnelig postering storneres i sin helhet, og ny korrekt bokføring foretas med henvisning til opprinnelig bilagsnummer.",
        "Forklaring": "Iht. SRS 3 og Statens økonomireglement er det forbudt å slette eller overskrive stengte bokføringer. Feilretting må skje via to-stegs storneringsbilag for å ivareta revisjonssporet."
    },
    {
        "Spørsmål": "Hvordan skal mottatte midler fra EU Horizon Europe regnskapsføres når UiA opptrer som koordinator og skal viderefordele midler til eksterne konsortiepartnere?",
        "Alternativer": [
            "Resultatføres i sin helhet som inntekt på konto 340.",
            "Føres utelukkende i balansen på konto 250 (Gjeld ved tilskuddsforvaltning / gjennomstrømmingsmidler) jf. SRS 10 pkt. 23.",
            "Kostnadsføres som lønn på konto 5000.",
            "Bokføres som salg med 25 % utgående MVA."
        ],
        "Fasit": "Føres utelukkende i balansen på konto 250 (Gjeld ved tilskuddsforvaltning / gjennomstrømmingsmidler) jf. SRS 10 pkt. 23.",
        "Forklaring": "Koordinator forvalter partneres midler på vegne av EU. Slike gjennomstrømmingsmidler skal ALDRI resultatføres som UiAs inntekt eller kostnad, men balanseføres på konto 250 til videreutbetaling skjer."
    },
    {
        "Spørsmål": "Hva kjennetegner et BOA-prosjekt som klassifiseres som Oppdragsforskning (SRS 9) sammenlignet med Bidragsforskning (SRS 10)?",
        "Alternativer": [
            "Oppdrag mangler ekstern finansiering.",
            "Ved Oppdrag har finansiøren motytelseskrav (IPR/resultater), det prises til full kostnad inkl. fortjeneste/overhead, og omfattes av merverdiavgiftsreglene.",
            "Bidragsforskning krever alltid salgs-MVA.",
            "Det er ingen forskjell regnskapsmessig."
        ],
        "Fasit": "Ved Oppdrag har finansiøren motytelseskrav (IPR/resultater), det prises til full kostnad inkl. fortjeneste/overhead, og omfattes av merverdiavgiftsreglene.",
        "Forklaring": "SRS 9 (Oppdrag) gjelder ytelse mot ytelse på kommersielle vilkår med MVA-plikt, mens SRS 10 (Bidrag) er tilskuddsfinansiert forskning uten kommersiell motytelse til oppdragsgiver."
    },
    {
        "Spørsmål": "Når UiA kjøper en programvarelisens eller konsulenttjeneste fra en leverandør i utlandet (f.eks. USA eller EU), hvordan skal MVA håndteres?",
        "Alternativer": [
            "Tjenesten er alltid helt fritatt for MVA.",
            "UiA må beregne og bokføre 25 % omvendt MVA (snudd avregning / reverse charge) jf. merverdiavgiftsloven § 3-30.",
            "Leverandøren må fakturere norsk MVA på fakturaen.",
            "MVA føres som en inntekt på konto 3900."
        ],
        "Fasit": "UiA må beregne og bokføre 25 % omvendt MVA (snudd avregning / reverse charge) jf. merverdiavgiftsloven § 3-30.",
        "Forklaring": "Ved kjøp av fjernleverbare tjenester fra utlandet har kjøper i Norge plikt til å beregne og innberette 25 % omvendt MVA."
    }
]


KONTOPLAN_DATA = [
    {"Klasse": "1. Eiendeler", "Konto": "104 / 120", "Navn": "Programvare, IKT & Maskiner", "Beskrivelse": "Varige immaterielle/materielle driftsmidler. Aktiveres iht. SRS 10/SRS 17."},
    {"Klasse": "1. Eiendeler", "Konto": "150", "Navn": "Kundefordringer", "Beskrivelse": "Utestående fordringer på oppdragsforskning (SRS 9) og salg."},
    {"Klasse": "1. Eiendeler", "Konto": "192 / 196", "Navn": "Bankinnskudd & Valutakonto", "Beskrivelse": "Driftskonto i bank og dedikert EUR-valutakonto for EU-prosjekter."},
    {"Klasse": "2. Kapital & Gjeld", "Konto": "218", "Navn": "Ikke-inntektsført tilskudd", "Beskrivelse": "Mottatt forhåndsbetaling i Bidragsforskning (SRS 10). Balanseføres til kostnader påløper."},
    {"Klasse": "2. Kapital & Gjeld", "Konto": "250", "Navn": "Gjeld ved tilskuddsforvaltning", "Beskrivelse": "Gjennomstrømmingsmidler ved EU-koordinatorrolle. Skal IKKE resultatføres."},
    {"Klasse": "2. Kapital & Gjeld", "Konto": "298", "Navn": "Avsetning for forventet tap", "Beskrivelse": "Avsetning i balansen for forventede framtidige kontraktstap på BOA-prosjekter."},
    {"Klasse": "3. Salg & Inntekt", "Konto": "303 / 313", "Navn": "Salgsinntekt Oppdrag (SRS 9)", "Beskrivelse": "Inntektsføring av Oppdragsforskning. Omfattes av MVA-regler og prising til full kost."},
    {"Klasse": "3. Salg & Inntekt", "Konto": "340 / 342", "Navn": "Tilskudd NFR & EU (SRS 10)", "Beskrivelse": "Inntektsføring av Bidragsforskning i takt med at godkjente kostnader påløper."},
    {"Klasse": "3. Salg & Inntekt", "Konto": "390", "Navn": "Bevilgningsinntekt", "Beskrivelse": "Periodisert inntektsføring av rammebevilgning fra Kunnskapsdepartementet."},
    {"Klasse": "4. Varekostnad", "Konto": "450", "Navn": "Fremmedytelser & Underentreprise", "Beskrivelse": "Kjøp av spesialisert forskningsbistand og underleveranser i BOA-prosjekter."},
    {"Klasse": "5. Lønnskostnader", "Konto": "500 / 510", "Navn": "Lønn fast & midlertidig ansatte", "Beskrivelse": "Bruttolønn for vitenskapelig og administrativt ansatte ved UiA."},
    {"Klasse": "5. Lønnskostnader", "Konto": "540 / 542", "Navn": "Arbeidsgiveravgift & SPK", "Beskrivelse": "Lovpliktig AGA og pensjonsinnskudd til Statens Pensjonskasse."},
    {"Klasse": "5. Lønnskostnader", "Konto": "580", "Navn": "Refusjon av sykepenger (NAV)", "Beskrivelse": "Kostnadsreduksjon for innbetalt sykepengerefusjon fra NAV jf. SRS 25."},
    {"Klasse": "6. Driftskostnader", "Konto": "630 / 642", "Navn": "Husleie, Lisenser & IKT", "Beskrivelse": "Lokalleie ved campus Kristiansand/Grimstad samt programvarelisenser (Xledger, Unit4)."},
    {"Klasse": "6. Driftskostnader", "Konto": "670", "Navn": "Konsulenttjenester & Revisjon", "Beskrivelse": "Ekstern konsulentbistand og CFS-revisjon på Horisont Europa-prosjekter."},
    {"Klasse": "7. Driftskostnader", "Konto": "713 / 715", "Navn": "Reise- og diettkostnader", "Beskrivelse": "Tjenestereiser og feltsamlinger. Følger Statens reiseregulativ."},
    {"Klasse": "7. Driftskostnader", "Konto": "786", "Navn": "Tap på kontrakter", "Beskrivelse": "Umiddelbar resultatføring av avdekket forventet sluttunderskudd på BOA-prosjekter."},
    {"Klasse": "8. Finans & Avregning", "Konto": "806 / 816", "Navn": "Agio / Disagio (Valuta)", "Beskrivelse": "Realisert og urealisert valutagevinst (806) eller valutatap (816) på EUR-prosjekter."}
]


# --- EXPORT HELPERS ---

def generate_word_report(query_text, results_list, summary_text=""):
    if docx is None:
        return None
    
    doc = docx.Document()
    doc.add_heading("UiA Økonomi-Assistent — Oppslagsrapport", level=1)
    
    doc.add_paragraph(f"Spørring / Tema: {query_text}")
    
    if summary_text:
        doc.add_heading("AI RAG / Veiledning", level=2)
        doc.add_paragraph(summary_text)
        
    doc.add_heading("Kildehenvisninger og utdrag", level=2)
    
    for idx, res in enumerate(results_list):
        doc.add_heading(f"Treff #{idx+1}: {res['filename']} (Side/Ark: {res['page']})", level=3)
        p = doc.add_paragraph()
        p.add_run(f"Presisjons-score: {round(res['score']*100, 1)}%\n").bold = True
        doc.add_paragraph(res['text'])
        doc.add_paragraph("-" * 40)
        
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()

def generate_excel_export(results_list):
    data = []
    for idx, res in enumerate(results_list):
        data.append({
            "Rangering": idx + 1,
            "Filnavn": res["filename"],
            "Side / Seksjon": res["page"],
            "Presisjons-score (%)": round(res["score"] * 100, 1),
            "Vektor Score (%)": round(res["v_score"] * 100, 1),
            "BM25 Score (%)": round(res["k_score"] * 100, 1),
            "Tekstutdrag": res["text"]
        })
    df = pd.DataFrame(data)
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name="RAG_Treff")
    return bio.getvalue()


def generate_payroll_word_protocol(term_period, tax_hb, tax_amelding, aga_hb, aga_amelding, nav_ref_sokt, nav_ref_mottatt, notes, user_name):
    """Genererer en formell Lønns- og Avgiftsprotokoll (A-melding) i Word for revisjon."""
    if docx is None:
        return None
        
    doc = docx.Document()
    doc.add_heading("LØNNS- OG AVGIFTSPROTOKOLL — UIA ØKONOMISEKSJONEN", level=1)
    doc.add_paragraph("Avstemming av A-melding, Skattetrekk, AGA og NAV-refusjoner iht. SRS 25 og Bestemmelsene § 3.3.6")
    
    doc.add_heading("1. Periode & Ansvarlig", level=2)
    doc.add_paragraph(f"Avstemmingsperiode / Termin: {term_period}")
    doc.add_paragraph(f"Avstemmingsdato: {pd.Timestamp.now().strftime('%Y-%m-%d')}")
    doc.add_paragraph(f"Utført av: {user_name}")
    
    doc.add_heading("2. A-Melding vs. Hovedbok Saldooversikt", level=2)
    t = doc.add_table(rows=5, cols=4)
    t.style = 'Table Grid'
    
    headers = ["Kategori / Post", "Hovedbok (kr)", "A-Melding (kr)", "Differanse (kr)"]
    for i, h in enumerate(headers):
        t.cell(0, i).text = h
        t.cell(0, i).paragraphs[0].runs[0].bold = True
        
    # Skattetrekk (2700)
    diff_tax = tax_hb - tax_amelding
    t.cell(1, 0).text = "Skattetrekk (Konto 2700)"
    t.cell(1, 1).text = f"kr {tax_hb:,.2f}"
    t.cell(1, 2).text = f"kr {tax_amelding:,.2f}"
    t.cell(1, 3).text = f"kr {diff_tax:,.2f}"
    
    # AGA (2740)
    diff_aga = aga_hb - aga_amelding
    t.cell(2, 0).text = "Arbeidsgiveravgift (Konto 2740)"
    t.cell(2, 1).text = f"kr {aga_hb:,.2f}"
    t.cell(2, 2).text = f"kr {aga_amelding:,.2f}"
    t.cell(2, 3).text = f"kr {diff_aga:,.2f}"
    
    # NAV Refusjon (5800)
    diff_nav = nav_ref_sokt - nav_ref_mottatt
    t.cell(3, 0).text = "NAV Refusjon (Søkt vs Mottatt Konto 5800)"
    t.cell(3, 1).text = f"kr {nav_ref_sokt:,.2f}"
    t.cell(3, 2).text = f"kr {nav_ref_mottatt:,.2f}"
    t.cell(3, 3).text = f"kr {diff_nav:,.2f}"
    
    # Total Status
    tot_diff = abs(diff_tax) + abs(diff_aga) + abs(diff_nav)
    t.cell(4, 0).text = "Total Status"
    t.cell(4, 1).text = "-"
    t.cell(4, 2).text = "-"
    t.cell(4, 3).text = "✅ Godkjent uten avvik" if tot_diff < 0.01 else "⚠️ Avvik krever oppfølging"
    
    doc.add_heading("3. Forklaring på Uavstemte Differanser & NAV-Avvik", level=2)
    doc.add_paragraph(notes if notes.strip() else "Ingen uavstemte differanser registrert.")
    
    doc.add_heading("4. Attestasjon & To-manns-kontroll", level=2)
    doc.add_paragraph("Utført (Lønns-/Regnskapsmedarbeider): ___________________________   Dato: _________")
    doc.add_paragraph("Kontrollert (Lønnsansvarlig / Seniorkontroller): ____________________   Dato: _________")
    
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()

def generate_reconciliation_word_protocol(account_name, ledger_bal, spec_bal, diff_val, notes, user_name):
    if docx is None:
        return None
        
    doc = docx.Document()
    doc.add_heading("AVSTEMMINGSPROTOKOLL — UIA ØKONOMISEKSJONEN", level=1)
    doc.add_paragraph("Dokumentasjon iht. Bestemmelsene om økonomistyring i staten § 3.3.6")
    
    doc.add_heading("1. Stamdata & Kontobeskrivelse", level=2)
    doc.add_paragraph(f"Konto / Område: {account_name}")
    doc.add_paragraph(f"Avstemmingsdato: {pd.Timestamp.now().strftime('%Y-%m-%d')}")
    doc.add_paragraph(f"Utført av: {user_name}")
    
    doc.add_heading("2. Saldooversikt & Avviksberegning", level=2)
    t = doc.add_table(rows=4, cols=2)
    t.cell(0, 0).text = "Bokført Saldo Hovedbok:"
    t.cell(0, 1).text = f"kr {ledger_bal:,.2f}"
    t.cell(1, 0).text = "Spesifisert Saldo (Ekstern / Reskontro):"
    t.cell(1, 1).text = f"kr {spec_bal:,.2f}"
    t.cell(2, 0).text = "Uavstemt Differanse / Avvik:"
    t.cell(2, 1).text = f"kr {diff_val:,.2f}"
    t.cell(3, 0).text = "Status:"
    t.cell(3, 1).text = "✅ Godkjent uten avvik" if abs(diff_val) < 0.01 else "⚠️ Avvik under oppfølging"
    
    doc.add_heading("3. Forklaring på Uavstemte Poster & Tiltak", level=2)
    doc.add_paragraph(notes if notes.strip() else "Ingen uavstemte differanser registrert.")
    
    doc.add_heading("4. Attestasjon & To-manns-kontroll", level=2)
    doc.add_paragraph("Utført (Saksbehandler): ___________________________   Dato: _________")
    doc.add_paragraph("Kontrollert (Seniorkontroller / BDM): _______________   Dato: _________")
    
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()


# --- MAIN STREAMLIT GUI ---



# --- DEMO DATA GENERATORS FOR UX TESTING ---

def calculate_eu_rates(arslonn, timer):
    """Beregner dagsats (215-dagersregelen), timesats (7,5 t) og refusjonskrav for Horisont Europa."""
    dagsats = arslonn / 215.0
    timesats = dagsats / 7.5
    krav_nok = timer * timesats
    return dagsats, timesats, krav_nok


def get_demo_reconciliation_data():
    df_a = pd.DataFrame({
        "Dato": ["2026-12-01", "2026-12-03", "2026-12-05", "2026-12-10", "2026-12-12"],
        "Bilagsnr": ["B-1001", "B-1002", "B-1003", "B-1004", "B-1005"],
        "Beskrivelse": ["Salgsinntekt Oppdrag", "Leverandørutbetaling Unit4", "Refusjon utlegg", "Innbetaling NFR tilskudd", "Valutajustering EUR"],
        "Beløp_NOK": [125000.0, -45000.0, -3200.0, 500000.0, -1250.0]
    })
    df_b = pd.DataFrame({
        "Transaksjonsdato": ["2026-12-01", "2026-12-03", "2026-12-05", "2026-12-10"],
        "Referanse": ["REF-1001", "REF-1002", "REF-1003", "REF-1004"],
        "Tekst": ["Innbetaling Kunde 1500", "Utbetaling Leverandør 2400", "Refusjon ansatt", "Tilskudd NFR Prosjekt 2026"],
        "Beløp_Bank": [125000.0, -45000.0, -3200.0, 500000.0]
    })
    return df_a, df_b

def get_demo_payroll_data():
    df_hb = pd.DataFrame({
        "Konto": [2700, 2740, 5000, 5800],
        "Kontonavn": ["Skyldig Skattetrekk", "Arbeidsgiveravgift (AGA)", "Bruttolønn", "Refusjon av sykepenger"],
        "Beløp_Hovedbok": [425000.0, 310000.0, 2150000.0, -38500.0]
    })
    df_altinn = pd.DataFrame({
        "A-melding_Post": ["Skattetrekk (A07)", "Arbeidsgiveravgift (A07)", "Samlet Bruttolønn (A07)", "NAV Refusjon godkjent"],
        "Beløp_Altinn": [425000.0, 310000.0, 2150000.0, -38500.0]
    })
    return df_hb, df_altinn

def get_demo_xledger_data():
    df_master = pd.DataFrame({
        "Leverandør_ID": [1001, 1002, 1003, 1004, 1005],
        "Leverandørnavn": ["Konsulenthuset AS", "Kontorrekvisita Norge AS", "Konsulenthuset AS", "Forskningsutstyr A/S", "UiA Trykk og Media"],
        "Org_Nr": ["987654321", "912345678", "987654321", "998877665", "911223344"],
        "Bankkonto": ["1234.56.78901", "9876.54.32109", "1234.56.78901", "5555.66.77777", "1111.22.33333"]
    })
    return df_master


# --- MAIN STREAMLIT GUI (v30 UX ENHANCED) ---

def main():
    st.set_page_config(
        page_title="UiA Økonomi-Assistent v30 — Komplett Kontor-Copilot & Xledger Engine",
        page_icon="🏛️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # UiA Custom CSS Styling
    st.markdown("""
    <style>
        .stApp {
            background-color: #F8FAFC;
        }
        .uia-header-banner {
            background: linear-gradient(135deg, #002B49 0%, #005A9C 100%);
            color: white;
            padding: 24px;
            border-radius: 12px;
            margin-bottom: 20px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        .uia-header-banner h1 {
            color: #FFFFFF !important;
            font-size: 26px !important;
            margin-bottom: 6px !important;
        }
        .uia-header-banner p {
            color: #D9E2EC !important;
            font-size: 15px !important;
            margin: 0 !important;
        }
        .uia-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 16px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
    </style>
    """, unsafe_allow_html=True)

    # 1. SIDEBAR SETTINGS & NAVIGATION (READ FIRST)
    st.session_state.setdefault("main_category_radio_v30", "🏠 Hjem & Dashbord")
    st.sidebar.subheader("📌 Hovedmeny & Kategorier")
    category = st.sidebar.radio(
        "Velg Modulgruppe:",
        [
            "🏠 Hjem & Dashbord",
            "🔍 Oppslag & Veiledning",
            "⚙️ Daglig Drift & Kontroll",
            "⚖️ Periode- & Balanseavstemming",
            "🚀 Fremtid & Kompetanse"
        ],
        key="main_category_radio_v30"
    )

    with st.sidebar.expander("🔗 Verifiserte Regelverkslenker"):
        st.markdown(f"""
        * 📘 [DFØ Standard Kontoplan (R-102)](https://dfo.no/fagomrader/statsregnskap/standard-kontoplan)
        * 📕 [DFØ Statlige Regnskapsstandarder (SRS)](https://dfo.no/fagomrader/statsregnskap/statlige-regnskapsstandarder)
        * ⚖️ [Lovdata: Statens Økonomireglement](https://lovdata.no/dokument/DEL/forskrift/2003-12-12-1663)
        * 🏛️ [DFØ: Statlig Økonomistyring & Bestemmelsene](https://dfo.no/fagomrader/statsregnskap/regelverk-okonomistyring-i-staten)
        * 🛒 [Lovdata: Anskaffelsesforskriften](https://lovdata.no/dokument/SF/forskrift/2016-08-12-974)
        * 📄 [Skatteetaten: A-Meldingen Portal](https://www.skatteetaten.no/bedrift-og-organisasjon/arbeidsgiver/a-meldingen/)
        * 🏛️ [Altinn: A-Melding Skjemaoversikt](https://www.altinn.no/skjemaoversikt/skatteetaten/a-melding/)
        * 🦙 [Lokal Ollama API Service](http://localhost:11434)
        """)
    st.sidebar.markdown("---")

    st.sidebar.header("⚙️ Innstillinger & System")
    
    possible_dirs = ["./data", "./knowledge", r"C:\Users\frank\Desktop\RAG-Statlig virksomhet", "."]
    default_dir = next((d for d in possible_dirs if os.path.exists(d)), ".")
    folder_path = st.sidebar.text_input("Mappe-sti (Directory):", value=default_dir, key="key_sidebar_folder_path_v30")
    db_dir = os.path.join(folder_path, "chroma_db_index_v30") if os.path.exists(folder_path) else "./chroma_db_index_v30"
    
    st.sidebar.markdown("---")
    view_mode = st.sidebar.radio("Visningsmodus:", ["🟢 Enkel (Standard)", "🛠️ Ekspertmodus"], key="radio_view_mode_v30")
    is_expert = (view_mode == "🛠️ Ekspertmodus")

    if is_expert:
        top_k = st.sidebar.slider("Antall treff (Top K):", min_value=1, max_value=15, value=5, key="key_sidebar_top_k_v30")
        alpha = st.sidebar.slider("Vektordensitet (Vektor vs BM25):", min_value=0.0, max_value=1.0, value=0.6, step=0.1, key="key_sidebar_alpha_slider_v30")
        enable_expansion = st.sidebar.checkbox("Aktiver Norsk Synonym-utvidelse", value=True, key="key_sidebar_enable_expansion_chk_v30")
        use_reranker = st.sidebar.checkbox("Aktiver LLM Re-ranking (Ollama qwen2.5-coder:1.5b)", value=True, key="chk_use_reranker_v30")
    else:
        top_k = 5
        alpha = 0.6
        enable_expansion = True
        use_reranker = True

    # AI Generator Settings
    st.sidebar.markdown("---")
    ai_provider = st.sidebar.radio(
        "Velg AI-Motor:",
        ["🦙 Ollama (Lokal, 100% Privat)", "✨ Google Gemini (Sky-API)", "🌐 OpenAI (Sky-API)", "🧠 Anthropic Claude (Sky-API)", "❌ Kun Kildeutdrag (Ingen AI)"],
        index=0,
        key="radio_ai_provider_v30"
    )

    ollama_model = "llama3.1:latest"
    ollama_host = "http://localhost:11434"
    openai_key = ""
    openai_model = "gpt-4o-mini"
    
    secret_gemini_key = ""
    try:
        secret_gemini_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    except Exception:
        secret_gemini_key = os.environ.get("GEMINI_API_KEY", "")

    gemini_key = secret_gemini_key
    gemini_model = "gemini-3.1-flash-lite"
    claude_key = ""
    claude_model = "claude-3-5-sonnet-20241022"

    if ai_provider == "🦙 Ollama (Lokal, 100% Privat)":
        ollama_model = st.sidebar.selectbox(
            "Velg Ollama-modell:",
            ["llama3.1:latest", "qwen2.5:7b", "qwen2.5-coder:1.5b"],
            key="select_ollama_model_v30"
        )
        ollama_host = st.sidebar.text_input("Ollama URL:", value="http://localhost:11434", key="input_ollama_host_v30")
    elif ai_provider == "✨ Google Gemini (Sky-API)":
        gemini_key = st.sidebar.text_input("Google Gemini API Key:", value=secret_gemini_key, type="password", key="key_sidebar_gemini_key_input_v30", help="Hent API-nøkkel fra Google AI Studio (aistudio.google.com) eller st.secrets")
        if not gemini_key.strip():
            st.sidebar.warning("⚠️ Mangler Gemini API-nøkkel. Oppgi nøkkel over eller konfigurer `GEMINI_API_KEY` i `st.secrets`.")
        gemini_model_choice = st.sidebar.selectbox(
            "Velg Gemini-modell:",
            [
                "Gemini Flash Lite (Lav kostnad)",
                "gemini-3.1-flash-lite",
                "gemini-2.5-flash",
                "gemini-2.5-pro",
                "gemini-1.5-flash",
                "Annen (skriv under)"
            ],
            index=0,
            key="select_gemini_model_v30"
        )
        if gemini_model_choice in ["Gemini Flash Lite (Lav kostnad)", "gemini-3.1-flash-lite"]:
            gemini_model = "gemini-3.1-flash-lite"
        elif gemini_model_choice == "Annen (skriv under)":
            gemini_model = st.sidebar.text_input("Egendefinert Gemini modellnavn:", value="gemini-3.1-flash-lite", key="input_custom_gemini_model_v30")
        else:
            gemini_model = gemini_model_choice
    elif ai_provider == "🌐 OpenAI (Sky-API)":
        openai_key = st.sidebar.text_input("OpenAI API Key:", type="password", key="key_sidebar_openai_key_input_v30")
        openai_model = st.sidebar.selectbox("Velg OpenAI-modell:", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], key="select_openai_model_v30")
    elif ai_provider == "🧠 Anthropic Claude (Sky-API)":
        claude_key = st.sidebar.text_input("Anthropic Claude API Key:", type="password", key="key_sidebar_claude_key_input_v30")
        claude_model = st.sidebar.selectbox("Velg Claude-modell:", ["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022", "claude-3-haiku-20240307"], key="select_claude_model_v30")

    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Re-indekser Vektor-DB v30", key="key_sidebar_rebuild_db_btn_v30"):
        if os.path.exists(folder_path):
            with st.spinner("Bygger ny vektordatabase (v30)..."):
                build_vector_db(folder_path, db_dir)
        else:
            st.sidebar.error(f"Finner ikke mappen: {folder_path}")

    collection = None
    all_chunks_cache = []
    
    if HAS_VECTOR_LIBS and os.path.exists(db_dir):
        try:
            client = chromadb.PersistentClient(path=db_dir)
            collection = client.get_collection("statlig_okonomi_v30")
            st.sidebar.success(f"🟢 Vektor-DB v30 Aktiv ({collection.count()} segmenter)")
            
            db_data = collection.get(include=["documents", "metadatas"])
            all_chunks_cache = [
                {"id": doc_id, "text": doc_text, "meta": doc_meta}
                for doc_id, doc_text, doc_meta in zip(db_data["ids"], db_data["documents"], db_data["metadatas"])
            ]
        except Exception:
            st.sidebar.warning("🟡 Vektor-DB v30 ikke bygget ennå.")

    file_filter = "Alle dokumenter"
    if is_expert and all_chunks_cache:
        available_files = sorted(list(set(item["meta"]["filename"] for item in all_chunks_cache)))
        file_filter = st.sidebar.selectbox("Filtrer kildedokument:", ["Alle dokumenter"] + available_files, key="key_sidebar_file_filter_select_v30")

    # 2. HELPER FUNCTIONS (DEFINED BEFORE POP-UP WIDGET AND MAIN CONTENT!)
    def get_ai_response(prompt_text, system_instruction_text=""):
        if ai_provider == "🦙 Ollama (Lokal, 100% Privat)":
            return generate_ollama_chat(
                prompt=prompt_text,
                model=ollama_model,
                host=ollama_host,
                system_instruction=system_instruction_text
            )
        elif ai_provider == "✨ Google Gemini (Sky-API)":
            active_key = gemini_key or secret_gemini_key
            return generate_gemini_chat(
                prompt=prompt_text,
                api_key=active_key,
                model=gemini_model,
                system_instruction=system_instruction_text
            )
        elif ai_provider == "🌐 OpenAI (Sky-API)":
            if not openai_key:
                raise ValueError("Vennligst oppgi en gyldig OpenAI API-nøkkel i sidemenyen.")
            import openai
            client_ai = openai.OpenAI(api_key=openai_key)
            msgs = []
            if system_instruction_text:
                msgs.append({"role": "system", "content": system_instruction_text})
            msgs.append({"role": "user", "content": prompt_text})
            res = client_ai.chat.completions.create(model=openai_model, messages=msgs)
            return res.choices[0].message.content
        elif ai_provider == "🧠 Anthropic Claude (Sky-API)":
            return generate_claude_chat(
                prompt=prompt_text,
                api_key=claude_key,
                model=claude_model,
                system_instruction=system_instruction_text
            )
        else:
            return ""

    def rerank_with_ollama(query_text, candidate_list):
        if not use_reranker or ai_provider != "🦙 Ollama (Lokal, 100% Privat)":
            return candidate_list
            
        reranked = []
        for item in candidate_list[:10]:
            prompt = f"Spørsmål: {query_text}\n\nUtdrag: {item['text'][:350]}\n\nInneholder dette utdraget et direkte eller svært relevant svar på spørsmålet? Svar kun KORT enten 'JA' eller 'NEI'."
            try:
                ans = generate_ollama_chat(prompt=prompt, model="qwen2.5-coder:1.5b", host=ollama_host)
                if "JA" in ans.upper():
                    item["rerank_verified"] = True
                    item["score"] = min(1.0, item["score"] + 0.15)
                else:
                    item["rerank_verified"] = False
            except Exception:
                item["rerank_verified"] = False
            reranked.append(item)
            
        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked

    # 3. HEADER BANNER WITH POP-UP CHATBOT WIDGET (CAN NOW SAFELY CALL get_ai_response!)
    col_banner, col_popup = st.columns([3.2, 1.2])
    with col_banner:
        st.markdown("""
        <div class="uia-header-banner">
            <h1>🏛️ UiA Kontorassistent v30 — Arbeidsstasjon for Økonomistyring</h1>
            <p>Universitetet i Agder | P2P, BDM, MVA, Avstemming (§ 3.3.6), Lønn/A-melding, Xledger 2027 & Privat AI</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_popup:
        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        with st.popover("💬 Pop-up Chatbot Assistent", width="stretch", help="Klikk for å åpne flytende AI Chat-bot"):
            st.markdown("### 💬 Pop-up Chat-Bot Assistent")
            st.caption("Spør om regnskapsregler, BDM, MVA, lønn, Xledger eller hjelp direkte i kildene.")
            
            if "popup_messages" not in st.session_state:
                st.session_state.popup_messages = [
                    {"role": "assistant", "content": "Hei! Jeg er din pop-up kontorassistent ved UiA. Hva kan jeg hjelpe deg med i dag?"}
                ]
                
            for msg in st.session_state.popup_messages:
                st.chat_message(msg["role"]).write(msg["content"])
                
            if popup_input := st.chat_input("Skriv spørsmål...", key="popup_chat_input_v30"):
                st.session_state.popup_messages.append({"role": "user", "content": popup_input})
                st.chat_message("user").write(popup_input)
                
                context_text = ""
                if collection and all_chunks_cache:
                    try:
                        q_vec = get_embedding_model().encode([expand_query(popup_input)]).tolist()
                        chroma_res = collection.query(
                            query_embeddings=q_vec,
                            n_results=3,
                            include=["documents", "metadatas"]
                        )
                        if chroma_res and chroma_res.get("documents"):
                            docs = chroma_res["documents"][0]
                            metas = chroma_res["metadatas"][0]
                            context_text = "\n\n".join([f"Kilde [{m['filename']}, side {m['page']}]:\n{d}" for d, m in zip(docs, metas)])
                    except Exception:
                        pass
                        
                sys_inst = "Du er en vennlig, presis og hjelpsom kontorassistent ved Universitetet i Agder (UiA). Svar kort, strukturert og faglig forankret."
                prompt_str = f"Spørsmål: {popup_input}\n\nKontekst fra regelverk (hvis relevant):\n{context_text}\n\nSvar på norsk:"
                
                try:
                    ans = get_ai_response(prompt_str, sys_inst)
                    if not ans:
                        ans = "Kunne ikke hente AI-svar. Sjekk at AI-motor (Gemini eller Ollama) har gyldig nøkkel/vert i sidemenyen."
                except Exception as e:
                    ans = f"Feil: {e}"
                    
                st.session_state.popup_messages.append({"role": "assistant", "content": ans})
                st.rerun()


    if category == "🏠 Hjem & Dashbord":
        st.subheader("👋 Velkommen til UiA Økonomi Kontor-Copilot")
        st.markdown("Din integrerte digitalassistent for **statlig økonomistyring**, **P2P-fakturakontroll**, **balanseavstemming (§ 3.3.6)**, **A-melding/lønn**, **Xledger-migrering** og **lokal privat AI**.")

        st.markdown("### ⚡ Snarveier til Daglige Oppgaver")
        c1, c2, c3, c4 = st.columns(4)
        
        def set_nav_category(cat_name):
            st.session_state["main_category_radio_v30"] = cat_name

        with c1:
            st.markdown('<div class="uia-card"><b>🔍 RAG Regnskapssøk</b><br><small>Søk i UiAs håndbøker, SRS-standarder og Statens kontoplan.</small></div>', unsafe_allow_html=True)
            st.button("🚀 Åpne Regnskapssøk", key="btn_shortcut_rag_v30", width="stretch", on_click=set_nav_category, args=("🔍 Oppslag & Veiledning",))
        with c2:
            st.markdown('<div class="uia-card"><b>💸 A-Melding & Lønn</b><br><small>Avstem skattetrekk, AGA og NAV-sykepengerefusjon.</small></div>', unsafe_allow_html=True)
            st.button("🚀 Åpne Lønnsmodul", key="btn_shortcut_payroll_v30", width="stretch", on_click=set_nav_category, args=("⚙️ Daglig Drift & Kontroll",))
        with c3:
            st.markdown('<div class="uia-card"><b>🧾 MVA & Korreksjon</b><br><small>Kalkuler omvendt MVA og generer storneringsbilag.</small></div>', unsafe_allow_html=True)
            st.button("🚀 Åpne MVA & Bilag", key="btn_shortcut_mva_v30", width="stretch", on_click=set_nav_category, args=("⚙️ Daglig Drift & Kontroll",))
        with c4:
            st.markdown('<div class="uia-card"><b>✉️ Fakultetstøtte</b><br><small>Lag kildeforankret svar-epost til forskere.</small></div>', unsafe_allow_html=True)
            st.button("🚀 Åpne E-postgenerator", key="btn_shortcut_email_v30", width="stretch", on_click=set_nav_category, args=("🔍 Oppslag & Veiledning",))

        st.markdown("---")
        st.markdown("### 📊 Status over System & Databaser")
        m1, m2, m3, m4 = st.columns(4)
        
        v_count = collection.count() if collection else 0
        m1.metric("Søkbare Regelverkssegmenter", f"{v_count} utdrag")
        m2.metric("AI Motor", ai_provider.split()[1] if " " in ai_provider else ai_provider)
        m3.metric("Neste Periodefrist", "T3 / Årsavslutning")
        m4.metric("Xledger Mål-år", "2027 (Planlagt)")

        st.markdown("---")
        st.markdown("### 📌 Månedens Viktigste Internkontrollpåminnelser ved UiA")
        st.markdown("""
        * **1. To-manns-prinsippet i P2P:** Husk at BDM-holder og attestant skal være to ulike personer (*Bestemmelsene* § 2.5). Ingen kan godkjenne sine egne utlegg.
        * **2. Månedlig Balanseavstemming:** Alle kontoer i kontoklasse 1 og 2 skal avstemmes månedlig mot eksterne spesifikasjoner (*Bestemmelsene* § 3.3.6).
        * **3. NAV-Sykepengerefusjoner (Konto 5800):** Sjekk at alle K27-vedtak fra Altinn godskrives konto 5800 og avstemmes mot innbetaling i bank.
        * **4. Omvendt MVA på Tjenestekjøp fra Utlandet:** Kjøp av konsulenter eller programvare fra utlandet krever at 25 % MVA beregnes og bokføres.
        """)


    # =========================================================================
    # CATEGORY 2: 🔍 OPPSLAG & VEILEDNING
    # =========================================================================
    elif category == "🔍 Oppslag & Veiledning":
        tab1, tab2, tab3 = st.tabs(["🔍 RAG-Søk & Rutineoppslag", "📑 Statens Kontoplan (R-102)", "✉️ Brukerstøtte & E-postgenerator"])

        with tab1:
            st.subheader("⚡ Hurtigsjekk & Rutineoppslag for Økonomimedarbeidere ved UiA")
            st.session_state.setdefault("key_main_search_query_input_v30", "")

            def set_search_query(text):
                st.session_state["key_main_search_query_input_v30"] = text

            def apply_preset_query():
                sel = st.session_state.get("select_preset_query_v30", "")
                if sel and sel != "-- Velg forhåndsspørsmål eller skriv eget under --":
                    st.session_state["key_main_search_query_input_v30"] = sel.split(": ", 1)[1] if ": " in sel else sel

            col1, col2, col3, col4, col5 = st.columns(5)

            with col1:
                st.button(
                    "🛒 P2P & Terskelverdier",
                    key="btn_p2p_v30",
                    on_click=set_search_query,
                    args=("Hva er terskelverdiene og reglene for innkjøp og avrop på rammeavtaler ved UiA?",),
                )
            with col2:
                st.button(
                    "✍️ BDM & Attestasjon",
                    key="btn_bdm_v30",
                    on_click=set_search_query,
                    args=("Hva stilles det av krav til BDM, attestasjon og to-manns-prinsippet ved utbetalinger?",),
                )
            with col3:
                st.button(
                    "📊 SRS 9 vs SRS 10",
                    key="btn_srs_v30",
                    on_click=set_search_query,
                    args=("Hva er forskjellen på Oppdragsforskning SRS 9 og Bidragsforskning SRS 10, samt gjennomstrømmingsmidler?",),
                )
            with col4:
                st.button(
                    "🧾 MVA & Korreksjon",
                    key="btn_mva_quick_v30",
                    on_click=set_search_query,
                    args=("Hva gjelder for MVA på oppdrag kontra bidrag, MVA-snudd avregning på utlandskjøp, og stornering av feilført bilag iht. SRS 3?",),
                )
            with col5:
                st.button(
                    "💸 Lønn & NAV-Refusjon",
                    key="btn_payroll_quick_v30",
                    on_click=set_search_query,
                    args=("Hvilke oppgaver inngår i lønnsarbeid, timelister i EU-prosjekter, A-melding og avstemming av sykepengerefusjon fra NAV på konto 580?",),
                )

            st.markdown("---")
            st.markdown("### 💡 Velg et Forhåndsdefinert Spørsmål per Tema:")

            preset_options = [
                "-- Velg forhåndsspørsmål eller skriv eget under --",
                "🛒 P2P: Hva er terskelverdiene og reglene for innkjøp og avrop på rammeavtaler ved UiA?",
                "🛒 P2P: Hvordan fungerer 3-veismatching på EHF-fakturaer og varemottak i skyen?",
                "✍️ BDM: Hva stilles det av krav til BDM, attestasjon og to-manns-prinsippet ved utbetalinger?",
                "✍️ BDM: Hva er reglene for egenattestasjon ved refusjon av utlegg og reiser for leder og dekan?",
                "✍️ BDM: Hvilke krav stilles til kontroll ved endring av leverandørers bankkontonummer (masterdata)?",
                "📊 SRS: Hva er forskjellen på Oppdragsforskning SRS 9 og Bidragsforskning SRS 10, samt gjennomstrømmingsmidler?",
                "📊 SRS: Hvordan skal forventet framtidig kontraktstap på et BOA-prosjekt bokføres iht. SRS 3 (Konto 786)?",
                "🧾 MVA: Hva gjelder for MVA på oppdrag kontra bidrag, MVA-snudd avregning på utlandskjøp, og stornering av feilført bilag iht. SRS 3?",
                "🧾 MVA: Hvordan skal en feilpostert faktura korrigeres og storneres i to steg uten å slette bilaget?",
                "💸 Lønn: Hvilke oppgaver inngår i lønnsarbeid, timelister i EU-prosjekter, A-melding og avstemming av sykepengerefusjon fra NAV på konto 580?",
                "💸 Lønn: Hvordan avstemmes skattetrekk (konto 2700) og AGA (konto 2740) mot A-meldingen (A07/A08)?",
                "🔄 Xledger: Hvilke endringer skjer i BDM, P2P og balanseavstemming ved overgang fra Unit4 til Xledger i 2027?"
            ]

            st.selectbox(
                "Velg forhåndsdefinert problemstilling:",
                preset_options,
                key="select_preset_query_v30",
                on_change=apply_preset_query,
            )

            query = st.text_input("🔍 Søk i regelverk og håndbøker (eller rediger spørsmålet over):", key="key_main_search_query_input_v30")

            if query:
                if collection is None or not all_chunks_cache:
                    st.warning("Vektor-databasen v30 er ikke klar. Bygg den fra sidemenyen.")
                else:
                    with st.spinner("Kjører presist hybrid-søk..."):
                        search_query = expand_query(query) if enable_expansion else query
                        
                        model = get_embedding_model()
                        query_vec = model.encode([search_query]).tolist()
                        
                        chroma_results = collection.query(
                            query_embeddings=query_vec,
                            n_results=min(100, len(all_chunks_cache)),
                            include=["documents", "metadatas", "distances"]
                        )
                        
                        vector_scores_map = {}
                        for doc_id, dist in zip(chroma_results["ids"][0], chroma_results["distances"][0]):
                            sim = max(0.0, 1.0 - dist)
                            vector_scores_map[doc_id] = sim
                            
                        corpus_texts = [item["text"] for item in all_chunks_cache]
                        bm25 = SimpleBM25()
                        bm25.fit(corpus_texts)
                        bm25_raw_scores = bm25.get_scores(search_query)
                        
                        max_bm25 = max(bm25_raw_scores) if max(bm25_raw_scores) > 0 else 1.0
                        bm25_scores_norm = [s / max_bm25 for s in bm25_raw_scores]
                        
                        combined_results = []
                        for idx, item in enumerate(all_chunks_cache):
                            cid = item["id"]
                            if file_filter != "Alle dokumenter" and item["meta"]["filename"] != file_filter:
                                continue
                            v_score = vector_scores_map.get(cid, 0.0)
                            k_score = bm25_scores_norm[idx]
                            final_score = (alpha * v_score) + ((1.0 - alpha) * k_score)
                            
                            combined_results.append({
                                "filename": item["meta"]["filename"],
                                "page": item["meta"]["page"],
                                "text": item["text"],
                                "score": final_score,
                                "v_score": v_score,
                                "k_score": k_score
                            })
                            
                        combined_results.sort(key=lambda x: x["score"], reverse=True)
                        final_reranked = rerank_with_ollama(query, combined_results[:top_k*2])
                        top_results = final_reranked[:top_k]
                        
                        st.subheader(f"🎯 Oppslagsresultater ({len(top_results)} beste treff)")
                        
                        if is_expert and enable_expansion and search_query != query:
                            st.caption(f"💡 Søk utvidet med faglige synonymer: `{search_query}`")

                        summary_output_text = ""
                        if ai_provider != "❌ Kun Kildeutdrag (Ingen AI)":
                            st.markdown("---")
                            st.subheader(f"🤖 Generert Kontor-veiledning ({ai_provider.split()[1]})")
                            try:
                                context_str = "\n\n".join([f"Kilde [{r['filename']}, side {r['page']}]:\n{r['text']}" for r in top_results])
                                sys_inst = "Du er en erfaren og presis seniorkontroller og økonomirådgiver ved Universitetet i Agder (UiA)."
                                prompt_str = f"""Svar på brukerens spørsmål basert utelukkende på følgende utdrag fra regelverk, manualer og retningslinjer.

Spørsmål: {query}

Kontekstutdrag:
{context_str}

Svar på norsk. Vær strukturert, praktisk og oppgi eksplisitte kildehenvisninger til dokumentnavn og sidetall:"""
                                
                                with st.spinner(f"Genererer svar..."):
                                    summary_output_text = get_ai_response(prompt_str, sys_inst)
                                    st.write(summary_output_text)
                            except Exception as e:
                                st.error(f"Kunne ikke generere AI-svar: {e}")

                        # Export buttons
                        st.markdown("---")
                        exp_col1, exp_col2 = st.columns(2)
                        word_bytes = generate_word_report(query, top_results, summary_output_text)
                        excel_bytes = generate_excel_export(top_results)
                        
                        with exp_col1:
                            if word_bytes:
                                st.download_button(
                                    label="📄 Last ned Word-rapport (.docx)",
                                    data=word_bytes,
                                    file_name=f"UiA_Oppslag_{re.sub(r'[^a-zA-Z0-9]', '_', query[:20])}.docx",
                                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                    key="btn_dl_word_v30"
                                )
                        with exp_col2:
                            if excel_bytes:
                                st.download_button(
                                    label="📊 Last ned Excel-kildeliste (.xlsx)",
                                    data=excel_bytes,
                                    file_name=f"UiA_RAG_Treff_{re.sub(r'[^a-zA-Z0-9]', '_', query[:20])}.xlsx",
                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                    key="btn_dl_excel_v30"
                                )

                        st.markdown("---")
                        st.subheader("📄 Kildedokumentutdrag")
                        for idx, res in enumerate(top_results):
                            rel_pct = round(res["score"] * 100, 1)
                            rerank_tag = "🟢 Verifisert av Ollama Reranker" if res.get("rerank_verified") else ""
                            
                            with st.expander(f"Treff #{idx+1}: {res['filename']} (Side {res['page']}) — Relevans: {rel_pct}% {rerank_tag}"):
                                st.markdown(f"**Fil:** `{res['filename']}` | **Side:** `{res['page']}`")
                                if is_expert:
                                    st.caption(f"Vektor-score: {round(res['v_score']*100, 1)}% | BM25-score: {round(res['k_score']*100, 1)}%")
                                st.info(res["text"])

        with tab2:
            st.subheader("📑 Statens Standard Kontoplan (R-102) — Oversikt for UH-sektoren")
            df_kp = pd.DataFrame(KONTOPLAN_DATA)
            klasser_list = ["Alle kontoklasser (1-8)"] + sorted(list(df_kp["Klasse"].unique()))
            selected_klasse = st.selectbox("Filtrer på kontoklasse:", klasser_list, key="select_kontoklasse_filter_v30")
            
            if selected_klasse != "Alle kontoklasser (1-8)":
                df_display = df_kp[df_kp["Klasse"] == selected_klasse]
            else:
                df_display = df_kp
            st.dataframe(df_display, width="stretch", hide_index=True)

        with tab3:
            st.subheader("✉️ Generer Kilde-forankret Svar-epost til Ansatte og Forskere ved UiA")
            scenario = st.selectbox(
                "Velg tema / scenario:",
                [
                    "🧾 Reiseregning & Utlegg (Manglende bilag / Diett / BDM)",
                    "⏱️ Horisont Europa / EU-prosjekter (Timelister & Dagsats)",
                    "🛒 Innkjøp (Rammeavtaler, avrop og terskelverdier > 200k/500k)",
                    "✍️ BDM / Egenattestasjon (Avvist faktura pga. habilitet)",
                    "📊 BOA-prosjekter (Bidrag SRS 10 vs Oppdrag SRS 9 / Egenandel)",
                    "🧾 MVA / Omvendt MVA på utlandskjøp",
                    "💸 Lønn / A-melding & NAV-refusjon",
                    "🔄 Xledger Overgang (Informasjon om nye rutiner i 2027)"
                ],
                key="select_email_scenario_v30"
            )

            researcher_name = st.text_input("Mottakers navn / tittel:", value="Kjære forsker / kollega", key="input_researcher_name_v30")
            custom_question = st.text_area("Spørsmål eller fritekst:", placeholder="f.eks.: 'Hvorfor må jeg betale MVA på min konsulentavtale fra utlandet?'", key="input_custom_email_q_v30")

            if st.button("✉️ Generer Svar-E-post", key="btn_generate_email_v30"):
                if not collection or not all_chunks_cache:
                    st.warning("Vektor-databasen er ikke klar.")
                else:
                    search_prompt = custom_question if custom_question.strip() else scenario
                    with st.spinner("Genererer svar-epost..."):
                        model = get_embedding_model()
                        q_vec = model.encode([expand_query(search_prompt)]).tolist()
                        chroma_res = collection.query(query_embeddings=q_vec, n_results=5, include=["documents", "metadatas"])
                        email_docs = chroma_res["documents"][0]
                        email_metas = chroma_res["metadatas"][0]
                        
                        context_email = "\n\n".join([f"Kilde [{m['filename']}, side {m['page']}]:\n{d}" for d, m in zip(email_docs, email_metas)])
                        
                        if ai_provider != "❌ Kun Kildeutdrag (Ingen AI)":
                            try:
                                sys_inst = "Du er en serviceminded, profesjonell og presis økonomimedarbeider ved Universitetet i Agder (UiA)."
                                user_prompt = f"Mottaker: {researcher_name}\nScenario/Spørsmål: {search_prompt}\n\nKildegrunnlag:\n{context_email}\n\nSkriv e-postutkastet på norsk:"
                                email_draft = get_ai_response(user_prompt, sys_inst)
                                st.subheader("📧 Generert E-postutkast")
                                st.text_area("E-postutkast:", value=email_draft, height=350, key="txt_area_email_result_v30")
                            except Exception as e:
                                st.error(f"Kunne ikke generere e-post: {e}")


    # =========================================================================
    # CATEGORY 3: ⚙️ DAGLIG DRIFT & KONTROLL
    # =========================================================================
    elif category == "⚙️ Daglig Drift & Kontroll":
        tab1, tab2, tab3 = st.tabs(["🛒 P2P & EHF-Innkjøp", "🧾 Faktura, MVA & Bilag (SRS 3)", "💸 Lønnsavstemming & A-Melding"])

        with tab1:
            st.subheader("🛒 P2P (Bestilling til betaling), EHF & PEPPOL Internkontroll")
            st.markdown("### 📊 P2P Internkontrollmatrise (Fase 1 - 6)")
            st.dataframe(pd.DataFrame(P2P_WORKFLOW_MATRIS), width="stretch", hide_index=True)

        with tab2:
            st.subheader("🧾 Fakturakontroll, MVA-regler & Bilagskorreksjon (SRS 3)")
            mva_t1, mva_t2 = st.tabs(["📌 MVA & Korreksjonsregler", "🧮 Interaktiv Korreksjonskalkulator"])
            with mva_t1:
                st.markdown("""
                * **Oppdragsforskning (SRS 9):** Salg av oppdrag utløser 25 % utgående MVA.
                * **Bidragsforskning (SRS 10):** Tilskudd fra NFR/EU er utenfor MVA-loven.
                * **Omvendt MVA (Tjenestekjøp fra utland):** Kjøp av konsulenter/programvare fra utlandet utløser 25 % MVA (snudd avregning).
                * **Korreksjon (SRS 3):** Feilført bilag må storneres i sin helhet ved nytt korreksjonsbilag med referanse til opprinnelig bilagsnr.
                """)
            with mva_t2:
                st.markdown("#### 🧮 MVA & Storneringskalkulator")
                feil_belop = st.number_input("Feilført beløp (kr):", value=45000.0, step=1000.0, key="num_feil_belop_v30")
                feil_konto = st.text_input("Feilaktig konto/prosjekt:", value="Konto 6700 / Prosjekt 10045", key="txt_feil_konto_v30")
                korrekt_konto = st.text_input("Korrekt konto/prosjekt:", value="Konto 6700 / Prosjekt 10099", key="txt_korrekt_konto_v30")
                orig_bilagsnr = st.text_input("Opprinnelig Bilagsnummer:", value="BILAG-2026-8841", key="txt_orig_bilagsnr_v30")

                if st.button("📋 Generer Storneringsforslag", key="btn_stornering_v30"):
                    st.code(f"""
STEG 1: STORNERING (Reverser opprinnelig føring på {orig_bilagsnr})
  Kredit: {feil_konto}  | kr {feil_belop:,.2f}
  Debet:  Interne korreksjoner | kr {feil_belop:,.2f}

STEG 2: NY KORREKT BOKFØRING
  Debet:  {korrekt_konto} | kr {feil_belop:,.2f}
  Kredit: Interne korreksjoner | kr {feil_belop:,.2f}
                    """, language="text")

        with tab3:
            st.subheader("💸 Lønnsavstemming, A-Melding & NAV Refusjoner (SRS 25)")
            st.markdown("### 📋 Lønnsavstemmingssjekkliste (SRS 25 & § 3.3.6)")
            st.dataframe(pd.DataFrame(PAYROLL_CHECKLIST), width="stretch", hide_index=True)

            st.markdown("---")
            st.markdown("### 📊 A-Melding vs. Hovedbok Sammenligner")
            
            if st.button("📥 Last inn demo-data for Lønnsavstemming", key="btn_demo_payroll_v30"):
                df_hb_demo, df_altinn_demo = get_demo_payroll_data()
                st.session_state["demo_hb"] = df_hb_demo
                st.session_state["demo_altinn"] = df_altinn_demo
                st.success("Demo-data for Lønnsavstemming lastet inn!")

            if "demo_hb" in st.session_state:
                st.dataframe(st.session_state["demo_hb"], width="stretch")
                st.dataframe(st.session_state["demo_altinn"], width="stretch")


    # =========================================================================
    # CATEGORY 4: ⚖️ PERIODE- & BALANSEAVSTEMMING
    # =========================================================================
    elif category == "⚖️ Periode- & Balanseavstemming":
        tab1, tab2, tab3 = st.tabs(["⚖️ Avstemming (§ 3.3.6)", "🇪🇺 BOA, EU & Lønnsmodul", "📅 Årshjul & Årsavslutning"])

        with tab1:
            st.subheader("⚖️ Balanseavstemming (§ 3.3.6) & Reconciliation Engine")
            st.markdown("### 📊 Sammenlign To Filer (Hovedbok vs. Bank / Reskontro)")

            if st.button("📥 Last inn demo-data (Hovedbok vs. Bank)", key="btn_demo_rec_v30"):
                df_a_demo, df_b_demo = get_demo_reconciliation_data()
                st.session_state["rec_a"] = df_a_demo
                st.session_state["rec_b"] = df_b_demo
                st.success("Demo-data for Balanseavstemming lastet inn!")

            if "rec_a" in st.session_state and "rec_b" in st.session_state:
                df_a = st.session_state["rec_a"]
                df_b = st.session_state["rec_b"]
                st.dataframe(df_a, width="stretch")
                st.dataframe(df_b, width="stretch")

                sum_a = df_a["Beløp_NOK"].sum()
                sum_b = df_b["Beløp_Bank"].sum()
                diff = sum_a - sum_b

                m1, m2, m3 = st.columns(3)
                m1.metric("Sum Fil A (Hovedbok)", f"kr {sum_a:,.2f}")
                m2.metric("Sum Fil B (Bank)", f"kr {sum_b:,.2f}")
                m3.metric("Differanse / Avvik", f"kr {diff:,.2f}", delta=f"{diff:,.2f}", delta_color="inverse")

        with tab2:
            st.subheader("🇪🇺 BOA, EU-Prosjekter & Lønnsmodul (215-Dagers Regelen)")
            col_eu1, col_eu2 = st.columns(2)
            with col_eu1:
                arslonn = st.number_input("Årslønn i NOK (inkl. AGA/SPK):", value=850000.0, step=10000.0, key="num_eu_arslonn_v30")
                timer = st.number_input("Registrerte timer i måneden:", value=45.0, step=5.0, key="num_eu_timer_v30")
            with col_eu2:
                dagsats, timesats, krav_nok = calculate_eu_rates(arslonn, timer)
                st.info(f"**Beregnet Dagsats:** kr {dagsats:,.2f}\n**Beregnet Timesats:** kr {timesats:,.2f}\n**Refusjonskrav EU:** kr {krav_nok:,.2f}")

        with tab3:
            st.subheader("📅 Årshjul, Rapporteringskalender & Årsavslutning")
            st.markdown("### 🗓️ Tertialer & Rapporteringsfrister (KD / DFØ)")
            st.dataframe(pd.DataFrame(SCHEDULE_DATA), width="stretch", hide_index=True)


    # =========================================================================
    # CATEGORY 5: 🚀 FREMTID & KOMPETANSE
    # =========================================================================
    elif category == "🚀 Fremtid & Kompetanse":
        tab1, tab2 = st.tabs(["🔄 Xledger 2027 & Datavask", "🎯 Case-Quiz & Kompetanse"])

        with tab1:
            st.subheader("🔄 UiA Systemovergang til Xledger i 2027 — Datavask & Prosesskartlegging")
            st.markdown("### 📊 Unit4 (UBW) vs. Xledger (2027)")
            st.dataframe(pd.DataFrame(XLEDGER_WORKFLOW_MAP), width="stretch", hide_index=True)

            st.markdown("---")
            st.markdown("### 🧹 Masterdata Datavask-verktøy")
            if st.button("📥 Last inn demo-data for Masterdata Datavask", key="btn_demo_xledger_v30"):
                st.session_state["xl_demo"] = get_demo_xledger_data()
                st.success("Demo-data for Leverandørregister lastet inn!")

            if "xl_demo" in st.session_state:
                df_xl = st.session_state["xl_demo"]
                st.dataframe(df_xl, width="stretch")
                dups = df_xl[df_xl.duplicated(subset=["Org_Nr"], keep=False)]
                if not dups.empty:
                    st.warning(f"⚠️ Avdekket {len(dups)} potensielle duplikater på Org.Nr:")
                    st.dataframe(dups, width="stretch")

        with tab2:
            st.subheader("🎯 Case-Quiz & Kompetanseheving for Økonomimedarbeidere")
            st.session_state.setdefault("quiz_idx", 0)
            if st.button("🎲 Generer Nytt Sjekk-spørsmål", key="btn_gen_quiz_q_v30"):
                st.session_state["quiz_idx"] = (st.session_state["quiz_idx"] + 1) % len(QUIZ_QUESTIONS)

            q_data = QUIZ_QUESTIONS[st.session_state.get("quiz_idx", 0)]
            st.markdown(f"**Spørsmål:** {q_data['Spørsmål']}")
            user_ans = st.radio("Velg alternativ:", q_data["Alternativer"], key="radio_quiz_v30")
            
            if st.button("Sjekk Svar", key="btn_check_quiz_v30"):
                if user_ans == q_data["Fasit"]:
                    st.success(f"✅ Riktig! {q_data['Forklaring']}")
                else:
                    st.error(f"❌ Feil. Riktig svar er: {q_data['Fasit']}. {q_data['Forklaring']}")

if __name__ == "__main__":
    main()
