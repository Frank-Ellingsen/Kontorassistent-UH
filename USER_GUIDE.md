# Brukerhandbok (User Guide) — UiA Okonomi-Assistent v21

Dette dokumentet gir en grundig innforing i hvordan du bruker, konfigurerer og drifter UiA Okonomi-Assistent (v21).

---

## Innholdsfortegnelse
1. Oppstart & Navigasjon
2. Hovedmoduler & Funksjonalitet
3. AI-Motorer & Konfigurasjon
4. Bruk av Eksempelfiler (Demo-data)
5. GitHub & Cloud Deployment

---

## 1. Oppstart & Navigasjon

Nar du apner applikasjonen i nettleseren, finner du Hovedmeny & Kategorier overst i venstre sidemeny.

### Modulgrupper:
1. Hjem & Dashbord: Oversikt over systemstatus, manedens viktigste internkontrollpaminnelser og hurtigsituasjoner.
2. Oppslag & Veiledning:
   - RAG-Sok & Rutineoppslag: Sok i regelverk med 12 forhandsdefinerte fagsporsmal.
   - Statens Kontoplan (R-102): Interaktiv tabell over kontoklassene 1–8.
   - Brukerstotte & E-postgenerator: Generer regelverksforankrede svar-eposter til ansatte/forskere.
3. Daglig Drift & Kontroll:
   - P2P & EHF-Innkjop: Internkontrollmatrise for innkjopskjeden (Fase 1–6) og PEPPOL/ELMA-guide.
   - Faktura, MVA & Bilagskorreksjon (SRS 3): MVA-omvendt avgiftsplikt og interaktiv storneringskalkulator.
   - Lonnsavstemming & A-Melding: SRS 25 sjekkliste, Altinn-avstemming og NAV-sykepengeoppfolging (konto 5800).
4. Periode- & Balanseavstemming:
   - Avstemming (section 3.3.6): Manedlig balansekontroll, fil-sammenligner og Word-protokoll generator.
   - BOA & EU-Kalkulator: Horisont Europa dagsatser (215-dagers regelen), agio/disagio og CFS-revisjonstester.
   - Arshjul & Arsavslutning: Tertial- og arsavslutningsfrister med sjekkliste.
5. Fremtid & Kompetanse:
   - Xledger 2027 Migrering: Unit4 vs. Xledger sammenligning og datavask for leverandormasterdata.
   - Case-Quiz: 10 interaktive kontrollsporsmal med umiddelbar fasit.

---

## 2. Hovedmoduler & Funksjonalitet

### Flytende Pop-up Chatbot Assistent
Overst til hoyre ved siden av tittelbanneret finner du knappen 'Apne Pop-up Chatbot'.
- Spretter opp uavhengig av hvilken fane du befinner deg i.
- Bevarer samtalelogg gjennom okten.
- Soker automatisk i Vektor-databasen og svarer ved hjelp av din valgte AI-motor (f.eks. Gemini Flash Lite).

### Generering av Word-Protokoller
I avstemmingsmodulene (Balanseavstemming og Lonnsavstemming) kan du fylle ut saldotall og trykke pa:
- Last ned Formell Avstemmingsprotokoll (.docx)
- Last ned Lonns- og Avgiftsprotokoll (.docx)

Filene genereres umiddelbart og inneholder ferdig oppstilte tabeller med godkjenningsfelt for to-manns-kontroll og revisjon.

---

## 3. AI-Motorer & Konfigurasjon

Du velger AI-motor i venstre sidemeny under Innstillinger & System:

- Ollama (Lokal, 100% Privat): Krever at Ollama kjorer lokalt (http://localhost:11434). Anbefalte modeller: llama3.1:latest, qwen2.5:7b, qwen2.5-coder:1.5b.
- Google Gemini (Sky-API): Innebygd stotte for:
  - Gemini Flash Lite (Lav kostnad) -> gemini-3.1-flash-lite
  - gemini-2.5-flash
  - gemini-2.5-pro
- OpenAI (Sky-API): Stotter gpt-4o-mini og gpt-4o.
- Anthropic Claude (Sky-API): Stotter claude-3-5-sonnet.

---

## 4. Bruk av Eksempelfiler (Demo-data)

Dersom du ikke har egne CSV/Excel-filer forhanden under en demonstrasjon eller test, finner du knapper for a laste inn ferdige eksempelfiler:
- Last inn demo-data (Hovedbok vs. Bank) i Balanseavstemming.
- Last inn demo-data for Lonnsavstemming i A-meldingsmodulen.
- Last inn demo-data for Masterdata Datavask i Xledger-fanen.

---

## 5. GitHub & Cloud Deployment

### Secrets Oppsett for Gemini API Key
Nar appen kjorer pa Streamlit Community Cloud, legger du inn API-nokkelen under Settings -> Secrets:

GEMINI_API_KEY = din_gemini_api_nokkel
OPENAI_API_KEY = din_openai_api_nokkel

Appen vil automatisk fange opp nokkelen dersom feltet i sidemenyen star tomt!
