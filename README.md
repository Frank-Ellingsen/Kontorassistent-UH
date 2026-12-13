# UiA Okonomi-Assistent v21 — Statlig Okonomistyring & Xledger Engine

En helhetlig, AI-drevet kontor-copilot og saksbehandlingsplattform utarbeidet for Okonomiseksjonen ved Universitetet i Agder (UiA).

Applikasjonen kombinerer to-trinns Hybrid RAG (ChromaDB Vektorsok + BM25 Nokkelordsok + Ollama/Gemini Re-ranking) med spesialiserte moduler for:
- P2P-innkjop og rammeavtaler
- BDM-kontroll og funksjonsskille
- MVA & bilagskorreksjon (SRS 3)
- Manedlig balanseavstemming (Bestemmelsene section 3.3.6)
- A-melding og lonnsavstemming (SRS 25)
- BOA/EU-prosjektkalkulatorer (Horisont Europa)
- Xledger 2027-migrering & masterdata-datavask
- Flytende Pop-up Chatbot Assistent

---

## Hovedfunksjonalitet

- Intelligent RAG-sok: Skanner handboker, SRS-standarder, Statens kontoplan (R-102) og lover med eksakte kildehenvisninger.
- Flytende Pop-up Chatbot (st.popover): Alltid tilgjengelig samtaleassistent med tilgang til vektordatabasen uansett fane.
- P2P & EHF-Innkjop: Sjekk av terskelverdier (200k/500k), 3-veismatching i skyen og BDM funksjonsskille.
- Faktura, MVA & Bilagskorreksjon (SRS 3): Handtering av 25 percent utgaende MVA pa Oppdragsforskning (SRS 9), MVA-snudd avregning pa utlandskjop, og to-trinns stornering.
- Avstemmingsmodul (Bestemmelsene section 3.3.6): Automatisk avviksanalysator mellom Hovedbok og Bank/Reskontro, samt generering av formell Word-avstemmingsprotokoll (.docx).
- Lonnsavstemming & A-Melding (SRS 25): Sammenlign A07/A08 Altinn-rapporter mot Hovedbok (skattetrekk, AGA), NAV-sykepengerefusjon (konto 5800) og nedlastbar Lonnsprotokoll.
- BOA & EU-Prosjekter: EU Horisont Europa 215-dagers dagsatskalkulator, valutajustering (agio/disagio) og CFS-revisjonsterskel (EUR 430 000).
- Xledger 2027 Migrering: Unit4 vs. Xledger prosesskartlegging og automatisk masterdata-renser.
- Case-Quiz & Kompetanse: 10-sporsmals egentesting pa statlig okonomiregelverk med umiddelbar fasit.
- Brukerstotte & E-postgenerator: Automatisk utforming av kildeforankrede svar-eposter til forskere og fakulteter.

---

## AI-Motorer & API-stotte

Appen stotter fleksibel veksling mellom lokale og skybaserte AI-modeller:
1. Ollama (Lokal, 100% Privat): Kjorer lokalt.
2. Google Gemini (Sky-API): Innebygd stotte for gemini-3.1-flash-lite, gemini-2.5-flash, gemini-2.5-pro.
3. OpenAI (Sky-API): Stotte for gpt-4o-mini, gpt-4o.
4. Anthropic Claude (Sky-API): Stotte for claude-3-5-sonnet.
5. Kun Kildeutdrag: Kjorer rent kildeoppslag uten generativ AI.

---

## Installasjon og Kkjoring

1. Installer avhengigheter:
   pip install -r requirements.txt

2. Start appen:
   streamlit run rag_app-v21.py
