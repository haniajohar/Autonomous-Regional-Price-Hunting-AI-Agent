# Price Hunter (Phase 1)

## Setup
    python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    playwright install chromium
    cp .env.example .env     # add your free Gemini key

## Run
    python agent.py "mechanical keyboard"

## Use a local model instead
    ollama pull llama3.1:8b
    # in .env:  LLM_BACKEND=ollama

## Roadmap
- Phase 2: add PriceOye / OLX entries in SITES, a search step to discover stores per city,
  and a delivery-location step per site (set city in the site's location picker).
- Phase 3: second LLM verification pass on each product page, then a Streamlit UI.
