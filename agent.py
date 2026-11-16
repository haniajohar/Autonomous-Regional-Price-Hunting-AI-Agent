"""
Price Hunter - Phase 1: single-site prototype (Daraz.pk)

Flow: build search URL (relevance order) -> load in real browser ->
      collect product cards as compact text -> LLM extracts/filters ->
      Python ranks by landed cost -> print top 3.

Usage:  python agent.py "mechanical keyboard"
"""
import json, os, random, sys, time
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

load_dotenv()

# ---------- Site configs (add more sites here in Phase 2) ----------
SITES = {
    "Daraz": {
        "url": "https://www.daraz.pk/catalog/?q={q}",
        "link_contains": "/products/",
        "base": "https://www.daraz.pk",
    },
}

MAX_CARDS = 40          # cap tokens sent to the LLM
CARD_CHARS = 300        # trim each card's text


# ---------- Browser layer ----------
def fetch_cards(site: dict, query: str) -> list[dict]:
    """Load the search page and return [{id, text, url}] with minimal text."""
    url = site["url"].format(q=quote_plus(query))
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)  # headful passes more bot checks
        ctx = browser.new_context(
            locale="en-PK",
            timezone_id="Asia/Karachi",
            geolocation={"latitude": 33.5651, "longitude": 73.0169},  # Rawalpindi
            permissions=["geolocation"],
            viewport={"width": 1366, "height": 900},
            user_agent=("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
        )
        page = ctx.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        time.sleep(random.uniform(3, 5))

        # dismiss common pop-ups if present (best-effort)
        for sel in ["button:has-text('Close')", "[aria-label='close']", ".next-dialog-close"]:
            try:
                page.click(sel, timeout=1000)
            except Exception:
                pass

        # scroll to trigger lazy loading
        for _ in range(5):
            page.mouse.wheel(0, 1200)
            time.sleep(random.uniform(0.8, 1.6))

        # For each product link, climb up to the smallest ancestor whose text
        # contains a price ("Rs. 1,234"), so each card includes title + price.
        cards = page.evaluate(
            """(frag) => {
              const seen = new Set(), out = [];
              const priceRe = /Rs\\.?\\s?[\\d,]+/i;
              for (const a of document.querySelectorAll(`a[href*="${frag}"]`)) {
                const href = a.href.split('?')[0];
                if (seen.has(href)) continue;
                let card = a;
                for (let i = 0; i < 7 && card.parentElement; i++) {
                  if (priceRe.test(card.innerText || '')) break;
                  card = card.parentElement;
                }
                const text = (card.innerText || '').replace(/\\s+/g, ' ').trim();
                if (!priceRe.test(text)) continue;   // skip tiles with no price
                seen.add(href);
                out.push({text, url: href});
              }
              return out;
            }""",
            site["link_contains"],
        )
        browser.close()

    cards = cards[:MAX_CARDS]
    return [{"id": i, "text": c["text"][:CARD_CHARS], "url": c["url"]} for i, c in enumerate(cards)]


# ---------- LLM layer ----------
PROMPT = """You are a shopping data extractor. The user wants: "{query}".
Below are product cards scraped from a store page (prices in PKR).
Return ONLY a JSON list. One object per card:
{{"id": int, "title": str, "price": number|null, "shipping": number|null,
  "rating": number|null, "matches_request": bool, "in_stock": bool}}
Rules:
- price = current selling price as a plain number (no commas/currency).
- shipping = delivery fee if stated, 0 if "free delivery", else null.
- matches_request = false for accessories, replacement parts, keycaps-only,
  covers, or anything that is not the actual product requested.
- in_stock = false only if the card clearly says sold out / unavailable.
Cards:
{cards}"""


def llm_json(prompt: str):
    backend = os.getenv("LLM_BACKEND", "gemini")
    if backend == "ollama":
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
                  "prompt": prompt, "stream": False, "format": "json"},
            timeout=300,
        )
        raw = r.json()["response"]
    else:
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        # primary model, a known fallback, then any other Flash models this key can use
        models = [os.getenv("GEMINI_MODEL", "gemini-3.8-flash"), "gemini-3.5-flash-lite"]
        try:
            skip = ("image", "tts", "live", "audio", "embedding", "thinking", "vision")
            for m in client.models.list():
                n = m.name.replace("models/", "")
                if "flash" in n and n not in models and not any(x in n for x in skip):
                    models.append(n)
        except Exception as e:
            print(f"  (could not list models: {e})")
        models = models[:6]
        print(f"  models to try: {models}")
        raw, last_err = None, None
        for model in models:
            for attempt in range(3):
                try:
                    resp = client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config={"response_mime_type": "application/json"},
                    )
                    raw = resp.text
                    break
                except Exception as e:
                    last_err = e
                    msg = str(e)
                    if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                        wait = 5 * (attempt + 1)
                        print(f"  {model} busy, retrying in {wait}s ...")
                        time.sleep(wait)
                    elif "404" in msg:
                        print(f"  {model} not available, trying next model")
                        break
                    else:
                        raise
            if raw:
                break
        if not raw:
            raise RuntimeError(f"All Gemini models failed: {last_err}")
    data = json.loads(raw)
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return data


# ---------- Ranking ----------
def rank(items: list[dict], cards: list[dict], store: str, top_n=3) -> list[dict]:
    by_id = {c["id"]: c for c in cards}
    good = []
    for it in items:
        if not it.get("matches_request") or not it.get("in_stock", True) or not it.get("price"):
            continue
        ship = it.get("shipping")
        it["landed"] = it["price"] + (ship or 0)
        it["shipping_known"] = ship is not None
        it["url"] = by_id.get(it["id"], {}).get("url", "")
        it["store"] = store
        good.append(it)
    return sorted(good, key=lambda x: x["landed"])[:top_n]


def main():
    query = " ".join(sys.argv[1:]) or "mechanical keyboard"
    all_results = []
    for store, cfg in SITES.items():
        print(f"[{store}] searching '{query}' ...")
        cards = fetch_cards(cfg, query)
        print(f"[{store}] {len(cards)} cards collected, asking LLM ...")
        if not cards:
            print(f"[{store}] no cards found (blocked, CAPTCHA, or layout changed).")
            continue

        print("\n--- SAMPLE CARDS (what the LLM sees) ---")
        for c in cards[:4]:
            print(c["id"], "|", c["text"])

        items = llm_json(PROMPT.format(query=query, cards=json.dumps(cards, ensure_ascii=False)))

        print(f"\n--- LLM returned {len(items)} items; first 3: ---")
        for it in items[:3]:
            print(it)
        with open("debug.json", "w", encoding="utf-8") as f:
            json.dump({"cards": cards, "items": items}, f, ensure_ascii=False, indent=2)

        all_results += rank(items, cards, store, top_n=10)

    top = sorted(all_results, key=lambda x: x["landed"])[:3]
    print("\n=== Top 3 cheapest ===")
    if not top:
        print("No valid results. Open debug.json to see what the LLM returned.")
    for i, r in enumerate(top, 1):
        ship = "shipping unknown" if not r["shipping_known"] else f"+ Rs {r.get('shipping', 0):,.0f} delivery"
        print(f"{i}. {r['title'][:70]}\n   Rs {r['price']:,.0f} {ship} = Rs {r['landed']:,.0f}"
              f"  | rating {r.get('rating')} | {r['store']}\n   {r['url']}")


if __name__ == "__main__":
    main()