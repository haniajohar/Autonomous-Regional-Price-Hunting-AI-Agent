"""
Price Hunter - Phase 1.5: Daraz.pk with dedupe + product-page shipping check

Stage 1 (search):  scrape search results -> LLM filters real matches -> dedupe -> rank by price
Stage 2 (verify):  open the cheapest N product pages -> grab delivery/rating/stock lines
                   -> one batched LLM call -> real landed cost -> top 3

Usage:
    python agent.py "mechanical keyboard"
    python agent.py "mechanical keyboard" --fast     (skip stage 2)
"""
import json, os, random, re, sys, time
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

load_dotenv()

# ---------- Config ----------
SITES = {
    "Daraz": {
        "url": "https://www.daraz.pk/catalog/?q={q}",
        "link_contains": "/products/",
    },
}
MAX_CARDS = 40       # search-result cards sent to the LLM
CARD_CHARS = 300     # chars kept per card
VERIFY_TOP = 6       # how many product pages to open in stage 2
SNIPPET_LINES = 40   # max relevant lines kept per product page
CITY_LAT, CITY_LNG = 33.5651, 73.0169  # Rawalpindi

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def new_context(p):
    browser = p.chromium.launch(headless=False)
    ctx = browser.new_context(
        locale="en-PK", timezone_id="Asia/Karachi",
        geolocation={"latitude": CITY_LAT, "longitude": CITY_LNG},
        permissions=["geolocation"], viewport={"width": 1366, "height": 900},
        user_agent=UA,
    )
    return browser, ctx


def dismiss_popups(page):
    for sel in ["button:has-text('Close')", "[aria-label='close']", ".next-dialog-close"]:
        try:
            page.click(sel, timeout=800)
        except Exception:
            pass


# ---------- Stage 1: search page ----------
def fetch_cards(site: dict, query: str) -> list[dict]:
    url = site["url"].format(q=quote_plus(query))
    with sync_playwright() as p:
        browser, ctx = new_context(p)
        page = ctx.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        time.sleep(random.uniform(3, 5))
        dismiss_popups(page)
        for _ in range(5):
            page.mouse.wheel(0, 1200)
            time.sleep(random.uniform(0.8, 1.6))

        cards = page.evaluate(
            r"""(frag) => {
              const seen = new Set(), out = [];
              const priceRe = /Rs\.?\s?[\d,]+/i;
              for (const a of document.querySelectorAll(`a[href*="${frag}"]`)) {
                const href = a.href.split('?')[0];
                if (seen.has(href)) continue;
                let card = a;
                for (let i = 0; i < 7 && card.parentElement; i++) {
                  if (priceRe.test(card.innerText || '')) break;
                  card = card.parentElement;
                }
                const text = (card.innerText || '').replace(/\s+/g, ' ').trim();
                if (!priceRe.test(text)) continue;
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


# ---------- Stage 2: product pages ----------
def fetch_page_snippets(urls: list[str]) -> list[str]:
    """Open each product page; return only delivery/rating/stock-related lines."""
    out = []
    with sync_playwright() as p:
        browser, ctx = new_context(p)
        page = ctx.new_page()
        for i, u in enumerate(urls, 1):
            print(f"  [{i}/{len(urls)}] opening {u[:80]}")
            try:
                page.goto(u, wait_until="domcontentloaded", timeout=45000)
                time.sleep(random.uniform(2.5, 4))
                dismiss_popups(page)
                page.mouse.wheel(0, 600)
                time.sleep(random.uniform(1, 2))
                lines = page.evaluate(
                    r"""(maxLines) => {
                      const L = document.body.innerText.split('\n').map(s => s.trim()).filter(Boolean);
                      const re = /deliver|shipping|location|ratings?|reviews?|sold out|out of stock|unavailable|seller/i;
                      const keep = new Set();
                      L.forEach((l, i) => { if (re.test(l) && l.length < 160) {
                        keep.add(i); if (i + 1 < L.length) keep.add(i + 1); } });
                      return [...keep].sort((a, b) => a - b).slice(0, maxLines)
                              .map(i => L[i].slice(0, 120));
                    }""",
                    SNIPPET_LINES,
                )
                out.append("\n".join(lines))
            except Exception as e:
                print(f"     failed: {str(e)[:80]}")
                out.append("")
            time.sleep(random.uniform(1, 2))
        browser.close()
    return out


# ---------- LLM layer ----------
SEARCH_PROMPT = """You are a shopping data extractor. The user wants: "{query}".
Below are product cards scraped from a store page (prices in PKR).
Return ONLY a JSON list. One object per card:
{{"id": int, "title": str, "price": number|null, "shipping": number|null,
  "rating": number|null, "matches_request": bool, "in_stock": bool}}
Rules:
- price = current selling price as a plain number (no commas/currency).
- shipping = delivery fee if stated, 0 if "free delivery", else null.
- matches_request = false for accessories, replacement parts, keycaps-only,
  covers, membrane/"mechanical feeling" keyboards, or anything that is not the
  actual product requested.
- in_stock = false only if the card clearly says sold out / unavailable.
Cards:
{cards}"""

VERIFY_PROMPT = """For each product page snippet below (text lines from a Pakistani e-commerce
product page), extract delivery info. Return ONLY a JSON list, one object per snippet:
{{"id": int, "shipping": number|null, "free_delivery": bool, "eta": str|null,
  "deliver_to": str|null, "rating": number|null, "review_count": number|null,
  "in_stock": bool}}
Rules:
- shipping = the standard delivery fee in PKR as a number. 0 if free delivery.
  null if no fee is visible.
- deliver_to = the delivery location/city the page says it is showing, if any.
- eta = the delivery date range text, if any.
- in_stock = false only if the page clearly says out of stock / sold out.
Snippets:
{snips}"""

_WORKING_MODEL = None


def llm_json(prompt: str):
    global _WORKING_MODEL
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
        if _WORKING_MODEL:
            models = [_WORKING_MODEL]
        else:
            models = [os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"), "gemini-3.5-flash-lite"]
            try:
                skip = ("image", "tts", "live", "audio", "embedding", "thinking", "vision")
                for m in client.models.list():
                    n = m.name.replace("models/", "")
                    if "flash" in n and n not in models and not any(x in n for x in skip):
                        models.append(n)
            except Exception as e:
                print(f"  (could not list models: {e})")
            models = models[:6]
        raw, last_err = None, None
        for model in models:
            for attempt in range(3):
                try:
                    resp = client.models.generate_content(
                        model=model, contents=prompt,
                        config={"response_mime_type": "application/json"},
                    )
                    raw = resp.text
                    _WORKING_MODEL = model
                    break
                except Exception as e:
                    last_err = e
                    msg = str(e)
                    if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                        wait = 5 * (attempt + 1)
                        print(f"  {model} busy, retrying in {wait}s ...")
                        time.sleep(wait)
                    elif "404" in msg:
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
def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())[:40]


def rank(items, cards, store):
    """Filter, dedupe (same title+price), sort by price. Returns ALL valid items."""
    by_id = {c["id"]: c for c in cards}
    seen, good = set(), []
    for it in items:
        if not it.get("matches_request") or not it.get("in_stock", True) or not it.get("price"):
            continue
        key = (norm_title(it.get("title")), it["price"])
        if key in seen:
            continue
        seen.add(key)
        it["url"] = by_id.get(it["id"], {}).get("url", "")
        it["store"] = store
        good.append(it)
    return sorted(good, key=lambda x: x["price"])


def landed(it):
    ship = it.get("shipping")
    it["shipping_known"] = ship is not None
    it["landed"] = it["price"] + (ship or 0)
    return it


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fast = "--fast" in sys.argv
    query = " ".join(args) or "mechanical keyboard"

    candidates = []
    for store, cfg in SITES.items():
        print(f"[{store}] searching '{query}' ...")
        cards = fetch_cards(cfg, query)
        print(f"[{store}] {len(cards)} cards collected, asking LLM ...")
        if not cards:
            print(f"[{store}] no cards found (blocked, CAPTCHA, or layout changed).")
            continue
        items = llm_json(SEARCH_PROMPT.format(query=query, cards=json.dumps(cards, ensure_ascii=False)))
        ranked = rank(items, cards, store)
        print(f"[{store}] {len(ranked)} unique matching products")
        candidates += ranked

    if not candidates:
        print("No valid results.")
        return
    candidates = sorted(candidates, key=lambda x: x["price"])

    if not fast:
        top = candidates[:VERIFY_TOP]
        print(f"\nVerifying shipping on the {len(top)} cheapest product pages ...")
        snippets = fetch_page_snippets([c["url"] for c in top])
        snips = [{"id": i, "snippet": s[:1800]} for i, s in enumerate(snippets)]
        info = llm_json(VERIFY_PROMPT.format(snips=json.dumps(snips, ensure_ascii=False)))
        by_id = {d.get("id"): d for d in info if isinstance(d, dict)}
        verified = []
        for i, c in enumerate(top):
            d = by_id.get(i, {})
            if d.get("in_stock") is False:
                continue
            ship = 0 if d.get("free_delivery") else d.get("shipping")
            c["shipping"] = ship
            c["eta"] = d.get("eta")
            c["deliver_to"] = d.get("deliver_to")
            c["rating"] = d.get("rating") or c.get("rating")
            c["review_count"] = d.get("review_count")
            verified.append(c)
        pool = verified or top
        with open("debug.json", "w", encoding="utf-8") as f:
            json.dump({"snippets": snippets, "info": info}, f, ensure_ascii=False, indent=2)
    else:
        pool = candidates[:10]

    final = sorted([landed(c) for c in pool], key=lambda x: x["landed"])[:3]

    print("\n=== Top 3 by landed cost ===")
    for i, r in enumerate(final, 1):
        ship = "+ shipping unknown" if not r["shipping_known"] else (
            "+ free delivery" if r["shipping"] == 0 else f"+ Rs {r['shipping']:,.0f} delivery")
        print(f"{i}. {r['title'][:75]}")
        print(f"   Rs {r['price']:,.0f} {ship} = Rs {r['landed']:,.0f}")
        extra = []
        if r.get("rating"): extra.append(f"rating {r['rating']}")
        if r.get("review_count"): extra.append(f"{int(r['review_count'])} reviews")
        if r.get("eta"): extra.append(f"ETA {r['eta']}")
        if r.get("deliver_to"): extra.append(f"delivery shown for: {r['deliver_to']}")
        if extra: print("   " + " | ".join(extra))
        print(f"   {r['url']}")


if __name__ == "__main__":
    main()