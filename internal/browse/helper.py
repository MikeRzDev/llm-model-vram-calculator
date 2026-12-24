"""vramcalc price lookup helper: searches product listings with Camoufox.

Reads one JSON job from stdin:
  {"region": "mx-es", "max_results": 3, "delay": 1.5, "timeout": 25,
   "retailers": [{"name", "domain", "search": "https://.../s?k={q}", "product": "<regex>",
                  "cookies": [...], "price_selector": "...", "wait": 2}],
   "domains": [...],            # search-engine fallback filter when no retailers
   "proxy": {"server": "http://host:port", "username": "", "password": ""},
   "jobs": [{"id": "p0", "query": "RTX 3060 12GB"}]}

With retailers, each job is searched on every retailer's own search page;
without, through DuckDuckGo (which may answer automated searches with a
challenge).

Writes one JSON line per job to stdout:
  {"id": "p0", "listings": [{"retailer", "url", "name", "price", "currency", "availability", "condition", "how"}],
   "blocked": ["Insight"], "error": null}

Progress goes to stderr as "progress <done> <total>", and what it is doing as
'event {"kind": "search" | "page" | "price" | "note", "text": "..."}' lines.
It only reads public pages: no logins, no carts, no form submissions.

With the argument "serve" it keeps one browser open for a model to drive. The
first stdin line is the configuration (retailers, proxy, region, timeout);
every later line is one command, answered by one JSON line on stdout:
  {"id": 1, "op": "shop_search", "retailer": "Amazon", "query": "RTX 5090"}
      -> {"id": 1, "ok": true, "results": [{"title", "url"}]}
  {"id": 2, "op": "web_search", "query": "..."}          -> the same shape
  {"id": 3, "op": "open", "url": "https://..."}
      -> {"id": 3, "ok": true, "page": {"url", "title", "name", "price", "currency",
                                         "availability", "condition", "how", "retailer", "text"}}
A failure is {"id": n, "ok": false, "error": "..."}.
"""

import asyncio
import ipaddress
import json
import re
import socket
import sys
import urllib.parse

from camoufox.async_api import AsyncCamoufox

SKIP_HOSTS = (
    "duckduckgo.com", "google.", "bing.com", "youtube.com", "reddit.com", "wikipedia.org",
    "facebook.com", "instagram.com", "tiktok.com", "x.com", "twitter.com", "pinterest.",
    "techpowerup.com", "nvidia.com", "amd.com", "intel.com", "pcpartpicker.com/forums",
)

EXTRACT = r"""(custom) => {
  const out = {name: null, price: null, currency: null, availability: null, condition: null, how: null};
  // Pull "US $1,299.99" / "1.299,00 €" / "$282.99" out of element text.
  const priceIn = (s) => {
    const m = (s || '').replace(/\s+/g, ' ').match(/(?:[A-Z]{2,3}\s?)?[$€£¥₹]?\s?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{1,2})?(?:\s?[$€£¥₹])?/);
    return m && /\d/.test(m[0]) ? m[0].trim() : null;
  };
  if (custom) {
    for (const sel of custom.split('||')) {
      const e = document.querySelector(sel.trim());
      const p = e && priceIn(e.textContent);
      if (p) { out.price = p; out.how = 'retailer'; break; }
    }
  }
  const visit = (o) => {
    if (!o || typeof o !== 'object' || out.done) return;
    if (Array.isArray(o)) { o.forEach(visit); return; }
    if (o['@graph']) visit(o['@graph']);
    const types = [].concat(o['@type'] || []).map(String);
    if (types.includes('Product') || types.includes('ProductGroup')) {
      const offers = [].concat(o.offers || []);
      for (const of of offers) {
        const spec = of.priceSpecification ? [].concat(of.priceSpecification)[0] : {};
        const p = of.price ?? of.lowPrice ?? spec.price;
        if (p !== undefined && p !== null && p !== '') {
          out.name = o.name || out.name;
          out.condition = of.itemCondition || o.itemCondition || null;
          if (!out.price) {
            out.price = String(p);
            out.currency = of.priceCurrency || spec.priceCurrency || null;
            out.how = 'json-ld';
          }
          out.availability = of.availability || null;
          out.done = true;
          return;
        }
      }
      if (o.hasVariant) visit(o.hasVariant);
    }
  };
  for (const s of document.querySelectorAll('script[type="application/ld+json"]')) {
    try { visit(JSON.parse(s.textContent)); } catch (e) {}
  }
  const meta = (sel) => { const m = document.querySelector(sel); return m ? m.getAttribute('content') : null; };
  if (!out.price) {
    const p = meta('meta[property="product:price:amount"], meta[property="og:price:amount"], meta[itemprop="price"]');
    if (p) {
      out.price = p;
      out.currency = meta('meta[property="product:price:currency"], meta[property="og:price:currency"], meta[itemprop="priceCurrency"]');
      out.how = 'meta';
    }
  }
  if (!out.price) {
    const e = document.querySelector('[itemprop="price"]');
    if (e) {
      out.price = e.getAttribute('content') || e.textContent.trim();
      const c = document.querySelector('[itemprop="priceCurrency"]');
      out.currency = c ? (c.getAttribute('content') || c.textContent.trim()) : null;
      out.how = 'microdata';
    }
  }
  if (!out.price) {
    const sels = ['#corePrice_feature_div .a-offscreen', '.a-price .a-offscreen', '.ui-pdp-price__second-line .andes-money-amount',
                  '[data-testid="price"]', '[data-test="product-price"]', '.product-price', '.price'];
    for (const sel of sels) {
      const e = document.querySelector(sel);
      const p = e && priceIn(e.textContent);
      if (p) { out.price = p; out.how = 'dom'; break; }
    }
  }
  const h1 = document.querySelector('h1');
  out.name = (out.name || (h1 && h1.textContent.trim()) || document.title || '').slice(0, 200);
  delete out.done;
  return out;
}"""


KEEP_PARAMS = ("skuid", "item", "id", "sku", "pid")


def clean_url(url):
    """Drop tracking parameters; keep the few that identify a product."""
    try:
        u = urllib.parse.urlparse(url)
    except ValueError:
        return url
    q = [(k, v) for k, v in urllib.parse.parse_qsl(u.query) if k.lower() in KEEP_PARAMS]
    path = re.sub(r"/ref=[^/]*$", "", u.path)  # Amazon /ref=sr_1_1
    return urllib.parse.urlunparse((u.scheme, u.netloc, path, "", urllib.parse.urlencode(q), ""))


def host(url):
    try:
        return urllib.parse.urlparse(url).hostname or ""
    except ValueError:
        return ""


# Search / category pages list many products; their structured data
# describes whichever came first, so only product pages are read.
LISTING_HINTS = ("/search", "/buscar", "/busqueda", "/s?", "?q=", "&q=", "?k=", "/category", "/categoria",
                 "/collections/", "/c/", "/tag/", "/blog/", "/review", "/compare")


def wanted(url, domains):
    h = host(url)
    low = url.lower()
    if not h or any(s in h or s in url for s in SKIP_HOSTS) or low.endswith(".pdf"):
        return False
    if h.startswith("listado.") or any(x in low for x in LISTING_HINTS):
        return False
    return not domains or any(h == d or h.endswith("." + d) for d in domains)


def has_price(p):
    """A real, non-zero price (placeholders like "0.00" are dropped)."""
    digits = "".join(c for c in str(p or "") if c.isdigit())
    return bool(digits) and int(digits) > 0


LINKS = "els => els.map(e => [e.href, (e.innerText || e.getAttribute('aria-label') || e.title || '').replace(/\\s+/g, ' ').trim().slice(0, 160)])"


async def links_of(page, selector):
    """The links of a page as [href, text]. A page that redirects while it is
    read ("execution context was destroyed") is read again once it settles."""
    for attempt in range(3):
        try:
            return await page.eval_on_selector_all(selector, LINKS)
        except Exception as e:
            if attempt == 2 or "context was destroyed" not in str(e).lower() and "navigation" not in str(e).lower():
                raise
            try:
                await page.wait_for_load_state("domcontentloaded", timeout=10000)
            except Exception:
                pass
            await asyncio.sleep(1)


async def search_hits(page, query, region, timeout):
    """Web search results as {"url", "title"}, in order; None when blocked."""
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
    if region:
        url += "&kl=" + urllib.parse.quote(region)
    await page.goto(url, timeout=timeout * 1000, wait_until="domcontentloaded")
    if await blocked(page):
        return None
    out, seen = [], set()
    for href, title in await links_of(page, "a.result__a"):
        # DuckDuckGo wraps results as /l/?uddg=<target>; ads go through y.js.
        q = urllib.parse.urlparse(href)
        if "y.js" in q.path:
            continue
        target = urllib.parse.parse_qs(q.query).get("uddg", [href])[0]
        if target.startswith("http") and target not in seen:
            seen.add(target)
            out.append({"url": target, "title": title})
    return out


async def search(page, query, region, timeout):
    hits = await search_hits(page, query, region, timeout)
    return None if hits is None else [h["url"] for h in hits]


BLOCK_HINTS = ("access denied", "are you a human", "attention required", "you have been blocked",
               "robot or human", "verify you are human", "captcha", "unusual traffic", "bots use duckduckgo")


async def blocked(page):
    """True when the site answered with a bot / access challenge."""
    try:
        text = ((await page.title()) + " " + await page.evaluate(
            "document.body ? document.body.innerText.slice(0, 400) : ''")).lower()
    except Exception:
        return False
    return any(h in text for h in BLOCK_HINTS)


async def settle(page, wait):
    try:
        await page.wait_for_load_state("networkidle", timeout=5000)
    except Exception:
        pass
    if wait:
        await asyncio.sleep(wait)


async def listing(page, url, timeout, selector=None, wait=0):
    await page.goto(url, timeout=timeout * 1000, wait_until="domcontentloaded")
    await settle(page, wait)
    data = await page.evaluate(EXTRACT, selector)
    data["url"] = clean_url(page.url)
    return data


async def retailer_hits(page, r, query, timeout):
    """Products from a retailer's own search page as {"url", "title"}, in
    result order; None when the site refused."""
    url = r["search"].replace("{q}", urllib.parse.quote_plus(query))
    await page.goto(url, timeout=timeout * 1000, wait_until="domcontentloaded")
    await settle(page, r.get("wait", 0))
    if await blocked(page):
        return None
    links = await links_of(page, "a[href]")
    pat = re.compile(r["product"]) if r.get("product") else None
    out, seen = [], {}
    for href, title in links:
        h = host(href)
        if not h or not (h == r["domain"] or h.endswith("." + r["domain"])):
            continue
        if pat and not pat.search(href):
            continue
        key = re.sub(r"[?#].*$", "", href)
        key = re.sub(r"/(ref=|reviews|questions).*$", "", key)
        if key in seen:
            # a product card links several times (image, title): keep the text
            if len(title) > len(out[seen[key]]["title"]):
                out[seen[key]]["title"] = title
            continue
        if not pat and not wanted(href, [r["domain"]]):
            continue
        seen[key] = len(out)
        out.append({"url": href, "title": title})
    return out


async def retailer_search(page, r, query, timeout):
    """Product URLs from a retailer's own search page, in result order."""
    hits = await retailer_hits(page, r, query, timeout)
    return None if hits is None else [h["url"] for h in hits]


def event(kind, text):
    """Tell the caller what is happening, as it happens (shown as progress)."""
    print("event " + json.dumps({"kind": kind, "text": str(text)[:300]}), file=sys.stderr, flush=True)


async def run_job(browser, job, cfg, sem, progress):
    res = {"id": job["id"], "listings": [], "blocked": [], "error": None}
    try:
        if cfg.get("retailers"):
            for r in cfg["retailers"]:
                async with sem:
                    page = await browser.new_page()
                    try:
                        event("search", f"{r['name']}: {job['query']}")
                        urls = await retailer_search(page, r, job["query"], cfg["timeout"])
                        if urls is None:
                            event("note", f"{r['name']} refused automated access; skipped")
                            res["blocked"].append(r["name"])
                            continue
                        for u in urls[: cfg["max_results"]]:
                            await asyncio.sleep(cfg["delay"])
                            event("page", u)
                            try:
                                data = await listing(page, u, cfg["timeout"], r.get("price_selector"), r.get("wait", 0))
                            except Exception as e:
                                print(f"skip {u}: {e}", file=sys.stderr)
                                continue
                            if await blocked(page):
                                event("note", f"{r['name']} refused automated access; skipped")
                                res["blocked"].append(r["name"])
                                break
                            if has_price(data.get("price")):
                                data["retailer"] = r["name"]
                                res["listings"].append(data)
                                event("price", f"{data.get('price')} {data.get('currency') or ''} at {r['name']}: {data.get('name') or job['query']}")
                    except Exception as e:
                        print(f"{r['name']}: {e}", file=sys.stderr)
                    finally:
                        await page.close()
                    await asyncio.sleep(cfg["delay"])
        else:
            async with sem:
                page = await browser.new_page()
                try:
                    domains = job.get("domains") or cfg.get("domains") or []
                    event("search", job["query"])
                    urls = await search(page, job["query"], cfg.get("region"), cfg["timeout"])
                    if urls is None:
                        res["blocked"].append("DuckDuckGo")
                        urls = []
                    for u in [u for u in urls if wanted(u, domains)][: cfg["max_results"]]:
                        await asyncio.sleep(cfg["delay"])
                        event("page", u)
                        try:
                            data = await listing(page, u, cfg["timeout"])
                        except Exception as e:
                            print(f"skip {u}: {e}", file=sys.stderr)
                            continue
                        if has_price(data.get("price")):
                            data["retailer"] = host(data["url"]).removeprefix("www.")
                            res["listings"].append(data)
                            event("price", f"{data.get('price')} {data.get('currency') or ''} at {data['retailer']}: {data.get('name') or job['query']}")
                finally:
                    await page.close()
    except Exception as e:
        res["error"] = str(e)[:300]
    progress()
    print(json.dumps(res), flush=True)


async def main():
    cfg = json.load(sys.stdin)
    cfg.setdefault("max_results", 3)
    cfg.setdefault("delay", 1.5)
    cfg.setdefault("timeout", 25)
    jobs = cfg.get("jobs", [])
    done = [0]

    def progress():
        done[0] += 1
        print(f"progress {done[0]} {len(jobs)}", file=sys.stderr, flush=True)

    print(f"progress 0 {len(jobs)}", file=sys.stderr, flush=True)
    opts = {"headless": True, "block_images": True}
    if cfg.get("locale"):
        opts["locale"] = cfg["locale"]
    if cfg.get("proxy"):
        opts["proxy"] = cfg["proxy"]
    async with AsyncCamoufox(**opts) as browser:
        # One context for the run, so retailer preference cookies (currency,
        # country) apply to every tab.
        ctx = await browser.new_context()
        cookies = [c for r in cfg.get("retailers", []) for c in r.get("cookies", [])]
        if cookies:
            await ctx.add_cookies(cookies)
        await ctx.route("**/*", guard)
        sem = asyncio.Semaphore(cfg.get("concurrency", 3))
        await asyncio.gather(*(run_job(ctx, j, cfg, sem, progress) for j in jobs))
        await ctx.close()


# A model chooses the pages in serve mode, and what it reads on the web can
# try to steer it. So the browser itself refuses requests, for a page or for
# something a page loads, to a host that is or resolves to this machine or a
# private network: the check is on the address the name resolves to, not on
# how the name is spelled. Playwright shows a route only the first address of
# a chain of redirects, so a redirect is not stopped here: "open" checks where
# the page ended up and returns nothing of a private one.
_HOSTS = {}


def public_host(name):
    """False for a host that is, or resolves to, a non-public address."""
    h = (name or "").rstrip(".").lower()
    if h in _HOSTS:
        return _HOSTS[h]
    ok = bool(h) and h != "localhost" and not h.endswith((".localhost", ".local", ".internal", ".lan"))
    if ok:
        try:
            addrs = {i[4][0] for i in socket.getaddrinfo(h, None)}
        except OSError:
            addrs = set()  # it does not resolve: the request fails on its own
        for a in addrs:
            ip = ipaddress.ip_address(a.split("%")[0])
            if ip.version == 6 and ip.ipv4_mapped:
                ip = ip.ipv4_mapped
            if not ip.is_global:  # loopback, private, link-local, shared, reserved...
                ok = False
    _HOSTS[h] = ok
    return ok


async def public_url(url):
    scheme = url.split(":", 1)[0].lower()
    if scheme in ("about", "data", "blob"):
        return True  # no network
    if scheme not in ("http", "https", "ws", "wss"):
        return False
    return await asyncio.get_running_loop().run_in_executor(None, public_host, host(url))


async def guard(route):
    if await public_url(route.request.url):
        await route.continue_()
    else:
        await route.abort("blockedbyclient")


def retailer_for(cfg, url):
    h = host(url)
    for r in cfg.get("retailers", []):
        if h == r["domain"] or h.endswith("." + r["domain"]):
            return r
    return None


async def handle(page, cmd, cfg):
    """Run one command of a model driving the browser."""
    op, timeout = cmd.get("op"), cfg["timeout"]
    if op == "shop_search":
        want = str(cmd.get("retailer", "")).strip().lower()
        r = next((x for x in cfg.get("retailers", []) if want in (x["name"].lower(), x["domain"].lower())), None)
        if r is None:
            names = ", ".join(x["name"] for x in cfg.get("retailers", []))
            return {"ok": False, "error": f"unknown shop {cmd.get('retailer')!r}; the shops are: {names}"}
        hits = await retailer_hits(page, r, str(cmd.get("query", "")), timeout)
        if hits is None:
            return {"ok": False, "error": f"{r['name']} refused automated access; try another shop"}
        return {"ok": True, "results": hits[: int(cmd.get("max", 8))]}
    if op == "web_search":
        hits = await search_hits(page, str(cmd.get("query", "")), cfg.get("region"), timeout)
        if hits is None:
            return {"ok": False, "error": "the search engine refused automated access; search a shop instead"}
        return {"ok": True, "results": hits[: int(cmd.get("max", 8))]}
    if op == "open":
        url = str(cmd.get("url", ""))
        if not url.lower().startswith(("http://", "https://")) or not await public_url(url):
            return {"ok": False, "error": f"{host(url) or url} is not a public web address"}
        r = retailer_for(cfg, url)
        data = await listing(page, url, timeout, r.get("price_selector") if r else None, r.get("wait", 0) if r else 0)
        if not await public_url(page.url):
            # it ended up somewhere private (a redirect): nothing of it is returned
            where = host(page.url) or page.url
            await page.goto("about:blank")
            return {"ok": False, "error": f"the page redirected to {where}, which is not a public web address"}
        if await blocked(page):
            return {"ok": False, "error": f"{host(url)} refused automated access; try another shop"}
        if not has_price(data.get("price")):
            data["price"] = None
        data["title"] = (await page.title())[:200]
        data["retailer"] = r["name"] if r else host(data["url"]).removeprefix("www.")
        data["text"] = await page.evaluate(
            "document.body ? document.body.innerText.replace(/\\s+/g, ' ').trim().slice(0, 2000) : ''")
        return {"ok": True, "page": data}
    return {"ok": False, "error": f"unknown op {op!r}"}


async def serve():
    cfg = json.loads(sys.stdin.readline())
    cfg.setdefault("timeout", 25)
    opts = {"headless": True, "block_images": True}
    if cfg.get("locale"):
        opts["locale"] = cfg["locale"]
    if cfg.get("proxy"):
        opts["proxy"] = cfg["proxy"]
    async with AsyncCamoufox(**opts) as browser:
        ctx = await browser.new_context()
        cookies = [c for r in cfg.get("retailers", []) for c in r.get("cookies", [])]
        if cookies:
            await ctx.add_cookies(cookies)
        await ctx.route("**/*", guard)
        page = await ctx.new_page()
        print(json.dumps({"ready": True}), flush=True)
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            try:
                cmd = json.loads(line)
            except ValueError:
                continue
            res = {"id": cmd.get("id")}
            try:
                res.update(await handle(page, cmd, cfg))
            except Exception as e:
                res.update({"ok": False, "error": str(e)[:300]})
            print(json.dumps(res), flush=True)
        await ctx.close()


if __name__ == "__main__":
    asyncio.run(serve() if sys.argv[1:2] == ["serve"] else main())
