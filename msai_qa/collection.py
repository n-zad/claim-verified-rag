"""Collect sources: fetch HTML, strip page chrome, and convert to DoclingDocument JSON.

    python -m msai_qa.collection                          # every source in sources.json
    python -m msai_qa.collection --sources ms-ai-regular-session
    python -m msai_qa.collection --no-fetch               # reconvert the saved raw files
    python -m msai_qa.collection --keep-going             # skip failing sources, report them

Raw HTML is saved unchanged in raw/. Links are listed by page region before navigation,
sidebar, and footer regions are removed; only the cleaned main content is converted.
PDF sources are read from their raw_path. A missing PDF is downloaded there, except from
catalog.sjsu.edu, which blocks automated requests, so catalog files (HTML or PDF) are saved
by hand and never fetched. Requests to one host are spaced at least --delay seconds apart
(default 1). A full run also rewrites discovery.json.
"""

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

from . import paths, utils
from .corpus import docling_path, load_sources

# Page regions whose links are labeled separately and whose content is never converted.
# The sidebar selectors include SJSU's local navigation.
REGION_SELECTORS = {
    "footer": 'footer, [role="contentinfo"], #footer, .footer',
    "sidebar": (
        'aside, [role="complementary"], [id*="sidebar"], [class*="sidebar"], '
        "#sjsu-localnav, #sitenav, #sitenav-mobile"
    ),
    "navigation": 'nav, [role="navigation"], #navigation, .navigation, .navbar',
}
# Hosts that answer scripted requests with a bot challenge: their files are saved by hand.
BROWSER_ONLY_HOSTS = {"catalog.sjsu.edu"}

# The first match is the page's main content; the body is the fallback.
MAIN_SELECTORS = ("main", '[role="main"]', "#acalog-content", "td.block_content", "#content", "article")


def fetch_html(source, dataset_dir, timeout=30):
    """Save the page's bytes unchanged at raw_path; return the final (redirected) URL."""
    import requests

    response = requests.get(source["url"], timeout=timeout)
    response.raise_for_status()
    if response.status_code != 200 or not response.content.strip():
        raise ValueError(f"No complete HTML document returned for {source['url']}")
    raw_path = utils.safe_path(dataset_dir, source["raw_path"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(response.content)
    return response.url


def fetch_pdf(source, dataset_dir, timeout=60):
    """Download a PDF source to raw_path, refusing browser-only hosts and non-PDF replies."""
    import requests
    raw_path = utils.safe_path(dataset_dir, source["raw_path"])
    host = urlparse(source["url"]).netloc.lower()
    if host in BROWSER_ONLY_HOSTS:
        raise FileNotFoundError(f"Place the supplied PDF at {raw_path}: {host} blocks scripted "
                                "requests, so save it from a browser")
    response = requests.get(source["url"], timeout=timeout)
    response.raise_for_status()
    if response.status_code != 200 or not response.content.startswith(b"%PDF-"):
        raise ValueError(f"No PDF document returned for {source['url']}")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(response.content)
    return raw_path


def preprocess_html(payload, source_page):
    """Return (cleaned HTML holding only the main content, discovered link rows).

    Each link row has url, label, location (main content, sidebar, navigation, footer), and
    source_page. Only HTTP(S) links are kept; identical rows are collapsed.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(payload, "html.parser")
    base = soup.find("base", href=True)
    base_url = urljoin(source_page, base["href"]) if base else source_page
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    regions = {name: soup.select(selector) for name, selector in REGION_SELECTORS.items()}
    region_ids = {name: {id(node) for node in nodes} for name, nodes in regions.items()}
    main = next(
        (node for selector in MAIN_SELECTORS if (node := soup.select_one(selector)) is not None),
        soup.body or soup,
    )

    links = []
    seen = set()
    for anchor in soup.select("a[href]"):
        href = anchor["href"].strip()
        url = urljoin(base_url, href)
        if not href or href == "#" or urlparse(url).scheme not in {"http", "https"}:
            continue
        ancestors = {id(node) for node in anchor.parents}
        location = next(
            (name for name, node_ids in region_ids.items() if ancestors & node_ids),
            "main content" if id(main) in ancestors else None,
        )
        if location is None:
            continue
        image = anchor.find("img", alt=True)
        label = (anchor.get_text(" ", strip=True) or anchor.get("aria-label", "")
                 or (image["alt"] if image else ""))
        row = {"url": url, "label": label, "location": location, "source_page": source_page}
        key = tuple(row.values())
        if key not in seen:
            links.append(row)
            seen.add(key)

    for nodes in regions.values():
        for node in nodes:
            node.extract()
    for node in main.select("script, style, noscript, template"):
        node.decompose()
    for anchor in main.select("a[href]"):
        anchor["href"] = urljoin(base_url, anchor["href"])
    if not main.get_text(strip=True):
        raise ValueError(f"No main content found on {source_page}")

    cleaned = BeautifulSoup('<!doctype html><html><head><meta charset="utf-8">'
                            "<title></title></head><body></body></html>", "html.parser")
    cleaned.title.string = title
    # Move the selected content into a separate document; the raw file is never edited.
    cleaned.body.extend(list(main.contents))
    return str(cleaned), links


def new_converter():
    """One Docling converter for a whole batch (PDF layout models load on first use)."""
    from docling.document_converter import DocumentConverter
    return DocumentConverter()


def convert_to_docling(input_path, output_path, converter=None):
    """Convert one HTML/PDF file and save the DoclingDocument JSON, images as placeholders."""
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc import ImageRefMode

    result = (converter or new_converter()).convert(Path(input_path), raises_on_error=False)
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError(f"Docling could not convert {Path(input_path).name}: {result.status}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.document.save_as_json(output_path, image_mode=ImageRefMode.PLACEHOLDER)
    return output_path


class Throttle:
    """Space requests to the same host at least `delay` seconds apart."""

    def __init__(self, delay):
        self.delay = delay
        self.last = {}

    def wait(self, url):
        host = urlparse(url).netloc.lower()
        elapsed = time.monotonic() - self.last.get(host, -math.inf)
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self.last[host] = time.monotonic()


class CollectionError(RuntimeError):
    """Sources failed in a keep-going run; the others were converted and saved."""

    def __init__(self, failures, outputs):
        self.failures, self.outputs = failures, outputs  # failures: slug -> error message
        super().__init__(f"{len(failures)} source(s) failed: {', '.join(failures)}")


def collect_source(source, dataset_dir, temporary, fetch, converter, throttle):
    """Fetch (HTML, or a missing PDF), clean, and convert one source; return (path, links)."""
    raw_path = utils.safe_path(dataset_dir, source["raw_path"])
    input_path, links = raw_path, []
    if source["format"] == "html":
        browser_only = urlparse(source["url"]).netloc.lower() in BROWSER_ONLY_HOSTS
        page_url = source["url"]
        if fetch and not browser_only:
            throttle.wait(source["url"])
            page_url = fetch_html(source, dataset_dir)
        if not raw_path.is_file():
            raise FileNotFoundError(f"No saved HTML at {raw_path}; " + (
                "its host blocks scripted requests, so save it from a browser" if browser_only
                else "run without --no-fetch"))
        cleaned, links = preprocess_html(raw_path.read_bytes(), page_url)
        input_path = Path(temporary) / raw_path.name
        input_path.write_text(cleaned, encoding="utf-8")
    elif not raw_path.is_file():
        if not fetch:
            raise FileNotFoundError(f"Place the supplied PDF at {raw_path}, or run without --no-fetch "
                                    "to download it")
        if urlparse(source["url"]).netloc.lower() not in BROWSER_ONLY_HOSTS:
            throttle.wait(source["url"])
        fetch_pdf(source, dataset_dir)
    return convert_to_docling(input_path, docling_path(dataset_dir, source), converter), links


def collect(dataset_dir, slugs=None, fetch=True, converter=None, log=print, keep_going=False, delay=1.0):
    """Fetch, clean, and convert sources; return (Docling paths, discovered links).

    `slugs` limits the run to some sources; discovery.json is rewritten only by full runs,
    so a partial run never drops other sources' links. With fetch=False, nothing is downloaded:
    saved raw HTML is reconverted and its links resolve against the URL listed in sources.json.
    Requests to one host are spaced at least `delay` seconds apart.

    A failing source stops the run, unless `keep_going`: then every other source is still
    converted, and CollectionError lists the failures at the end. A full run with failures
    leaves discovery.json unchanged, since the failed sources' links would be missing.
    """
    dataset_dir = Path(dataset_dir)
    sources = load_sources(dataset_dir)
    if slugs is not None:
        unknown = set(slugs) - {s["slug"] for s in sources}
        if unknown:
            raise ValueError(f"Unknown source slugs: {sorted(unknown)}")
        sources = [s for s in sources if s["slug"] in set(slugs)]
    outputs, discovery, failures = [], [], {}
    converter = converter or new_converter()  # Cheap: PDF layout models load on first use.
    throttle = Throttle(delay)
    with tempfile.TemporaryDirectory() as temporary:
        for source in sources:
            try:
                output, links = collect_source(source, dataset_dir, temporary, fetch, converter, throttle)
            except Exception as error:
                if not keep_going:
                    raise
                failures[source["slug"]] = f"{type(error).__name__}: {error}"
                log(f"{source['slug']}: FAILED ({failures[source['slug']]})")
                continue
            outputs.append(output)
            discovery.extend(links)
            log(f"{source['slug']}: {output.relative_to(dataset_dir).as_posix()}")
    if failures:
        log(f"\n{len(failures)} of {len(sources)} source(s) failed:")
        for slug, message in failures.items():
            log(f"  {slug}: {message}")
        if slugs is None:
            log("discovery.json was not rewritten; rerun after fixing the failures.")
        raise CollectionError(failures, outputs)
    if slugs is None:
        utils.write_json(dataset_dir / "discovery.json", discovery)
        log(f"Discovered {len(discovery)} links across {len(sources)} sources.")
    return outputs, discovery


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default=paths.DEFAULT_DATASET, help="folder under data/")
    parser.add_argument("--sources", nargs="+", metavar="SLUG", help="only these sources")
    parser.add_argument("--no-fetch", action="store_true",
                        help="reuse the saved raw HTML and download nothing")
    parser.add_argument("--keep-going", action="store_true",
                        help="skip failing sources, list them at the end, and exit with status 1 "
                             "(a full run then leaves discovery.json unchanged)")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="minimum seconds between requests to the same host (default 1)")
    args = parser.parse_args(argv)
    try:
        collect(paths.dataset_dir(args.dataset), args.sources, fetch=not args.no_fetch,
                keep_going=args.keep_going, delay=args.delay)
    except CollectionError:
        sys.exit(1)  # The failures were already listed.


if __name__ == "__main__":
    main()
