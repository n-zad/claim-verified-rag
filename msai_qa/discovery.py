"""Rank discovered links by how well their pages could answer the project's user queries.

Reads the dataset's ``discovery.json`` (written by msai_qa.collection), fetches promising
in-scope pages politely (robots.txt rules and crawl delays, on-disk cache), strips
navigation/sidebar/footer regions with msai_qa.collection's selectors, and scores page text
against each query with BM25 (plus optional BGE embeddings). Pages already in
``sources.json`` are skipped, but the existing Docling corpus is scored too so each query
shows whether a candidate fills a gap.

Output: the dataset's ``discovery_candidates.json`` for manual review (notebook 02). Review
decisions recorded there are kept when discovery reruns. Nothing is added to the corpus.

Usage (from the project directory):
    python -m msai_qa.discovery                 # discovery links only
    python -m msai_qa.discovery --depth 2       # also follow links on relevant pages
    python -m msai_qa.discovery --embed         # add BGE similarity (needs sentence-transformers)
    python -m msai_qa.discovery --offline       # score cached pages only, no network

catalog.sjsu.edu asks for 120 s between requests, so catalog pages are slow on the first run;
the dataset's ``cache/discovery/`` makes later runs fast.
"""

import argparse
import hashlib
import io
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from . import paths
from .collection import MAIN_SELECTORS, REGION_SELECTORS
from .corpus import docling_path, load_docling, load_sources
from .retrieval import BM25, ENGLISH_STOPWORDS, tokenize as retrieval_tokenize

USER_AGENT = "cmpe259-discovery-miner/0.1 (course project; low-rate)"
ALLOWED_HOSTS = ("www.sjsu.edu", "catalog.sjsu.edu")
CURRENT_CATOID = "23"  # 2026-27 catalog, as in sources.json

# The project proposal's 20 example queries.
DEFAULT_QUERIES = [
    "How many units are required to complete the MS AI program?",
    "Which courses are required for all MS AI students?",
    "How many elective units are required?",
    "Which courses may be used as MS AI electives?",
    "Can a course outside the MS AI program count as an elective?",
    "Are there restrictions on how many lower-division or upper-division courses may count toward the degree?",
    "What culminating experience options are available in the program?",
    "What is the difference between the project and thesis options?",
    "How many units are assigned to the culminating experience?",
    "Are there prerequisites for beginning the culminating experience?",
    "Is a comprehensive examination required?",
    "What GPA must be maintained to remain in good academic standing?",
    "What minimum grade is required for a course to count toward the degree?",
    "Can a course taken on a credit/no-credit basis count toward the degree?",
    "Can transfer courses count toward the MS AI degree?",
    "Is there a limit on the number of transfer units that may be applied?",
    "How long does a student have to complete the degree?",
    "What requirements must be completed before applying for candidacy?",
    "Can the same course satisfy more than one degree requirement?",
    "Which source should be followed if the program website and university catalog appear to conflict?",
]

# Policy vocabulary that official pages use but the queries do not (phrase in query -> extra terms).
EXPANSIONS = {
    "credit/no-credit": "cr nc credit no credit pass fail grading option",
    "gpa": "grade point average",
    "academic standing": "probation disqualification",
    "minimum grade": "grade better satisfactory",
    "transfer": "transfer credit units institution",
    "culminating experience": "thesis project comprehensive examination plan",
    "candidacy": "advancement candidacy petition",
    "how long": "time limit seven years validation",
    "lower-division": "lower division upper division 100 level 200 level graduate",
    "comprehensive examination": "comprehensive exam",
    "elective": "electives",
    "more than one": "double count counted",
    "conflict": "catalog governs official requirements",
    "prerequisites": "prerequisite eligible enroll",
}

# Every candidate page concerns MS AI at SJSU, so these domain words carry no signal here.
STOPWORDS = ENGLISH_STOPWORDS | set("ms ai artificial intelligence program programs degree sjsu student students".split())

LOCATION_WEIGHT = {"main content": 3.0, "sidebar": 1.0, "navigation": 0.5, "footer": 0.0}
# URL path segments that introduce a program-specific page; the next segment names the program.
PROGRAM_PARENTS = {"graduate_programs", "undergraduate_programs", "public-programs", "corporate-programs",
                   "graduate-degrees"}
UNDERGRADUATE_PATHS = ("/admissions/freshman/", "/admissions/transfer/", "/admissions/international-transfer/",
                       "/admissions/international-freshman/", "/admissions/impaction/")
# First path segments on www.sjsu.edu that hold MS AI or university-wide graduate policy pages.
# Other sections (e.g. /justicestudies/, /lucasgsb/) are mostly other departments' programs.
RELEVANT_SECTIONS = {"cmpe", "ees", "data-programs", "engineering", "gape", "cgs", "graduateadmissions",
                     "admissions", "senate", "registrar", "provost", "classes", "bursar", "isss", "policies"}
MS_AI_SLUGS = {"ms-ai", "msai", "ms-artificial-intelligence"}
OTHER_PROGRAM_FACTOR = 0.5  # other programs' requirement pages look relevant but rarely apply
CACHEABLE_STATUS = {200, 404, 410}
SKIP_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".mp4", ".zip", ".doc", ".docx", ".xlsx", ".ics")


# --------------------------------------------------------------------------- text utilities

def tokenize(text, keep_stopwords=False):
    return retrieval_tokenize(text, frozenset() if keep_stopwords else STOPWORDS)


def query_terms(query):
    """Return (original terms, expanded terms) for a query."""
    original = tokenize(query)
    extra = []
    lowered = query.lower()
    for phrase, expansion in EXPANSIONS.items():
        if phrase in lowered:
            extra += tokenize(expansion)
    return list(dict.fromkeys(original)), list(dict.fromkeys(original + extra))


def windows(text, size=120, step=60):
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - size + step, step)]


# --------------------------------------------------------------------------- URLs and discovery

def normalize_url(url):
    """Key for deduplication: https, no fragment, www host, trailing index.php removed."""
    parts = urlparse(url.strip())
    host = parts.netloc.lower()
    if host == "sjsu.edu":
        host = "www.sjsu.edu"
    path = re.sub(r"/index\.(php|html?)$", "/", parts.path or "/")
    return urlunparse(("https", host, path, "", parts.query, ""))


def in_scope(url, hosts):
    parts = urlparse(url)
    host = parts.netloc.lower()
    host = "www.sjsu.edu" if host == "sjsu.edu" else host
    return host in hosts and not parts.path.lower().endswith(SKIP_EXTENSIONS)


def program_note(url):
    """Flag pages that belong to a different program (or a corporate cohort) by URL path."""
    path = urlparse(url).path.lower()
    if path.startswith(UNDERGRADUATE_PATHS):
        return f"undergraduate admissions; score x{OTHER_PROGRAM_FACTOR}"
    segments = [s for s in path.split("/") if s]
    for parent, program in zip(segments, segments[1:]):
        if parent not in PROGRAM_PARENTS or "." in program:
            continue
        if parent == "undergraduate_programs" or program not in MS_AI_SLUGS:
            return f"other program ({program}); score x{OTHER_PROGRAM_FACTOR}"
        if parent == "corporate-programs":
            return "corporate MS AI cohort; check applicability"
    host = urlparse(url).netloc.lower()
    if host in ("www.sjsu.edu", "sjsu.edu") and segments and segments[0] not in RELEVANT_SECTIONS:
        return f"other section (/{segments[0]}/), likely another department; score x{OTHER_PROGRAM_FACTOR}"
    return None


def other_program(url):
    note = program_note(url)
    return bool(note and note.startswith(("other program", "other section", "undergraduate")))


def link_vocabulary(queries):
    vocab = set()
    for query in queries:
        vocab.update(query_terms(query)[1])
    return vocab


def link_score(entry, vocab):
    """Cheap pre-fetch score from anchor labels, URL path, and where the link appeared."""
    text = " ".join(entry["labels"]) + " " + re.sub(r"[/_.\-?=&]", " ", urlparse(entry["url"]).path)
    matches = len(set(tokenize(text)) & vocab)
    location = max(LOCATION_WEIGHT.get(loc, 0) for loc in entry["locations"])
    # Links repeated in the chrome of many pages are usually site boilerplate.
    boilerplate = len(entry["source_pages"]) >= 4 and "main content" not in entry["locations"]
    return matches * 1.0 + location - (1.5 if boilerplate else 0) - (2.0 if other_program(entry["url"]) else 0)


def group_links(rows, hosts, known_keys):
    grouped = {}
    skipped = Counter()
    for row in rows:
        url = row["url"]
        if not in_scope(url, hosts):
            skipped["out of scope"] += 1
            continue
        key = normalize_url(url)
        if key in known_keys:
            skipped["already a source"] += 1
            continue
        entry = grouped.setdefault(key, {"key": key, "url": url.split("#")[0], "labels": [],
                                         "locations": set(), "source_pages": set(),
                                         "depth": row.get("depth", 1)})
        if row["label"] and row["label"] not in entry["labels"]:
            entry["labels"].append(row["label"])
        entry["locations"].add(row["location"])
        entry["source_pages"].add(row["source_page"])
        entry["depth"] = min(entry["depth"], row.get("depth", 1))
    return grouped, skipped


# --------------------------------------------------------------------------- fetching

class Fetcher:
    def __init__(self, cache_dir, min_delay=1.0, offline=False, verbose=True):
        self.cache_dir = cache_dir
        self.min_delay = min_delay
        self.offline = offline
        self.verbose = verbose
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.robots = {}
        self.last_request = {}
        self.network_requests = 0
        self.blocked = {}  # host -> reason, e.g. a bot challenge that only a browser can pass

    def _robots(self, host):
        if host not in self.robots:
            parser = RobotFileParser()
            try:
                response = self.session.get(f"https://{host}/robots.txt", timeout=20)
                parser.parse(response.text.splitlines() if response.ok else [])
            except requests.RequestException:
                parser.parse([])
            self.robots[host] = parser
        return self.robots[host]

    def _wait(self, host):
        delay = max(self.min_delay, self._robots(host).crawl_delay(USER_AGENT) or 0)
        elapsed = time.monotonic() - self.last_request.get(host, -math.inf)
        if elapsed < delay:
            if self.verbose and delay - elapsed > 5:
                print(f"    waiting {delay - elapsed:.0f}s (crawl delay for {host})", flush=True)
            time.sleep(delay - elapsed)
        self.last_request[host] = time.monotonic()

    def _paths(self, url):
        stem = hashlib.sha1(url.encode()).hexdigest()[:20]
        return self.cache_dir / f"{stem}.json", self.cache_dir / f"{stem}.body"

    def _cached_meta(self, url):
        meta_path = self._paths(url)[0]
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("status") in CACHEABLE_STATUS:
                return meta
        return None

    def is_cached(self, url):
        return self._cached_meta(url) is not None

    def crawl_delay(self, url):
        if self.offline:
            return 0
        return self._robots(urlparse(url).netloc).crawl_delay(USER_AGENT) or 0

    def get(self, url):
        """Return a dict with status, final_url, content_type and body bytes (or error)."""
        meta_path, body_path = self._paths(url)
        if (meta := self._cached_meta(url)) is not None:
            meta["body"] = body_path.read_bytes() if body_path.is_file() else b""
            meta["cached"] = True
            return meta
        if self.offline:
            return {"status": None, "error": "not cached (offline run)", "blocked": True}
        host = urlparse(url).netloc
        if not self._robots(host).can_fetch(USER_AGENT, url):
            return {"status": None, "error": "disallowed by robots.txt"}
        if host in self.blocked:
            return {"status": None, "error": self.blocked[host], "blocked": True}
        self._wait(host)
        self.network_requests += 1
        try:
            response = self.session.get(url, timeout=30)
            meta = {"url": url, "status": response.status_code, "final_url": response.url,
                    "content_type": response.headers.get("content-type", "").split(";")[0].strip()}
            body = response.content if response.ok else b""
        except requests.RequestException as error:
            return {"status": None, "error": f"{type(error).__name__}: {error}"}
        if response.headers.get("x-amzn-waf-action") or (response.status_code == 202 and not body):
            # A JavaScript bot challenge: retrying will not help, so skip the rest of this host.
            self.blocked[host] = (f"{host} answered with a bot challenge (HTTP {response.status_code}); "
                                  "save the page from a browser instead")
            return {"status": response.status_code, "error": self.blocked[host], "blocked": True}
        if response.status_code not in CACHEABLE_STATUS:  # transient errors are retried next run
            meta.update(body=b"", cached=False)
            return meta
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        body_path.write_bytes(body)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        meta["body"] = body
        meta["cached"] = False
        return meta


# --------------------------------------------------------------------------- extraction

def extract_html(payload, page_url):
    """Title, main-content text, and main-content links (navigation/sidebar/footer removed)."""
    soup = BeautifulSoup(payload, "html.parser")
    base = soup.find("base", href=True)
    base_url = urljoin(page_url, base["href"]) if base else page_url
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for selector in REGION_SELECTORS.values():
        for node in soup.select(selector):
            node.extract()
    main = next((node for selector in MAIN_SELECTORS if (node := soup.select_one(selector))), None)
    main = main or soup.body or soup
    for node in main.select("script, style, noscript, template"):
        node.decompose()
    links = []
    for anchor in main.select("a[href]"):
        url = urljoin(base_url, anchor["href"].strip())
        if urlparse(url).scheme in {"http", "https"}:
            links.append({"url": url, "label": anchor.get_text(" ", strip=True), "location": "main content",
                          "source_page": page_url})
    lines = (line.strip() for line in main.get_text("\n").splitlines())
    text = "\n".join(line for line in lines if line)
    return title, text, links


def extract_pdf(payload):
    try:
        from pypdf import PdfReader
    except ImportError:
        return "", "pypdf not installed; PDF scored on its link label only"
    try:
        reader = PdfReader(io.BytesIO(payload))
        return "\n".join(page.extract_text() or "" for page in reader.pages[:40]), None
    except Exception as error:  # malformed PDFs are common; record and move on
        return "", f"PDF text extraction failed: {error}"


def load_page(fetcher, entry):
    result = fetcher.get(entry["url"])
    page = {"status": result.get("status"), "final_url": result.get("final_url", entry["url"]),
            "content_type": result.get("content_type", ""), "title": "", "text": "", "links": [],
            "notes": [], "cached": result.get("cached", False), "blocked": result.get("blocked", False)}
    if result.get("error") or not result.get("body"):
        page["notes"].append(result.get("error") or f"HTTP {result.get('status')}")
        return page
    body = result["body"]
    if "pdf" in page["content_type"] or body[:5] == b"%PDF-":
        page["text"], note = extract_pdf(body)
        page["title"] = entry["labels"][0] if entry["labels"] else Path(urlparse(entry["url"]).path).name
        if note:
            page["notes"].append(note)
    elif "html" in page["content_type"] or body.lstrip()[:1] == b"<":
        page["title"], page["text"], page["links"] = extract_html(body, page["final_url"])
    else:
        page["notes"].append(f"unsupported content type {page['content_type']!r}")
    return page


def catalog_note(url):
    parts = urlparse(url)
    if parts.netloc == "catalog.sjsu.edu":
        catoid = parse_qs(parts.query).get("catoid", [None])[0]
        if catoid and catoid != CURRENT_CATOID:
            return f"catalog edition catoid={catoid}, not the 2026-27 catalog (catoid={CURRENT_CATOID})"
    return None


# --------------------------------------------------------------------------- scoring

def score_documents(documents, queries, embed=False):
    """documents: list of {"id", "text"}; returns scores[doc_id][query_index] = (score, passage)."""
    passages, owners = [], []
    for doc in documents:
        for passage in windows(doc["text"]):
            passages.append(passage)
            owners.append(doc["id"])
    bm25 = BM25([tokenize(p) for p in passages])
    terms = [query_terms(q) for q in queries]

    similarity = None
    if embed and passages:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")
        prefix = "Represent this sentence for searching relevant passages: "
        q_vectors = model.encode([prefix + q for q in queries], normalize_embeddings=True)
        p_vectors = model.encode(passages, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
        similarity = p_vectors @ q_vectors.T

    best = defaultdict(dict)
    for index, (passage, owner) in enumerate(zip(passages, owners)):
        for q, (original, expanded) in enumerate(terms):
            lexical = min(1.0, bm25.score(expanded, index) / bm25.ceiling(original))
            entry = {"lexical": round(lexical, 3)}
            score = lexical
            if similarity is not None:
                # BGE cosine scores for unrelated text sit near 0.4-0.5; rescale so they count as ~0.
                semantic = max(0.0, min(1.0, (float(similarity[index, q]) - 0.45) / 0.4))
                entry["semantic"] = round(semantic, 3)
                score = (lexical + semantic) / 2
            entry["score"] = round(score, 3)
            entry["passage"] = passage
            if score > best[owner].get(q, {"score": -1})["score"]:
                best[owner][q] = entry
    return best


def apply_program_factor(best, pages):
    for key, page in pages.items():
        if other_program(page["final_url"]) or other_program(key):
            for entry in best.get(key, {}).values():
                entry["unadjusted"] = entry["score"]
                entry["score"] = round(entry["score"] * OTHER_PROGRAM_FACTOR, 3)
    return best


def corpus_documents(dataset_dir):
    """The converted sources as text, from their Docling JSON (sources not yet converted are skipped)."""
    documents = []
    for source in load_sources(dataset_dir):
        path = docling_path(dataset_dir, source)
        if path.is_file():
            documents.append({"id": f"corpus:{path.stem}", "title": source.get("title", path.stem),
                              "url": source.get("url", ""),
                              "text": load_docling(path).export_to_markdown()})
    return documents


# --------------------------------------------------------------------------- review
# Decisions live in each candidate's and blocked link's "review" field (REVIEW_STATES) and
# survive reruns: mine() copies them from the previous output by normalized URL. For a
# blocked link, "approved" means "save it from a browser and add it as a source".
# "pre-approved" is a quick pass on score alone (notebook 02's rank cutoff): such pages become
# sources like approved ones, and their source entry keeps the state in "discovery_review"
# so a later, closer review can confirm or drop them.

REVIEW_STATES = ("pending", "pre-approved", "approved", "rejected")
SOURCE_STATES = ("pre-approved", "approved")  # decisions that make a page a source
CURRENT_CATALOG_YEAR = "2026-2027"  # the catalog edition CURRENT_CATOID names
# URL path prefixes of the MS AI program pages, by session scope (as in corpus.SOURCE_DEFAULTS).
PROGRAM_SCOPES = {"/ees/public-programs/ms-artificial-intelligence/": "special_session",
                  "/cmpe/graduate_programs/ms-ai/": "regular_session",
                  "/data-programs/graduate-degrees/ms-ai/": "both_sessions"}


def load_candidates(path):
    return json.loads(Path(path).read_text("utf-8"))


def save_candidates(path, output):
    Path(path).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def reviewed_items(output):
    """Candidates and blocked links, the two lists that carry a review decision."""
    return output.get("candidates", []) + output.get("blocked_links", [])


def carry_forward_reviews(output, previous):
    """Copy non-pending decisions from an earlier output onto pages still listed; return the count."""
    decided = {normalize_url(item["url"]): item for item in reviewed_items(previous)
               if item.get("review", "pending") != "pending"}
    kept = 0
    for item in reviewed_items(output):
        if (prior := decided.get(normalize_url(item["url"]))) is not None:
            item["review"] = prior["review"]
            if prior.get("review_note"):
                item["review_note"] = prior["review_note"]
            kept += 1
    return kept


def record_reviews(output, decisions):
    """Apply {url: state} or {url: (state, note)} to the matching items; return the changed items.

    URLs match a candidate's url or final_url, or a blocked link's url, after normalization.
    Every decision is checked before any is applied.
    """
    items = {}
    for item in reviewed_items(output):
        for url in (item["url"], item.get("final_url")):
            if url:
                items.setdefault(normalize_url(url), item)
    resolved = []
    for url, decision in decisions.items():
        state, note = (decision, None) if isinstance(decision, str) else decision
        if state not in REVIEW_STATES:
            raise ValueError(f"Review state for {url} must be one of {REVIEW_STATES}, not {state!r}")
        if (item := items.get(normalize_url(url))) is None:
            raise KeyError(f"Not a discovery candidate or blocked link: {url}")
        resolved.append((item, state, note))
    for item, state, note in resolved:
        item["review"] = state
        if note:
            item["review_note"] = note
        elif state == "pending":
            item.pop("review_note", None)
    return [item for item, _, _ in resolved]


def preapprove(output, urls):
    """Mark the pending items among `urls` "pre-approved"; decided items keep their decision."""
    keys = {normalize_url(url) for url in urls}
    changed = [item for item in reviewed_items(output)
               if item.get("review", "pending") == "pending"
               and keys & {normalize_url(u) for u in (item["url"], item.get("final_url")) if u}]
    for item in changed:
        item["review"] = "pre-approved"
    return changed


def suggest_metadata(url):
    """A starting scope/role (and catalog year) for a new source; check it before collecting."""
    parts = urlparse(url)
    path = parts.path.lower()
    for prefix, scope in PROGRAM_SCOPES.items():
        if path.startswith(prefix):
            return {"scope": scope, "role": "program"}
    if parts.netloc == "catalog.sjsu.edu":
        if parse_qs(parts.query).get("catoid", [None])[0] == CURRENT_CATOID:
            return {"scope": "university_wide", "role": "catalog", "catalog_year": CURRENT_CATALOG_YEAR}
        return {"scope": "university_wide", "role": "catalog"}
    return {"scope": "university_wide", "role": "policy_guidance"}


def draft_slug(url, taken):
    """A readable slug from the URL path (catalog pages: their query ids), unique against `taken`."""
    parts = urlparse(url)
    if parts.netloc == "catalog.sjsu.edu":
        query = parse_qs(parts.query)
        segments = ["catalog"] + [f"{key}-{query[key][0]}" for key in ("catoid", "navoid", "poid", "coid")
                                  if key in query]
        segments = ["-".join(segments)]
    else:
        path = re.sub(r"/index\.(php|html?)$", "", unquote(parts.path))
        segments = [re.sub(r"\.(php|html?|pdf)$", "", s) for s in path.split("/") if s] or ["page"]
    clean = [re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "page" for s in segments]
    slug = clean[-1]
    for parent in reversed(clean[:-1]):  # prefix parent folders until the slug is free
        if slug not in taken and slug.replace("-", "_") not in taken:
            break
        slug = f"{parent}-{slug}"
    base, number = slug, 2
    while slug in taken or slug.replace("-", "_") in taken:
        slug, number = f"{base}-{number}", number + 1
    return slug


def draft_sources(output, sources):
    """sources.json entries for approved and pre-approved items that are not sources yet.

    Each entry records its decision in "discovery_review", which corpus.source_metadata keeps
    out of passages, so confirming a pre-approved source later does not change its passages.
    """
    known = {normalize_url(s["url"]) for s in sources}
    taken = {s["slug"] for s in sources} | {Path(s["raw_path"]).stem for s in sources}
    drafts = []
    for item in reviewed_items(output):
        url = item.get("final_url") or item["url"]
        if item.get("review") not in SOURCE_STATES or {normalize_url(url), normalize_url(item["url"])} & known:
            continue
        known.add(normalize_url(url))
        slug = draft_slug(url, taken)
        taken.update({slug, slug.replace("-", "_")})
        fmt = "pdf" if "pdf" in item.get("content_type", "") or urlparse(url).path.lower().endswith(".pdf") \
            else "html"
        title = (item.get("title") or "").split(" | ")[0].strip() or next(iter(item.get("labels") or []), slug)
        found_on = item.get("found_on") or []
        drafts.append({"title": title, "slug": slug, "raw_path": f"raw/{slug.replace('-', '_')}.{fmt}",
                       "desc": f"Discovered page linked from {found_on[0]}" if found_on else "Discovered page",
                       "format": fmt, "url": url, **suggest_metadata(url), "discovery_review": item["review"]})
    return drafts


# --------------------------------------------------------------------------- main workflow

def mine(args):
    queries = DEFAULT_QUERIES
    if args.queries:
        queries = [line.strip() for line in Path(args.queries).read_text("utf-8").splitlines() if line.strip()]
    hosts = tuple(args.hosts)
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else paths.dataset_dir(args.dataset)
    sources = load_sources(dataset_dir)
    known = {normalize_url(s["url"]) for s in sources}
    rows = json.loads((dataset_dir / "discovery.json").read_text("utf-8"))
    vocab = link_vocabulary(queries)
    fetcher = Fetcher(dataset_dir / "cache" / "discovery", min_delay=args.delay, offline=args.offline)
    corpus = corpus_documents(dataset_dir)

    grouped, skipped = group_links(rows, hosts, known)
    pages, blocked = {}, {}
    for depth in range(1, args.depth + 1):
        frontier = [e for e in grouped.values() if e["depth"] == depth and e["key"] not in pages]
        for entry in frontier:
            entry["link_score"] = link_score(entry, vocab)
        frontier.sort(key=lambda e: e["link_score"], reverse=True)
        # Discovery's own main-content links are always fetched; deeper links must earn it.
        chosen = [e for e in frontier if e["link_score"] > args.min_link_score
                  or (depth == 1 and "main content" in e["locations"])]
        budget = args.max_pages
        skipped[f"depth {depth}: low link score"] += len(frontier) - len(chosen)
        skipped[f"depth {depth}: over page budget"] += max(0, len(chosen) - budget)
        chosen = chosen[:budget]
        slow_hosts = Counter()
        for entry in list(chosen):  # cap uncached pages on hosts with long robots.txt crawl delays
            if fetcher.crawl_delay(entry["url"]) > 10 and not fetcher.is_cached(entry["url"]):
                slow_hosts[urlparse(entry["url"]).netloc] += 1
                if slow_hosts[urlparse(entry["url"]).netloc] > args.slow_host_limit:
                    chosen.remove(entry)
                    skipped[f"depth {depth}: slow-host limit"] += 1
        print(f"Depth {depth}: fetching {len(chosen)} of {len(frontier)} candidate links", flush=True)
        for number, entry in enumerate(chosen, 1):
            page = load_page(fetcher, entry)
            if page["blocked"]:
                blocked[entry["key"]] = page["notes"][0]
                continue
            pages[entry["key"]] = page
            origin = "cache" if page["cached"] else ("skip" if page["status"] is None else "net")
            print(f"  [{number:>3}/{len(chosen)}] {origin:<5} {entry['url']}"
                  + (f"  ({'; '.join(page['notes'])})" if page["notes"] else ""), flush=True)

        if depth < args.depth:
            # Score what we have, then follow main-content links from the most relevant pages.
            fetched = [{"id": k, "text": p["text"]} for k, p in pages.items() if p["text"]]
            best = apply_program_factor(score_documents(fetched + corpus, queries), pages)
            relevant = [k for k in pages if max((v["score"] for v in best.get(k, {}).values()), default=0)
                        >= args.follow_threshold]
            new_rows = [dict(link, depth=depth + 1) for k in relevant for link in pages[k]["links"]]
            more, more_skipped = group_links(new_rows, hosts, known)
            skipped.update(more_skipped)
            for key, entry in more.items():
                if key in grouped:
                    continue
                grouped[key] = entry
            print(f"Following links from {len(relevant)} relevant page(s): "
                  f"{sum(1 for e in grouped.values() if e['depth'] == depth + 1)} new links", flush=True)

    # Final scoring over candidates and the existing corpus together (shared IDF).
    candidates = [{"id": k, "text": p["text"]} for k, p in pages.items() if p["text"]]
    best = apply_program_factor(score_documents(candidates + corpus, queries, embed=args.embed), pages)

    results = []
    for key, page in pages.items():
        entry = grouped[key]
        per_query = sorted(best.get(key, {}).items(), key=lambda item: item[1]["score"], reverse=True)
        top = [{"query_id": q + 1, "query": queries[q], **{k: v for k, v in s.items() if k != "passage"},
                "snippet": s["passage"][:400]} for q, s in per_query[:args.top_queries] if s["score"] > 0]
        notes = list(page["notes"])
        notes += [n for n in (catalog_note(page["final_url"]), program_note(page["final_url"])) if n]
        if normalize_url(page["final_url"]) in known:
            notes.append("redirects to a page already in sources.json")
        results.append({
            "url": entry["url"], "final_url": page["final_url"], "title": page["title"],
            "labels": entry["labels"], "found_on": sorted(entry["source_pages"]),
            "locations": sorted(entry["locations"]), "depth": entry["depth"],
            "http_status": page["status"], "content_type": page["content_type"],
            "words": len(page["text"].split()),
            "score": top[0]["score"] if top else 0.0,
            "queries_matched": sum(1 for _, s in per_query if s["score"] >= args.match_threshold),
            "top_queries": top, "notes": notes, "review": "pending",
        })
    results.sort(key=lambda r: (r["score"], r["queries_matched"]), reverse=True)

    coverage = []
    for q, query in enumerate(queries):
        def leader(ids):
            scored = [(best[i][q]["score"], i) for i in ids if q in best.get(i, {})]
            return max(scored, default=(0.0, None))
        corpus_score, corpus_id = leader([d["id"] for d in corpus])
        cand_score, cand_id = leader(list(pages))
        coverage.append({
            "query_id": q + 1, "query": query,
            "best_corpus": {"doc": corpus_id and corpus_id.split(":", 1)[1], "score": corpus_score},
            "best_candidate": {"url": cand_id and grouped[cand_id]["url"], "score": cand_score,
                               "snippet": cand_id and best[cand_id][q]["passage"][:400]},
            "candidate_improves": cand_score >= args.match_threshold and cand_score > corpus_score + 0.1,
        })

    output = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "settings": {"depth": args.depth, "max_pages": args.max_pages, "hosts": list(hosts),
                     "embed": args.embed, "match_threshold": args.match_threshold},
        "queries": queries,
        "stats": {"discovery_rows": len(rows), "unique_in_scope_links": len(grouped),
                  "pages_scored": len(candidates), "blocked_hosts": fetcher.blocked, "network_requests": fetcher.network_requests,
                  "skipped": dict(skipped)},
        "query_coverage": coverage,
        "candidates": results,
        # Selected links that could not be fetched (bot challenge, or uncached in --offline), best first.
        "blocked_links": [
            {"url": grouped[k]["url"], "labels": grouped[k]["labels"], "found_on": sorted(grouped[k]["source_pages"]),
             "depth": grouped[k]["depth"], "link_score": grouped[k]["link_score"],
             "notes": [n for n in (catalog_note(grouped[k]["url"]),) if n], "reason": reason,
             "review": "pending"}
            for k, reason in sorted(blocked.items(), key=lambda item: -grouped[item[0]]["link_score"])],
    }
    out_path = Path(args.output) if args.output else dataset_dir / "discovery_candidates.json"
    kept = carry_forward_reviews(output, load_candidates(out_path)) if out_path.is_file() else 0
    save_candidates(out_path, output)
    report(output, args)
    print(f"\nWrote {out_path}" + (f" (kept {kept} earlier review decision(s))" if kept else ""))


def report(output, args):
    print(f"\nTop candidates (score >= {args.match_threshold}):")
    shown = [c for c in output["candidates"] if c["score"] >= args.match_threshold][:args.show]
    for c in shown:
        best = c["top_queries"][0]
        print(f"  {c['score']:.2f}  q{best['query_id']:<2} x{c['queries_matched']:<2} "
              f"{(c['title'] or (c['labels'][0] if c['labels'] else ''))[:55]:<55}  {c['url']}")
    if not shown:
        print("  (none)")
    if output["blocked_links"]:
        print(f"\nBlocked links ({len(output['blocked_links'])}; see blocked_links in the output), top 10:")
        for link in output["blocked_links"][:10]:
            print(f"  {link['link_score']:>4.1f}  {(link['labels'] or [''])[0][:45]:<45}  {link['url']}")
    print("\nQuery coverage (corpus = current Docling corpus; * = a candidate scores clearly higher):")
    for row in output["query_coverage"]:
        flag = "*" if row["candidate_improves"] else " "
        print(f" {flag} q{row['query_id']:<2} corpus {row['best_corpus']['score']:.2f}  "
              f"candidate {row['best_candidate']['score']:.2f}  {row['query'][:70]}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--depth", type=int, default=1, help="1 = discovery.json links; 2 = also follow "
                        "main-content links on relevant pages (default 1)")
    parser.add_argument("--max-pages", type=int, default=120, help="pages fetched per depth level (default 120)")
    parser.add_argument("--slow-host-limit", type=int, default=15,
                        help="max uncached pages per run from a host whose robots.txt crawl delay exceeds 10 s "
                             "(catalog.sjsu.edu asks for 120 s; default 15)")
    parser.add_argument("--hosts", nargs="+", default=list(ALLOWED_HOSTS), help="hosts considered in scope")
    parser.add_argument("--delay", type=float, default=1.0, help="minimum seconds between requests per host; "
                        "robots.txt crawl-delay wins if larger (default 1)")
    parser.add_argument("--min-link-score", type=float, default=1.0,
                        help="pre-fetch link score needed, except for main-content links in discovery.json (default 1)")
    parser.add_argument("--follow-threshold", type=float, default=0.4,
                        help="page score needed to follow its links at the next depth (default 0.4)")
    parser.add_argument("--match-threshold", type=float, default=0.35,
                        help="score that counts as a query match in summaries (default 0.35)")
    parser.add_argument("--top-queries", type=int, default=3, help="queries listed per candidate (default 3)")
    parser.add_argument("--show", type=int, default=30, help="candidates printed in the summary (default 30)")
    parser.add_argument("--queries", help="text file with one query per line (default: proposal's 20)")
    parser.add_argument("--embed", action="store_true", help="add BGE similarity (sentence-transformers)")
    parser.add_argument("--offline", action="store_true", help="use cached pages only; no network")
    parser.add_argument("--dataset", default=paths.DEFAULT_DATASET, help="folder under data/")
    parser.add_argument("--dataset-dir", help="dataset folder anywhere (overrides --dataset)")
    parser.add_argument("--output", help="default: <dataset>/discovery_candidates.json")
    return parser.parse_args(argv)


if __name__ == "__main__":
    mine(parse_args())
    sys.exit(0)
