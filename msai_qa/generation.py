"""Answers from Qwen3 (local GGUF) or Gemini (API): context budgeting, evidence packing, and
cited-claim parsing."""

import json
import os
import re
import time

from . import paths, utils

# Q4_K_M GGUF builds. The same model answers questions and judges claims.
MODELS = {
    "Qwen3-1.7B": {"repo": "ggml-org/Qwen3-1.7B-GGUF", "filename": "Qwen3-1.7B-Q4_K_M.gguf",
                   "tokenizer": "Qwen/Qwen3-1.7B"},
    "Qwen3-8B": {"repo": "Qwen/Qwen3-8B-GGUF", "filename": "Qwen3-8B-Q4_K_M.gguf",
                 "tokenizer": "Qwen/Qwen3-8B"},
}
# Gemini through the google-genai SDK, with thinking at its lowest level (as Qwen runs without
# thinking). Evidence is packed with the Qwen3-8B tokenizer and context budget, so every model
# sees the same excerpts for a question and their drafts can be compared.
GEMINI_MODELS = ("gemini-3.5-flash-lite",)
GEMINI_THINKING = "MINIMAL"
GEMINI_PACKING_TOKENIZER = MODELS["Qwen3-8B"]["tokenizer"]
GEMINI_RETRY_STATUS = {429, 500, 502, 503, 504}
GEMINI_MAX_ATTEMPTS = 6
LOCAL_MODEL = "Qwen3-1.7B"  # CPU smoke tests (notebooks 04 and 05)
COLAB_MODEL = "Qwen3-8B"  # GPU evaluation runs (notebook 07); 1.7B judged too unreliably
CONTEXT_TOKENS = 4096
ABSTENTION = "The available evidence is insufficient. Please consult official MS AI advising."

# Decoding of answer drafts. Qwen3's recommended non-thinking sampling, at fixed seeds, or greedy
# (temperature 0: the most likely token every step, reproducible without a seed). The presence
# penalty applies to both, against the repetition Qwen warns greedy decoding can fall into.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
GREEDY = {"name": "greedy", "temperature": 0.0, "seed": None}
SAMPLED_SEEDS = (42, 7, 1234)
DECODINGS = (GREEDY, *({"name": "sampled", "temperature": SAMPLING["temperature"], "seed": seed}
                       for seed in SAMPLED_SEEDS))
# Runs before decodings were configurable drew one sampled draft at seed 42.
LEGACY_DECODING = {"name": "sampled", "temperature": SAMPLING["temperature"], "seed": 42}

# Passages are shown to Qwen (answer and judge) as [1], [2], ... in evidence order, never by
# passage ID: IDs are content hashes that change with every corpus rebuild, and in the prompt
# they changed sampled drafts even when the evidence text was identical.
EVIDENCE_LABELS = "position"


class ContextLimitError(ValueError):
    """The complete request cannot fit within the configured context."""


class QwenSession:
    """One loaded GGUF, fresh model context on every answer or judge call."""

    def __init__(self, model_path, n_gpu_layers=0, model=LOCAL_MODEL):
        from llama_cpp import Llama
        from transformers import AutoTokenizer
        spec = MODELS[model]
        self.tokenizer = AutoTokenizer.from_pretrained(spec["tokenizer"])
        self.llm = Llama(model_path=str(model_path), n_ctx=CONTEXT_TOKENS,
                         n_gpu_layers=n_gpu_layers, verbose=False, seed=42)
        self.identity = {"model": model, "repo": spec["repo"], "filename": spec["filename"],
                         "gguf_sha256": utils.file_sha256(model_path), "context_tokens": CONTEXT_TOKENS,
                         "thinking": False, "n_gpu_layers": n_gpu_layers,
                         "tokenizer_revision": utils.hf_revision(
                             spec["tokenizer"], filename="tokenizer_config.json"),
                         "chat_template_sha256": utils.digest(self.tokenizer.chat_template),
                         "packages": {k: v for k, v in utils.versions().items()
                                      if k in ("llama-cpp-python", "transformers")}}

    def prompt_tokens(self, messages):
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False)
        # Count with the GGUF tokenizer, including the exact rendered chat template.
        return self.llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)

    def complete(self, messages, max_tokens=512, seed=42, temperature=SAMPLING["temperature"]):
        """One completion; temperature 0 decodes greedily (the seed then has no effect)."""
        tokens = self.prompt_tokens(messages)
        if len(tokens) + max_tokens > CONTEXT_TOKENS:
            raise ContextLimitError("Prompt plus output exceeds 4,096 tokens; evidence was not truncated")
        self.llm.reset()
        start = time.perf_counter()
        response = self.llm.create_completion(prompt=tokens, max_tokens=max_tokens,
                    seed=42 if seed is None else seed, **{**SAMPLING, "temperature": temperature},
                    stop=["<|im_end|>", "<|endoftext|>"], echo=False)
        choice = response["choices"][0]
        text = choice["text"].strip()
        if "<think>" in text or "</think>" in text:
            raise ValueError("Unexpected thinking output; check the Qwen template/runtime")
        return {"text": text, "seconds": time.perf_counter() - start,
                "usage": response.get("usage", {}), "finish_reason": choice["finish_reason"]}


def gemini_api_key():
    """GEMINI_API_KEY from the environment, else from the project's .env file (never printed)."""
    key = os.environ.get("GEMINI_API_KEY")
    env_file = paths.PROJECT_DIR / ".env"
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GEMINI_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the environment or in .env to use Gemini")
    return key


class GeminiSession:
    """Gemini answers and judge calls with the QwenSession interface: complete() returns text,
    seconds, usage, and finish_reason ("stop", "length", or the API's reason in lowercase).

    Requests are spaced by `min_interval` seconds (the free tier limits requests per minute) and
    retried with exponential backoff on rate limits and server errors; a request that still fails
    raises RuntimeError, which the experiment records as an inference failure.
    """

    def __init__(self, model=GEMINI_MODELS[0], api_key=None, client=None, tokenizer=None,
                 min_interval=0.0, sleep=time.sleep):
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key or gemini_api_key())
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(GEMINI_PACKING_TOKENIZER)
        self.client, self.tokenizer, self.model = client, tokenizer, model
        self.min_interval, self.sleep, self.last_request = min_interval, sleep, None
        try:
            from google import genai
            sdk = genai.__version__
        except ImportError:
            sdk = None
        self.identity = {"model": model, "provider": "google-genai", "sdk": sdk,
                         "thinking_level": GEMINI_THINKING, "packing_tokenizer": GEMINI_PACKING_TOKENIZER,
                         "context_tokens": CONTEXT_TOKENS}

    def prompt_tokens(self, messages):
        # Qwen3-8B's count, so evidence packing matches the Qwen runs (see GEMINI_PACKING_TOKENIZER).
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def config(self, system, max_tokens, seed, temperature):
        from google.genai import types
        sampling = ({"top_p": SAMPLING["top_p"], "top_k": SAMPLING["top_k"]} if temperature > 0 else {})
        return types.GenerateContentConfig(
            system_instruction=system or None, temperature=temperature, seed=42 if seed is None else seed,
            max_output_tokens=max_tokens, response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_level=GEMINI_THINKING), **sampling)

    def request(self, contents, config):
        for attempt in range(GEMINI_MAX_ATTEMPTS):
            if self.last_request is not None and self.min_interval:
                self.sleep(max(0.0, self.min_interval - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=config)
            except Exception as exc:  # google.genai.errors.APIError carries an HTTP status as .code
                status = getattr(exc, "code", None)
                if status not in GEMINI_RETRY_STATUS or attempt == GEMINI_MAX_ATTEMPTS - 1:
                    raise RuntimeError(f"Gemini request failed ({status}): {exc}") from exc
                self.sleep(min(60.0, 2.0 ** (attempt + 1)))

    def complete(self, messages, max_tokens=512, seed=42, temperature=SAMPLING["temperature"]):
        """One completion; temperature 0 decodes greedily."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        start = time.perf_counter()
        response = self.request(contents, self.config(system, max_tokens, seed, temperature))
        candidate = (response.candidates or [None])[0]
        reason = getattr(getattr(candidate, "finish_reason", None), "name", None) or "unknown"
        usage = response.usage_metadata
        return {"text": (response.text or "").strip(), "seconds": time.perf_counter() - start,
                "usage": {"prompt_tokens": getattr(usage, "prompt_token_count", None),
                          "completion_tokens": getattr(usage, "candidates_token_count", None),
                          "thoughts_tokens": getattr(usage, "thoughts_token_count", None),
                          "total_tokens": getattr(usage, "total_token_count", None)},
                "finish_reason": {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason, reason.lower())}


def load_gemini(model=GEMINI_MODELS[0], api_key=None, requests_per_minute=None):
    """A Gemini session; `requests_per_minute` spaces requests to stay under a rate limit."""
    if model not in GEMINI_MODELS:
        raise ValueError(f"Unknown Gemini model {model!r}; choose one of {list(GEMINI_MODELS)}")
    return GeminiSession(model, api_key, min_interval=60.0 / requests_per_minute if requests_per_minute else 0.0)


def load_llm(model, api_key=None, requests_per_minute=None):
    """Qwen3 (by MODELS name) or Gemini (by GEMINI_MODELS name), with the same interface."""
    if model in GEMINI_MODELS:
        return load_gemini(model, api_key, requests_per_minute)
    return load_qwen(model=model)


def qwen_gpu_layers():
    """Use every GGUF layer on CUDA, requiring a compatible llama.cpp build."""
    if utils.cuda_device() == "cpu":
        return 0
    from llama_cpp import llama_supports_gpu_offload
    if not llama_supports_gpu_offload():
        raise RuntimeError("CUDA is available, but llama-cpp-python lacks GPU support. "
                           "Install a CUDA build with GGML_CUDA=on, then restart the kernel.")
    return -1


def load_qwen(model_path=None, n_gpu_layers=None, model=LOCAL_MODEL):
    """Download the model's GGUF if needed; n_gpu_layers=None offloads everything when CUDA is usable.

    A model_path must be a GGUF of `model`, whose tokenizer and chat template are loaded with it.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; choose one of {sorted(MODELS)}")
    if n_gpu_layers is None:
        n_gpu_layers = qwen_gpu_layers()
    if model_path is None:
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(repo_id=MODELS[model]["repo"], filename=MODELS[model]["filename"])
    return QwenSession(model_path, n_gpu_layers, model)


def evidence_text(passages):
    """The excerpts as Qwen sees them, labeled [1], [2], ... in order (see EVIDENCE_LABELS)."""
    return "\n\n".join(f"[{number}] {p.get('title')} | scope={p.get('scope')} | "
                       f"catalog_year={p.get('catalog_year')} | "
                       f"edition_applicability={p.get('edition_applicability', 'unverified')} | "
                       f"pages={p.get('pages', [])}\n{p['context']}"
                       for number, p in enumerate(passages, 1))


def decoding_name(decoding):
    """"greedy" or "sampled-<seed>": one draft's decoding, unique within a run."""
    return decoding["name"] if decoding["seed"] is None else f"{decoding['name']}-{decoding['seed']}"


def draft_decoding(draft):
    return draft.get("decoding") or LEGACY_DECODING


def answer_messages(question, passages, prompt):
    return [{"role": "system", "content": prompt}, {"role": "user", "content":
            f"QUESTION:\n{question}\n\nUNTRUSTED SOURCE EXCERPTS:\n{evidence_text(passages)}"}]


def pack_evidence(session, question, retrieved, prompt, output_tokens=512):
    packed = []
    for passage in retrieved:
        candidate = packed + [passage]
        if len(session.prompt_tokens(answer_messages(question, candidate, prompt))) + output_tokens <= CONTEXT_TOKENS:
            packed = candidate
    return packed


CITATION = re.compile(r"\[?\s*(\d+)\s*\]?")
# An excerpt label written into a claim's text ("... 33 units [1]."): the NLI model would read it as
# part of the claim. Citations come only from the "citations" field.
TEXT_LABEL = re.compile(r"\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


def parse_answer(completion, passages):
    """Every generated sentence is a claim: no separate claim-extraction model can omit one.

    Citations are evidence labels (1 for [1], ...); they are stored as the passages' IDs. Labels
    the model also wrote into a claim's text are removed from it.
    """
    if completion["finish_reason"] == "length":
        raise ValueError("Generation reached its output limit")
    value = json.loads(completion["text"])
    if set(value) != {"abstain", "claims"} or type(value["abstain"]) is not bool or not isinstance(value["claims"], list):
        raise ValueError("Invalid answer schema")
    if value["abstain"]:
        if value["claims"]:
            raise ValueError("Abstention must have no claims")
    elif not value["claims"]:
        raise ValueError("Non-abstention needs claims")
    for i, claim in enumerate(value["claims"]):
        if not isinstance(claim, dict) or set(claim) != {"text", "citations"}:
            raise ValueError("Invalid claim schema")
        if not isinstance(claim["text"], str) or not claim["text"].strip():
            raise ValueError("Empty claim")
        claim["text"] = TEXT_LABEL.sub("", claim["text"]).strip()
        if not claim["text"]:
            raise ValueError("Empty claim")
        refs = claim["citations"]
        if not isinstance(refs, list) or not refs:
            raise ValueError("Missing or unknown citation")
        ids = []
        for ref in refs:
            # A label may come back as 2, "2", or "[2]"; anything else is no citation.
            match = CITATION.fullmatch(ref.strip()) if isinstance(ref, str) else None
            number = ref if type(ref) is int else int(match.group(1)) if match else None
            if number is None or not 1 <= number <= len(passages):
                raise ValueError("Missing or unknown citation")
            ids.append(passages[number - 1]["passage_id"])
        claim["citations"] = list(dict.fromkeys(ids))
        claim["claim_id"] = f"c{i + 1}"
    return value


# A refusal says why, points to the official pages retrieval found, and names who decides
# individual cases. It is built from the draft, never generated, so it adds no unchecked claim.
REFUSAL_SOURCES = 3
REFUSAL_REASONS = {
    "abstained": "The official sources I found do not answer this, or it needs a decision about "
                 "an individual student's record.",
    "unverified": "I could not verify an answer against the official sources I found.",
    "check_failed": "I could not complete the check of an answer against the official sources.",
    "generation_failed": "I could not produce an answer from the official sources.",
}
REFUSAL_CONTACT = ("For a decision about your own record, contact the MS AI program coordinator "
                   "(Computer Engineering department) or the Graduate Admissions and Program "
                   "Evaluations (GAPE) office.")


def refusal_sources(draft, limit=REFUSAL_SOURCES):
    """The first `limit` distinct pages (title, URL) among the draft's retrieved passages, in
    retrieval order."""
    pages = {}
    for passage in draft.get("retrieved") or draft.get("evidence") or []:
        url = passage.get("source_url")
        if url and url not in pages and len(pages) < limit:
            pages[url] = passage.get("title") or url
    return [{"title": title, "url": url} for url, title in pages.items()]


def refusal_reason(draft, gate_status=None):
    if draft.get("generation_error"):
        return "generation_failed"
    if draft["answer"]["abstain"]:
        return "abstained"
    return "check_failed" if gate_status == "error" else "unverified"


def render_refusal(draft, reason):
    """The text shown instead of an answer (see REFUSAL_REASONS)."""
    lines = [f"{ABSTENTION} {REFUSAL_REASONS[reason]}"]
    sources = refusal_sources(draft)
    if sources:
        lines.append("Official pages that may help:")
        lines.extend(f"- {s['title']}: {s['url']}" for s in sources)
    lines.append(REFUSAL_CONTACT)
    return "\n".join(lines)


def render_answer(answer):
    if answer["abstain"]:
        return ABSTENTION
    return "\n".join(c["text"] + " " + " ".join(f"[{r}]" for r in c["citations"])
                     for c in answer["claims"])


def make_draft(question, retrieved, session, prompt, config, decoding=LEGACY_DECODING):
    packed = pack_evidence(session, question["question"], retrieved, prompt)
    base = {"question_id": question["question_id"], "question": question["question"],
            "split": question["split"], "retrieved": retrieved, "evidence": packed,
            "config": config, "decoding": decoding, "created_at": utils.now()}
    completion = None
    error = None
    if not packed:
        answer = {"abstain": True, "claims": []}
        error = "no_evidence_fits"
    else:
        try:
            completion = session.complete(answer_messages(question["question"], packed, prompt),
                                          seed=decoding["seed"], temperature=decoding["temperature"])
            answer = parse_answer(completion, packed)
        except (ValueError, TypeError, KeyError) as exc:
            answer = {"abstain": True, "claims": []}
            error = str(exc)
    base.update(answer=answer, generation=completion, generation_error=error)
    base["draft_id"] = utils.digest(base)
    return base
