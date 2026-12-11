import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LAB10_DIR = BASE_DIR.parent
ROOT_DIR = LAB10_DIR.parent
PUBLIC_DIR = BASE_DIR / "public"

GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3-flash-preview"]
GEMINI_RUN_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
GROQ_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Lab10-Agentic-Studio/1.0"


def _parse_env_text(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key and val:
            parsed[key] = val
    return parsed


def load_keys() -> tuple[dict[str, str], str]:
    """Load API keys in priority order without ever writing secrets to disk."""
    keys: dict[str, str] = {}
    sources: list[str] = []

    local_env = BASE_DIR / ".env"
    extracted_env = ROOT_DIR / "10" / "filess" / ".env"
    zip_path = ROOT_DIR / "10.zip"

    # Populate from lowest priority up or highest priority first with setdefault
    if local_env.is_file():
        parsed = _parse_env_text(local_env.read_text(encoding="utf-8", errors="replace"))
        for k, v in parsed.items():
            keys.setdefault(k, v)
        if parsed:
            sources.append("lab10/frontend/.env")

    if extracted_env.is_file():
        parsed = _parse_env_text(extracted_env.read_text(encoding="utf-8", errors="replace"))
        for k, v in parsed.items():
            keys.setdefault(k, v)
        if parsed:
            sources.append("10/filess/.env")

    if zip_path.is_file():
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                if "10/filess/.env" in zf.namelist():
                    raw = zf.read("10/filess/.env").decode("utf-8", errors="replace")
                    parsed = _parse_env_text(raw)
                    for k, v in parsed.items():
                        keys.setdefault(k, v)
                    if parsed:
                        sources.append("10.zip:10/filess/.env")
        except (OSError, zipfile.BadZipFile):
            pass

    for env_key in ("SERPER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val and env_key not in keys:
            keys[env_key] = val
            if "os.environ" not in sources:
                sources.append("os.environ")

    if "GEMINI_API_KEY" not in keys and "GOOGLE_API_KEY" in keys:
        keys["GEMINI_API_KEY"] = keys["GOOGLE_API_KEY"]

    return keys, (", ".join(sources) if sources else "none")


def sanitize_text(text: str, keys: dict[str, str]) -> str:
    """Strip any secret key values from error strings before returning or logging."""
    cleaned = str(text)
    for k in ("SERPER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        secret = keys.get(k, "")
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _http_post_json(url: str, headers: dict[str, str], payload: dict, timeout: int = 45) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error: {exc.reason}") from exc


def serper_search(query: str, api_key: str, num: int = 6) -> list[dict[str, str]]:
    data = _http_post_json(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": api_key},
        payload={"q": query, "num": num},
        timeout=25,
    )
    results = []
    for item in data.get("organic", [])[:num]:
        results.append(
            {
                "title": str(item.get("title", "")).strip(),
                "link": str(item.get("link", "")).strip(),
                "snippet": str(item.get("snippet", "")).strip(),
            }
        )
    return results


def call_gemini(model: str, prompt: str, temperature: float, api_key: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    data = _http_post_json(
        url,
        headers={},
        payload={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": float(temperature)},
        },
        timeout=60,
    )
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini ({model}) returned no candidates.")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RuntimeError(f"Gemini ({model}) returned empty content.")
    return text


def call_groq(model: str, prompt: str, temperature: float, api_key: str) -> str:
    data = _http_post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        payload={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(temperature),
        },
        timeout=60,
    )
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Groq ({model}) returned no choices.")
    text = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not text:
        raise RuntimeError(f"Groq ({model}) returned empty content.")
    return text


def call_llm(prompt: str, temperature: float, provider: str, keys: dict[str, str]) -> tuple[str, str]:
    provider = (provider or "auto").lower()
    attempts: list[tuple[str, str]] = []

    if provider in ("auto", "gemini") and keys.get("GEMINI_API_KEY"):
        for m in GEMINI_RUN_MODELS:
            attempts.append(("gemini", m))
    if provider in ("auto", "groq") and keys.get("GROQ_API_KEY"):
        for m in GROQ_MODELS:
            attempts.append(("groq", m))

    if not attempts:
        raise RuntimeError("No matching API key configured for the selected provider.")

    errors: list[str] = []
    for kind, model in attempts:
        try:
            if kind == "gemini":
                out = call_gemini(model, prompt, temperature, keys["GEMINI_API_KEY"])
            else:
                out = call_groq(model, prompt, temperature, keys["GROQ_API_KEY"])
            return out, f"{kind}/{model}"
        except Exception as exc:
            errors.append(f"{kind}/{model}: {sanitize_text(str(exc), keys)}")

    raise RuntimeError("All LLM attempts failed -> " + " | ".join(errors))


def run_crew_pipeline(payload: dict, keys: dict[str, str]) -> dict:
    topic = str(payload.get("topic", "")).strip()
    if not topic:
        raise ValueError("Topic is required.")

    try:
        temperature = float(payload.get("temperature", 0.5))
    except (TypeError, ValueError) as exc:
        raise ValueError("Temperature must be a float between 0.0 and 1.0.") from exc
    temperature = max(0.0, min(1.0, temperature))

    use_search = bool(payload.get("use_search", True))
    use_editor = bool(payload.get("use_editor", False))
    provider = str(payload.get("provider", "auto")).lower()
    if provider not in ("auto", "gemini", "groq"):
        provider = "auto"

    t_total_start = time.perf_counter()

    # Step 1: Optional Serper search
    searches: list[str] = []
    sources: list[dict[str, str]] = []
    search_context = ""
    if use_search and keys.get("SERPER_API_KEY"):
        sources = serper_search(topic, keys["SERPER_API_KEY"], num=6)
        searches.append(topic)
        if sources:
            lines = []
            for idx, src in enumerate(sources, 1):
                lines.append(f"[{idx}] {src['title']}\nURL: {src['link']}\nSnippet: {src['snippet']}")
            search_context = "\n\nLive Web Search Results (Serper):\n" + "\n\n".join(lines)

    # Agent 1: Senior Researcher
    t_res = time.perf_counter()
    grounding_note = (
        "Base your findings strictly on the live web search results below and cite source numbers [1], [2], etc."
        if sources
        else "No web search tool is enabled; produce the report from your internal knowledge alone."
    )
    researcher_prompt = (
        f"You are a Senior Researcher.\n"
        f"Goal: Uncover groundbreaking technologies and up-to-date developments in {topic}.\n"
        f"{grounding_note}\n\n"
        f"Task:\n"
        f"1. Prioritize the latest trends, key players, and noteworthy news on {topic}.\n"
        f"2. Identify the target audience, considering their interests and pain points.\n"
        f"3. Develop a detailed content outline including an introduction, key points, and a call to action.\n"
        f"4. Include SEO keywords and relevant data or sources.\n\n"
        f"Expected Output: A comprehensive 3-paragraph report on the latest trends and sources."
        f"{search_context}"
    )
    researcher_out, model_used = call_llm(researcher_prompt, temperature, provider, keys)
    res_sec = round(time.perf_counter() - t_res, 2)

    # Agent 2: Senior Writer
    t_wri = time.perf_counter()
    writer_prompt = (
        f"You are a Senior Writer narrating compelling tech stories about {topic}.\n"
        f"Base your writing strictly on the Senior Researcher's report below. "
        f"Incorporate SEO keywords naturally, name sections/subtitles in an engaging manner, "
        f"structure the post with an engaging introduction, insightful body, and summarizing conclusion, "
        f"and explicitly mark when statements are opinions versus objective statements.\n\n"
        f"Expected Output: A 4-paragraph article on {topic} formatted in Markdown.\n\n"
        f"Senior Researcher's Report:\n{researcher_out}"
    )
    writer_out, writer_model = call_llm(writer_prompt, temperature, provider, keys)
    wri_sec = round(time.perf_counter() - t_wri, 2)

    # Agent 3 (Optional): Fact-Check Editor
    editor_block = None
    final_markdown = writer_out
    if use_editor:
        t_ed = time.perf_counter()
        editor_prompt = (
            "You are a strict Fact-Check Editor. You only accept claims that appear in the Senior Researcher's report.\n"
            "Compare the Senior Writer's article with the Senior Researcher's report.\n"
            "First output a section titled `### Unsupported Claims` listing every claim, subjective framing, "
            "or heading in the article that is NOT supported by the research report.\n"
            "Then output a section titled `### Corrected Article` containing the grounded, corrected Markdown article.\n\n"
            f"Senior Researcher's Report:\n{researcher_out}\n\n"
            f"Senior Writer's Article:\n{writer_out}"
        )
        editor_out, _ = call_llm(editor_prompt, 0.1, provider, keys)
        ed_sec = round(time.perf_counter() - t_ed, 2)
        editor_block = {"output": editor_out, "elapsed_sec": ed_sec}
        final_markdown = editor_out

    total_sec = round(time.perf_counter() - t_total_start, 2)
    return {
        "topic": topic,
        "settings": {
            "temperature": temperature,
            "use_search": use_search,
            "use_editor": use_editor,
            "provider": provider,
        },
        "model_used": writer_model or model_used,
        "total_sec": total_sec,
        "searches": searches,
        "sources": sources,
        "researcher": {"output": researcher_out, "elapsed_sec": res_sec},
        "writer": {"output": writer_out, "elapsed_sec": wri_sec},
        "editor": editor_block,
        "final_markdown": final_markdown,
    }


class Lab10Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, status: int, data: dict) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]

        if path == "/api/status":
            keys, env_source = load_keys()
            self._send_json(
                200,
                {
                    "serper_ok_key": bool(keys.get("SERPER_API_KEY")),
                    "gemini_ok_key": bool(keys.get("GEMINI_API_KEY")),
                    "groq_ok_key": bool(keys.get("GROQ_API_KEY")),
                    "env_source": env_source,
                    "gemini_models": GEMINI_MODELS,
                    "groq_models": GROQ_MODELS,
                },
            )
            return

        if path == "/api/saved":
            metrics_path = LAB10_DIR / "metrics_summary.json"
            report_path = LAB10_DIR / "report.md"
            metrics = {}
            report_md = ""
            if metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if report_path.is_file():
                report_md = report_path.read_text(encoding="utf-8")
            self._send_json(200, {"metrics": metrics, "report_md": report_md})
            return

        # Static files
        rel = "index.html" if path == "/" else path.lstrip("/")
        if ".." in rel or rel.startswith("/"):
            self._send_json(403, {"error": "Forbidden"})
            return

        target = (PUBLIC_DIR / rel).resolve()
        try:
            target.relative_to(PUBLIC_DIR.resolve())
        except ValueError:
            self._send_json(403, {"error": "Forbidden"})
            return

        if not target.is_file():
            self._send_json(404, {"error": "Not found"})
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype = f"{ctype}; charset=utf-8"
        self._send_bytes(200, ctype, target.read_bytes())

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/run":
            self._send_json(404, {"error": "Not found"})
            return

        keys, _ = load_keys()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object.")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"Invalid request: {exc}"})
            return

        try:
            result = run_crew_pipeline(payload, keys)
            self._send_json(200, result)
        except ValueError as exc:
            self._send_json(400, {"error": sanitize_text(str(exc), keys)})
        except Exception as exc:
            self._send_json(500, {"error": sanitize_text(str(exc), keys)})


def main() -> None:
    port = int(os.environ.get("PORT", "3000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Lab10Handler)
    print(f"Lab 10 Agentic AI Studio running at http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
