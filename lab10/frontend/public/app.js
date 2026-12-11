const $ = (id) => document.getElementById(id);

let lastMarkdown = "";
let lastTopic = "article";
let savedCache = null;

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInline(escaped) {
  let out = escaped;
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+|[^)\s]+)\)/g, (_, label, href) => {
    const safeHref = href.startsWith("http") ? href : "#";
    return `<a href="${safeHref}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  return out;
}

function renderMarkdown(mdText) {
  const raw = String(mdText ?? "").replace(/\r\n/g, "\n");
  // Extract fenced code blocks first after escaping
  const codeBlocks = [];
  const withPlaceholders = raw.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code class="lang-${escHtml(lang)}">${escHtml(code.trimEnd())}</code></pre>`);
    return `\n@@CODEBLOCK_${idx}@@\n`;
  });

  const lines = withPlaceholders.split("\n");
  const html = [];
  let inUl = false;
  let inOl = false;
  let tableRows = [];

  const closeLists = () => {
    if (inUl) { html.push("</ul>"); inUl = false; }
    if (inOl) { html.push("</ol>"); inOl = false; }
  };

  const flushTable = () => {
    if (!tableRows.length) return;
    const rows = tableRows.map((r) =>
      r.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim())
    );
    const isSep = (cells) => cells.every((c) => /^:?-{2,}:?$/.test(c));
    let startIdx = 0;
    let out = "<table>";
    if (rows.length >= 2 && isSep(rows[1])) {
      out += "<thead><tr>" + rows[0].map((c) => `<th>${formatInline(escHtml(c))}</th>`).join("") + "</tr></thead>";
      startIdx = 2;
    }
    out += "<tbody>";
    for (let i = startIdx; i < rows.length; i++) {
      if (isSep(rows[i])) continue;
      out += "<tr>" + rows[i].map((c) => `<td>${formatInline(escHtml(c))}</td>`).join("") + "</tr>";
    }
    out += "</tbody></table>";
    html.push(out);
    tableRows = [];
  };

  for (const line of lines) {
    const trimmed = line.trim();

    if (/^\|.*\|$/.test(trimmed)) {
      closeLists();
      tableRows.push(trimmed);
      continue;
    } else {
      flushTable();
    }

    const cbMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
    if (cbMatch) {
      closeLists();
      html.push(codeBlocks[Number(cbMatch[1])]);
      continue;
    }

    if (!trimmed) {
      closeLists();
      continue;
    }

    if (/^(-{3,}|\*{3,})$/.test(trimmed)) {
      closeLists();
      html.push("<hr />");
      continue;
    }

    const hMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (hMatch) {
      closeLists();
      const lvl = hMatch[1].length;
      html.push(`<h${lvl}>${formatInline(escHtml(hMatch[2]))}</h${lvl}>`);
      continue;
    }

    if (trimmed.startsWith("> ")) {
      closeLists();
      html.push(`<blockquote>${formatInline(escHtml(trimmed.slice(2)))}</blockquote>`);
      continue;
    }

    const ulMatch = trimmed.match(/^[-*]\s+(.*)$/);
    if (ulMatch) {
      if (inOl) { html.push("</ol>"); inOl = false; }
      if (!inUl) { html.push("<ul>"); inUl = true; }
      html.push(`<li>${formatInline(escHtml(ulMatch[1]))}</li>`);
      continue;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (inUl) { html.push("</ul>"); inUl = false; }
      if (!inOl) { html.push("<ol>"); inOl = true; }
      html.push(`<li>${formatInline(escHtml(olMatch[1]))}</li>`);
      continue;
    }

    closeLists();
    html.push(`<p>${formatInline(escHtml(trimmed))}</p>`);
  }

  closeLists();
  flushTable();
  return html.join("\n");
}

function setPipeState(states) {
  document.querySelectorAll("#pipelineFlow .pipe-node").forEach((node) => {
    const step = node.dataset.step;
    const cfg = states[step];
    if (!cfg) return;
    node.classList.remove("is-active", "is-done", "is-skipped");
    if (cfg.mode) node.classList.add(`is-${cfg.mode}`);
    node.querySelector(".pipe-state").textContent = cfg.label;
  });
}

function makeBadge(text, cls = "pill-info") {
  return `<span class="pill ${cls}">${escHtml(text)}</span>`;
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const st = await res.json();
    const pills = [
      makeBadge(`Serper: ${st.serper_ok_key ? "Ready" : "Missing"}`, st.serper_ok_key ? "pill-ok" : "pill-warn"),
      makeBadge(`Gemini: ${st.gemini_ok_key ? "Ready" : "Missing"}`, st.gemini_ok_key ? "pill-ok" : "pill-warn"),
      makeBadge(`Groq: ${st.groq_ok_key ? "Ready" : "Missing"}`, st.groq_ok_key ? "pill-ok" : "pill-warn"),
      makeBadge(`Keys: ${st.env_source}`, "pill-muted"),
    ];
    $("statusPills").innerHTML = pills.join("");
  } catch (err) {
    $("statusPills").innerHTML = makeBadge("Server unreachable", "pill-warn");
  }
}

async function loadSaved(force = false) {
  if (savedCache && !force) return savedCache;
  const res = await fetch("/api/saved");
  savedCache = await res.json();
  $("reportView").innerHTML = renderMarkdown(savedCache.report_md || "*No report.md found.*");
  showSavedRun("main");
  return savedCache;
}

function showSavedRun(key) {
  if (!savedCache || !savedCache.metrics) return;
  const m = savedCache.metrics;
  document.querySelectorAll("#savedButtons .chip").forEach((b) => {
    b.classList.toggle("active", b.dataset.saved === key);
  });

  $("savedSingleView").hidden = key === "side";
  $("savedCompareView").hidden = key !== "side";

  if (key === "side") {
    const t0 = m.exercise2_temp0 || {};
    const t1 = m.exercise2_temp1 || {};
    $("savedMeta").innerHTML = [
      makeBadge(`Topic: ${t0.topic || "manus ai vs v0.app"}`),
      makeBadge(`Temp 0.0: ${t0.elapsed_sec}s`, "pill-ok"),
      makeBadge(`Temp 1.0: ${t1.elapsed_sec}s`, "pill-ok"),
    ].join("");
    $("savedT0").innerHTML = renderMarkdown(t0.article || "");
    $("savedT1").innerHTML = renderMarkdown(t1.article || "");
    return;
  }

  const map = {
    main: { data: m.main_run, textKey: "article", label: "Step 8 (verbose=True + Serper)" },
    temp0: { data: m.exercise2_temp0, textKey: "article", label: "Exercise 2 (Temp 0.0)" },
    temp1: { data: m.exercise2_temp1, textKey: "article", label: "Exercise 2 (Temp 1.0)" },
    notool: { data: m.exercise3_notool, textKey: "output", label: "Exercise 3 (No Search Tool)" },
    editor: { data: m.exercise4_editor, textKey: "output", label: "Exercise 4 (Fact-Check Editor)" },
  };
  const entry = map[key];
  const d = entry?.data || {};
  const searches = Array.isArray(d.searches) ? d.searches : [];
  $("savedMeta").innerHTML = [
    makeBadge(entry.label),
    makeBadge(`Topic: ${d.topic || "-"}`, "pill-muted"),
    makeBadge(`Model: ${d.model || "-"}`, "pill-ok"),
    makeBadge(`Runtime: ${d.elapsed_sec ?? "-"}s`, "pill-muted"),
    makeBadge(`Searches (${searches.length}): ${searches.length ? searches.join(" | ") : "None"}`, searches.length ? "pill-ok" : "pill-warn"),
  ].join("");
  $("savedSingleView").innerHTML = renderMarkdown(d[entry.textKey] || "*No saved output.*");
}

function renderSingleRun(data) {
  $("compareResult").hidden = true;
  $("singleResult").hidden = false;

  lastMarkdown = data.final_markdown || "";
  lastTopic = data.topic || "article";

  $("resultTitle").textContent = `Output: ${data.topic}`;
  $("resultMeta").innerHTML = [
    makeBadge(`Model: ${data.model_used}`, "pill-ok"),
    makeBadge(`Temp: ${data.settings.temperature}`, "pill-info"),
    makeBadge(`Searches: ${data.searches.length}`, data.searches.length ? "pill-ok" : "pill-warn"),
    makeBadge(`Total: ${data.total_sec}s`, "pill-muted"),
  ].join("");

  $("finalMarkdownView").innerHTML = renderMarkdown(lastMarkdown);

  $("sourceCount").textContent = String(data.sources.length);
  if (data.sources.length) {
    const queryLine = `<p><strong>Query:</strong> <code>${escHtml(data.searches.join(", "))}</code></p>`;
    const items = data.sources
      .map(
        (s, i) => `<div class="source-item">
          <a href="${escHtml(s.link)}" target="_blank" rel="noopener noreferrer">[${i + 1}] ${escHtml(s.title)}</a>
          <p>${escHtml(s.snippet)}</p>
        </div>`
      )
      .join("");
    $("traceSources").innerHTML = queryLine + items;
  } else {
    $("traceSources").innerHTML = `<p class="pill-warn">Web search disabled (hallucination test mode) or no sources returned.</p>`;
  }

  $("resTime").textContent = `${data.researcher.elapsed_sec}s`;
  $("traceResearcher").innerHTML = renderMarkdown(data.researcher.output);

  $("wriTime").textContent = `${data.writer.elapsed_sec}s`;
  $("traceWriter").innerHTML = renderMarkdown(data.writer.output);

  if (data.editor) {
    $("traceEditorWrap").hidden = false;
    $("edTime").textContent = `${data.editor.elapsed_sec}s`;
    $("traceEditor").innerHTML = renderMarkdown(data.editor.output);
  } else {
    $("traceEditorWrap").hidden = true;
  }

  setPipeState({
    topic: { mode: "done", label: data.topic },
    researcher: { mode: "done", label: `${data.researcher.elapsed_sec}s · ${data.searches.length} search` },
    writer: { mode: "done", label: `${data.writer.elapsed_sec}s` },
    editor: data.editor
      ? { mode: "done", label: `${data.editor.elapsed_sec}s` }
      : { mode: "skipped", label: "Skipped" },
  });
}

async function callRunApi(payload) {
  const res = await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function setBusy(busy, message = "") {
  $("runBtn").disabled = busy;
  $("compareBtn").disabled = busy;
  $("runStatus").textContent = message;
}

// Event bindings
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const target = tab.dataset.tab;
    document.querySelectorAll(".tab").forEach((t) => {
      const active = t === tab;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.hidden = p.id !== `tab-${target}`;
    });
    if (target === "saved" || target === "report") {
      loadSaved().catch(() => {});
    }
  });
});

document.querySelectorAll(".chips .chip[data-topic]").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("topicInput").value = btn.dataset.topic;
  });
});

$("tempSlider").addEventListener("input", () => {
  $("tempBadge").textContent = Number($("tempSlider").value).toFixed(1);
});

document.querySelectorAll(".mini-btn[data-temp]").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("tempSlider").value = btn.dataset.temp;
    $("tempBadge").textContent = Number(btn.dataset.temp).toFixed(1);
  });
});

$("crewForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const topic = $("topicInput").value.trim();
  if (!topic) return;
  const useSearch = $("useSearchCheck").checked;
  const useEditor = $("useEditorCheck").checked;
  const temperature = Number($("tempSlider").value);
  const provider = $("providerSelect").value;

  $("errorBanner").hidden = true;
  setBusy(true, "Running Senior Researcher → Senior Writer" + (useEditor ? " → Fact-Check Editor" : "") + "…");
  setPipeState({
    topic: { mode: "done", label: topic },
    researcher: { mode: "active", label: useSearch ? "Searching + drafting…" : "Drafting (no search)…" },
    writer: { mode: "active", label: "Waiting for report…" },
    editor: useEditor ? { mode: "active", label: "Queued" } : { mode: "skipped", label: "Disabled" },
  });

  try {
    const data = await callRunApi({ topic, temperature, use_search: useSearch, use_editor: useEditor, provider });
    renderSingleRun(data);
    setBusy(false, `Completed in ${data.total_sec}s via ${data.model_used}`);
  } catch (err) {
    $("errorBanner").textContent = err.message;
    $("errorBanner").hidden = false;
    setBusy(false, "Run failed");
  }
});

$("compareBtn").addEventListener("click", async () => {
  const topic = $("topicInput").value.trim();
  if (!topic) return;
  const useSearch = $("useSearchCheck").checked;
  const provider = $("providerSelect").value;

  $("errorBanner").hidden = true;
  $("singleResult").hidden = true;
  $("compareResult").hidden = true;
  setBusy(true, "Running Temperature 0.0 and 1.0 in parallel…");
  setPipeState({
    topic: { mode: "done", label: topic },
    researcher: { mode: "active", label: "Running 2 passes…" },
    writer: { mode: "active", label: "Temp 0.0 vs 1.0…" },
    editor: { mode: "skipped", label: "Skipped" },
  });

  try {
    const [r0, r1] = await Promise.all([
      callRunApi({ topic, temperature: 0.0, use_search: useSearch, use_editor: false, provider }),
      callRunApi({ topic, temperature: 1.0, use_search: useSearch, use_editor: false, provider }),
    ]);
    $("metaT0").innerHTML = [makeBadge(r0.model_used, "pill-ok"), makeBadge(`${r0.total_sec}s`, "pill-muted")].join("");
    $("metaT1").innerHTML = [makeBadge(r1.model_used, "pill-ok"), makeBadge(`${r1.total_sec}s`, "pill-muted")].join("");
    $("viewT0").innerHTML = renderMarkdown(r0.final_markdown);
    $("viewT1").innerHTML = renderMarkdown(r1.final_markdown);
    $("compareResult").hidden = false;
    setPipeState({
      topic: { mode: "done", label: topic },
      researcher: { mode: "done", label: "2 runs complete" },
      writer: { mode: "done", label: "0.0 vs 1.0 ready" },
      editor: { mode: "skipped", label: "Skipped" },
    });
    setBusy(false, `Comparison complete (${r0.total_sec}s / ${r1.total_sec}s)`);
  } catch (err) {
    $("errorBanner").textContent = err.message;
    $("errorBanner").hidden = false;
    setBusy(false, "Comparison failed");
  }
});

$("copyBtn").addEventListener("click", async () => {
  if (!lastMarkdown) return;
  await navigator.clipboard.writeText(lastMarkdown);
  $("copyBtn").textContent = "Copied!";
  setTimeout(() => { $("copyBtn").textContent = "Copy Markdown"; }, 1500);
});

$("downloadBtn").addEventListener("click", () => {
  if (!lastMarkdown) return;
  const slug = lastTopic.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "article";
  const blob = new Blob([lastMarkdown], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${slug}.md`;
  a.click();
  URL.revokeObjectURL(url);
});

document.querySelectorAll("#savedButtons .chip").forEach((btn) => {
  btn.addEventListener("click", () => showSavedRun(btn.dataset.saved));
});

loadStatus();
loadSaved().catch(() => {});
