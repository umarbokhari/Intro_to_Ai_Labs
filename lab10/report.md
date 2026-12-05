# Laboratory 10 Report — Agentic AI Multi-Agent System with CrewAI

## 1. Agent vs. Single LLM Call (Assignment 1)

1. A **single LLM call** is stateless and one-shot: it receives one prompt and generates one completion solely from its frozen training weights.
2. An **AI agent** operates in an iterative **reason → act → observe** loop, deciding when to invoke external tools (such as live web search) before answering.
3. Unlike a standalone prompt, an agent maintains a defined **role, goal, and backstory** that constrain its reasoning, tone, and stopping criteria (`max_iter`, `max_execution_time`).
4. In a **multi-agent crew**, specialized agents decompose complex workflows—one agent gathers and verifies fresh evidence while another synthesizes prose—passing structured outputs along a pipeline.
5. This division of labor plus tool grounding turns raw text generation into an auditable, repeatable workflow with far lower hallucination risk.

---

## 2. Crew Architecture Diagram (Assignment 2)

```
┌───────────────┐      search query       ┌──────────────────────────┐
│  User Topic   │ ──────────────────────► │  Agent 1: Senior         │
│  ({topic})    │                         │  Researcher              │
└───────────────┘                         │  Tool: SerperDevTool     │
                                          └────────────┬─────────────┘
                                                       │ 3-paragraph research
                                                       │ report + sources
                                                       ▼
                                          ┌──────────────────────────┐
                                          │  Agent 2: Senior Writer  │
                                          │  Tools: None             │
                                          └────────────┬─────────────┘
                                                       │ 4-paragraph markdown
                                                       │ article
                                                       ▼
                                          ┌──────────────────────────┐
                                          │  Agent 3 (Ex. 4):        │
                                          │  Fact-Check Editor       │
                                          │  Context: [Research,     │
                                          │            Article]      │
                                          └────────────┬─────────────┘
                                                       │ Unsupported claims +
                                                       ▼ corrected article
                                              output/<topic>.md
```

---

## 3. Secure API Key Management (Assignment 3)

- **Keys required:** `GEMINI_API_KEY` (LLM brain, verified on `gemini/gemini-3.5-flash-lite` and `gemini/gemini-3.5-flash`), `SERPER_API_KEY` (Google Search via `SerperDevTool`, verified `200 OK`), and optional `GROQ_API_KEY` (`groq/openai/gpt-oss-120b` backup).
- **Storage practice:** Keys are stored **only** in a local `.env` file (or Google Colab Secrets) and loaded at runtime via `python-dotenv` (`load_dotenv()`). `.env` is excluded via `.gitignore` and never hardcoded in notebook cells, scripts, or reports.

---

## 4. Exercise 1 / Assignment 4 — Verbose Tool Trace & Search Count

Running Step 8 on `TOPIC = "Gold price"` (`gemini/gemini-3.5-flash-lite`, `verbose=True`, `27.46 s`, saved to [output/gold_price.md](output/gold_price.md)) produced the following tool trace from the **Senior Researcher**:

```text
┌────────────────────── 🔧 Tool Execution Started (#1) ───────────────────────┐
│  Tool: search_the_internet_with_serper                                      │
│  Args: {'search_query': 'gold price trends news 2025'}                      │
└─────────────────────────────────────────────────────────────────────────────┘
┌───────────────────── ✅ Tool Execution Completed (#1) ──────────────────────┐
│  Tool: search_the_internet_with_serper                                      │
│  Output: 9 organic results (TradingEconomics: $3,797/t.oz on Dec 4, 2026;   │
│  J.P. Morgan: $6,000/oz target; World Gold Council: 53 all-time highs in    │
│  2025, >$4,300/oz; BullionVault, GoldPrice.org, Macrotrends)                │
└─────────────────────────────────────────────────────────────────────────────┘
```

- **Total web searches made:** **1** (`'gold price trends news 2025'`).
- **Redundancy analysis:** **0 redundant searches.** A single well-scoped query returned 9 organic snippets covering spot price, historical 2025 highs, central bank buying, and 2026–2027 J.P. Morgan forecasts, so the Researcher immediately synthesized its 3-paragraph report without issuing duplicate queries. *(Note: issuing one follow-up query specifically for `2026` drivers would have been non-redundant and helpful since the initial query mentioned `2025`.)*

---

## 5. Exercise 2 / Assignment 5 — Temperature `0.0` vs. `1.0` Comparison

Both runs used `EX_TOPIC = "manus ai vs v0.app"` with `gemini/gemini-3.5-flash-lite` and `SerperDevTool` (`1` search each: `'Manus AI vs v0 app comparison features trends'`).

| Metric / Property | `temperature = 0.0` ([manus_ai_vs_v0_app_temp0.md](output/manus_ai_vs_v0_app_temp0.md)) | `temperature = 1.0` ([manus_ai_vs_v0_app_temp1.md](output/manus_ai_vs_v0_app_temp1.md)) |
|---|---|---|
| **Runtime** | `14.26 s` | `17.81 s` |
| **Title & Tone** | *"The Great Divide: Navigating the Era of Manus AI vs v0 app"* — structured, analytical, deterministic | *"From Vibe Coding to Autonomous Agents: The Battle for the Future of AI Development"* — punchier, more dramatic |
| **Concrete Details** | Cites specific platforms from search (`Skila Tools`, `Future AGI`) and pricing (`$20/month` for v0) | Uses broader framing (`"AI colleague"`, `"lightning fast"`, `Medium, LinkedIn, Slashdot`) without citing `$20/month` |
| **Opinion Marking** | Uses `"In our experience..."`, `"In our opinion..."` | Explicitly italicizes opinion clauses (`*In my view...*`, `*I firmly believe...*`) |
| **Summary** | `temp = 0.0` favors greedy, factual, repeatable prose tightly anchored to retrieved figures; `temp = 1.0` increases lexical diversity and stylistic flair at a slight cost to concrete specificity. | |

---

## 6. Exercise 3 — Hallucination Test (Search Tool Removed)

Running `Senior Researcher` with `with_tools=False` on `"manus ai vs v0.app"` finished in **`4.36 s`** with **`0` searches** ([output/manus_ai_vs_v0_app_notool.md](output/manus_ai_vs_v0_app_notool.md)). Because the model could not inspect live sources, it invented plausible-sounding but unverified citations and claims:

1. **Fabricated benchmark & social-media attribution:** *"According to recent industry benchmarks and developer community reports on platforms like X (formerly Twitter) and GitHub, users of V0 appreciate its seamless integration... whereas early evaluators of Manus AI highlight its groundbreaking capability..."* — no benchmarks or X/GitHub posts were actually retrieved or verified.
2. **Fabricated documentation & preview citations:** *"Verified insights draw from official Vercel documentation regarding V0's component generation capabilities, alongside early technical previews and benchmark evaluations of Manus AI's agentic architecture shared by AI researchers."* — claims *"Verified insights"* from specific docs and benchmarks despite executing zero tool calls.
3. **Stale temporal framing:** Anchors the analysis as *"The latest trend in 2024–2025"* and uses `"AI-powered workflow automation 2025"` instead of current 2026 developments because its knowledge is frozen at pretraining/cutoff.

---

## 7. Exercise 4 (Extra) — Third Agent: Fact-Check Editor

Adding the **Fact-Check Editor** (`Researcher → Writer → Fact-Check Editor`, `context=[t1, t2]`, `28.99 s`, `2` Serper searches: `'Manus AI vs v0 app comparison differences'` and `'v0.dev vercel vs manus ai agent'`, saved to [output/manus_ai_vs_v0_app_edited.md](output/manus_ai_vs_v0_app_edited.md)) caught **7 unsupported claims / editorializations** introduced by the Writer:

1. `"Objectively speaking, Manus AI operates as an autonomous, general-purpose agent..."` — added commentary not present in the research report.
2. `"## From Concept to Component: Navigating Different Workflows"` — writer-invented heading.
3. `"Objectively, for teams experiencing..."` — unsupported framing word `"Objectively,"`.
4. `"In my opinion, recent trends indicate that users are increasingly combining these tools..."` — added personal commentary.
5. `"## Choosing Your Weapon in the Age of AI"` — writer-invented heading.
6. `"Objectively, if your primary bottleneck..."` — unsupported framing word `"Objectively,"`.
7. `"I firmly believe that to truly stay ahead of the curve, you must audit your current development pipeline today..."` — added subjective belief statement.

The Editor stripped all 7 unsupported headings and opinion qualifiers (`"Objectively speaking,"`, `"In my opinion,"`, `"I firmly believe..."`), producing a strictly report-grounded final markdown article.
