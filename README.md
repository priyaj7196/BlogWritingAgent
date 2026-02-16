# Blog Writer Agent

**Production-grade multi-agent system for automated technical blog generation.** Transforms a single topic prompt into a fully researched, cited, and illustrated Markdown article—orchestrating LLM planning, web retrieval, parallel section drafting, and multimodal image generation in a single pipeline.

![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B) ![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-green)

---
## Overview

This project demonstrates **agentic AI orchestration** at scale: a directed graph of specialized nodes (router → research → orchestrator → workers → reducer) with conditional branching, state management, and parallel fan-out. The architecture prioritizes **grounding** (evidence-based writing with citations), **modularity** (each node is independently testable), and **graceful degradation** (fallbacks when external services fail).

---
## Architecture

```
┌─────────┐     ┌──────────┐     ┌─────────────┐     ┌────────┐     ┌─ Reducer (subgraph) ─────────────────┐
│ Router  │────▶│ Research │────▶│ Orchestrator│────▶│ Workers│────▶│                                       │
└─────────┘     └──────────┘     └─────────────┘     └────────┘     │  ┌──────────────┐  ┌──────────────┐  │
     │                │                  │                │         │  │merge_content │─▶│decide_images │  │
     ▼                ▼                  ▼                ▼         │  └──────────────┘  └──────┬───────┘  │
 closed_book     Tavily RAG       Structured Plan    Fan-out write   │                           │         │
 hybrid          Evidence pack    (Pydantic schema)   (parallel)     │                           ▼         │
 open_book       Recency filter   Citation flags      Per task       │  ┌──────────────────────────────┐   │
                                                                    │  │generate_and_place_images     │   │
                                                                    │  └──────────────────────────────┘   │
                                                                    └───────────────────────────────────┘
```

| Node | Responsibility |
|------|----------------|
| **Router** | Topic classification → `closed_book` (evergreen), `hybrid` (examples), or `open_book` (news). Determines whether retrieval is needed. |
| **Research** | Tavily search; evidence extraction; recency filtering for time-sensitive topics. |
| **Orchestrator** | Structured output (Pydantic) → 5–9 tasks with goals, bullets, word targets, citation flags. |
| **Workers** | Fan-out to parallel section writers; each worker receives task + evidence; enforces citation grounding. |
| **Reducer** | Subgraph: `merge_content` → `decide_images` → `generate_and_place_images`. Merges sections, decides image placement, generates diagrams via Gemini, writes final artifact. |

---
## Technical Highlights

- **Structured outputs** — Pydantic schemas for plan, evidence, and image specs; eliminates parsing drift.
- **Retrieval-augmented generation (RAG)** — Web search only when routing deems it necessary; evidence passed explicitly to workers.
- **Citation grounding** — In `open_book` mode, unsupported claims are rejected; URLs cited inline.
- **Parallel execution** — Section writing fan-out reduces latency; LangGraph handles state aggregation.
- **Multimodal pipeline** — Text generation (OpenAI) + image generation (Gemini) in a single workflow.
- **Graceful fallbacks** — Image generation failures produce placeholder blocks; blog remains usable.

---
## UI Screenshots

### Topic Input & Plan

![Topic Input & Plan](images/Plan.png)

*Topic field, as-of date, Generate button, and structured outline (title, audience, tasks, bullets, word targets).*

### Markdown Preview

![Markdown Preview](images/MarkdownPreview.png)

*Live rendered blog with sections, code blocks, and embedded images.*

### Additional UI Features

- **Evidence panel** — Displays Tavily search results (titles, URLs, snippets) used for citation grounding. Sources are shown inline so you can verify what the agent used to support its claims.
- **Streaming logs** — Real-time pipeline progress as the agent moves through router → research → orchestrator → workers → reducer. Each node logs its status and output.
- **AI-generated images** — Up to 3 technical diagrams per blog via Gemini 2.5 Flash. Diagrams are embedded in the Markdown preview and exported in the ZIP bundle.

---
## Quick Start

```bash
cd BlogWriterAgent
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env`:

```env
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
GOOGLE_API_KEY=...
```

Run:

```bash
streamlit run frontend.py
```

---
## Configuration

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required — planning & writing |
| `TAVILY_API_KEY` | Optional — web research (falls back to empty evidence if unset) |
| `GOOGLE_API_KEY` | Optional — AI-generated diagrams (falls back to placeholder if unset) |

| Mode | Research | Typical use |
|------|----------|-------------|
| `closed_book` | No | Evergreen concepts |
| `hybrid` | Yes | Concepts + up-to-date examples |
| `open_book` | Yes | News, roundups, pricing |

---
## Project Structure

```
BlogWriterAgent/
├── frontend.py          # Streamlit UI
├── bwa_backend.py       # LangGraph app entry
├── backend.py           # Graph definition, nodes, state
├── BlogWriterWithResearchAndImages.ipynb
├── BlogWriterWithResearch.ipynb
├── BasicBlogWriter.ipynb
├── requirements.txt
└── images/              # Generated diagrams (runtime)
```

---
## Stack

| Layer | Technology |
|-------|------------|
| Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM | OpenAI GPT-4.1-mini |
| Retrieval | [Tavily](https://tavily.com) via LangChain |
| Image | [Gemini 2.5 Flash Image](https://ai.google.dev/gemini-api/docs/image-generation) |
| UI | [Streamlit](https://streamlit.io) |

---
## Example

**Input:** `"Positional Encoding in Transformer Architecture"`

**Output:** Structured blog with intro, QKV vectors, scaled dot-product, multi-head attention, code sketches, and optional diagrams. Saved as `Positional_Encoding_in_Transformer_Architecture.md` with assets in `images/`.

---
## Requirements

- **Python** 3.10+
- **Core:** `langgraph`, `langchain-openai`, `langchain-community`, `langchain-core`, `openai`, `pydantic`, `python-dotenv`, `streamlit`, `httpx`, `pandas`
- **Image generation:** `google-genai`

Install: `pip install -r requirements.txt`
