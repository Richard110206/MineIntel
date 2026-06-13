<h1 align="center">MineIntel: Unifying Search, Empowering Action</h1>

<div align="center">
  <a href="./README.md"><img src="https://img.shields.io/badge/English-README-pink.svg" alt="English"/></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/Chinese-README_ZH-red.svg" alt="Chinese"/></a>
</div>

MineIntel (CUMT AI-Intelligent Search) is a lightweight, decoupled, and highly extensible **Agentic Infrastructure**. It integrates agent topologies, multi-dimensional memory systems, and dynamic tool scheduling to deliver an ecosystem that is both easy to use and industrially flexible.

## Core Features

### 🛠️ MineIntel-Toolkit

A high-quality toolkit composed of multi-source **Search** tools and safe **Operate** tools, with extensible MCP-based tools for customization.

**Search Tools** — multi-source, multi-domain search engines:

- **Web Search** — Google Search, Zhipu AI Search, Web Content Parser
- **GitHub Search** — repositories, code, users, issues, and PRs
- **Academic Search** — Google Scholar, arXiv latest papers
- **Geographic Search** — Amap API: route planning, geocoding, POI search
- **Bilibili Video Search**
- **Douban Search** — movies, books, and reviews
- **12306 Train Information Query**
- **WeChat Official Account Article Search**
- **Local Semantic Search (RAG)** — supports PDF, TXT, MD, DOCX
- **SAI Memos Knowledge Base Search**

**Operate Tools** — safe environment interactions:

- **Browser Automation** — Playwright-based navigation, interaction, and content extraction
- **File System Operations** — create, read, write, delete (CSV/PDF/JSON)
- **Python Code Execution** — IPython backend with state persistence and result capture
- **Terminal Command Execution** — timeout control and output capture
- **Basic Toolkit** — date/time, UUID, random numbers, and other utilities

### 🌏 Agent Universe

A pluggable **agent architecture** supporting multiple agent topologies for different tasks, including a multi-agent collaboration system with specialized roles (orchestrator, domain analyst, frontier-tech searcher, mining-application searcher, and synthesizer).

### 🧠 Long-Horizon Memory

Pluggable **long-term memory systems** maintain conversation context across sessions. The sequential memory architecture enables agents to remember and reason over extended interactions through persistent storage.

### 💻 CLI Backend Service

A **CLI** backend mode for flexible deployment — one-click, zero-configuration startup with deep customization support for open-source developers.

## Development & Usage

- [DEV_SETUP](./docs/DEV_SETUP.md) — setup and usage guide for developers
- [DEV_ARCHITECTURE](./docs/DEV_ARCHITECTURE.md) — agentic system design and overall architecture
