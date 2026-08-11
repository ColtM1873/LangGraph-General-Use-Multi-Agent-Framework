<div align="center">

# 🤖 LangGraph Multi-Agent Framework

*A general-purpose, production-ready multi-agent system built on LangGraph.*

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-latest-green.svg)](https://github.com/langchain-ai/langgraph)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

</div>

---

## 📖 Overview

This is a **general-purpose multi-agent framework** powered by LangGraph. It features a main orchestrator agent that delegates tasks to specialized sub-agents (weather, map, web-search, and more), with built-in long-term memory, file management tools, and a rigorous **KV Cache-preserving** summarization strategy.

If you've ever been frustrated by agents that forget what you told them ten messages ago — or by context windows that silently swallow the middle of your conversation — this framework is built for you.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Your Environment

- Open `multi_agent.py`. Every comment in the file serves as **operational guidance** — read them, don't skip them. Variable names are self-documenting; when in doubt, trust the naming.
- Fill in all placeholder fields as instructed by the annotations.
- Open `.env` and populate your API keys and connection strings following the inline guidance.

### 3. Run

```bash
python multi_agent.py
```

---

## ✨ Features

### 🔥 Strict KV Cache Preservation

The framework maintains a **rigorous KV Cache-preserving policy** throughout execution:

- **System prompts** are never altered mid-session.
- **Tool bindings** remain immutable.
- **Periodic summarization** and **full-history compression** both preserve cache prefixes — you get persistence *and* maximum model capability without paying twice for the same context.

> 💡 *Why does this matter?* API providers like DeepSeek offer ~10× cheaper inference for cache hits. This framework is designed from the ground up to maximize those hits.

### 🧠 Automatic Periodic Summarization

A built-in strategy against the **"Lost in the Middle"** problem (also known as the memory U-curve):

- At configurable token intervals, the agent pauses to summarize new conversation since the last checkpoint.
- Summaries are clearly delimited (`<对话内容阶段性总结>...</对话内容阶段性总结>`) for the model's structural understanding.
- The summarization itself rides on the **same KV Cache prefix** — no extra encoding cost.

### 📦 Full-History Compression

When you approach the max context length of your API provider:

- The framework triggers a **comprehensive history compression** pass.
- Older messages are replaced with a dense summary, while the most recent N rounds of conversation are preserved verbatim.
- Again — **KV Cache is preserved** throughout the summarization process.

### 🧬 Long-Term Memory (Semantic Search)

Beyond short-term conversational context, the framework provides **persistent long-term memory**:

| Component | Technology |
|-----------|-----------|
| Embedding Model | BGE-M3 (1024-dim) |
| Vector Store | PostgreSQL + pgvector |
| API | LangGraph `Store` (async) |

- Agent can **write** memories (`write_memory` tool) — user preferences, important facts, decisions.
- Agent can **read** memories (`read_memory` tool) — semantic retrieval via Maximum Inner Product Search.
- Retrieved memories are **automatically prepended** to user messages for context-aware responses.

### 🧰 File Management Tools

The agent can read, write, list, and manage files on disk via `FileManagementToolkit` — useful for generating HTML reports, saving outputs, or any filesystem-level task.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────┐
│                  Main Agent                      │
│     (orchestration, memory, summarization)       │
├──────────────────────────────────────────────────┤
│  Sub-Agents:                                     │
│  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌───────┐ │
│  │   Map   │ │ Weather  │ │ Railway  │ │  Web  │ │
│  │  Agent  │ │  Agent   │ │  Agent   │ │Search │ │
│  │         │ │          │ │          │ │ Agent │ │
│  └─────────┘ └──────────┘ └──────────┘ └───────┘ │
├──────────────────────────────────────────────────┤
│  Tools: Memory R/W  |  File I/O  |  MCP          │
├──────────────────────────────────────────────────┤
│  Store: PostgreSQL + pgvector (BGE-M3)           │
└──────────────────────────────────────────────────┘
```

- **Main Agent** orchestrates: delegates to sub-agents, manages memory, handles summarization.
- **Sub-Agents** are built from a single factory function — identical execution logic, parameterized by `name`, `model`, `system_prompt`, `tools`, `state_key` and `state_type` .
  - 🗺️ **Map Agent** — geographic information, routing, place lookup.
  - 🌤️ **Weather Agent** — real-time weather, hourly & 3-day forecasts, severe weather alerts.
  - 🚄 **Railway Agent** — train schedules, ticket availability, route inquiries.
  - 🌐 **Web Search Agent** — general-purpose web search and information retrieval.
- **Human-in-the-loop**: interrupt points for confirmation (e.g., "Generate HTML report?").

---

## 🛠️ Tech Stack

| Layer | Choice |
|-------|--------|
| Agent Framework | LangGraph (`StateGraph`) |
| LLM | DeepSeek V4 Pro (via API) |
| Embeddings | BGE-M3 (`HuggingFaceEmbeddings`, offline) |
| Short-term Memory | LangGraph Checkpoint (SQLite, async) |
| Long-term Memory | LangGraph Store (PostgreSQL + pgvector) |
| Tool Integration | MCP (`langchain-mcp-adapters`) |
| File Tools | `FileManagementToolkit` |

---

## 📝 License

This project is licensed under the **GNU General Public License v3.0** — see the [LICENSE](LICENSE) file for details.

> GPL v3 ensures that all derivative works remain free and open. If you modify and distribute this software, you must also make your source code available under the same license.
---

<div align="center">

### May you find delight when interacting with agents! ✨

</div>

---

## 🇨🇳 中文版

<div align="center">

# 🤖 LangGraph 多智能体框架

*基于 LangGraph 构建的通用多智能体系统*

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-latest-green.svg)](https://github.com/langchain-ai/langgraph)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

</div>

---

## 📖 项目简介

这是一个基于 LangGraph 的**通用多智能体框架**。主 agent 负责统筹调度，将任务委派给各专业子 agent（天气查询、铁路票务查询、网页搜索等），同时内置长期记忆、文件管理工具，以及一套**严格保持 KV Cache 命中**的上下文总结策略。

如果你的 agent 总是"聊到后面就忘了前面"，或者上下文窗口悄悄吞掉了对话中间的段落——这个框架就是为你准备的。

---

## 🚀 快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境

- 打开 `multi_agent.py`。文件中的**每一条注释都是运行指引**，请不要跳过。变量命名本身具有很强的表意性，信不过注释的时候，信变量名就行。
- 按注释指引，填写所有占位字段。
- 打开 `.env` 文件，按注释填写 API Key 和连接字符串。

### 3. 运行

```bash
python multi_agent.py
```

---

## ✨ 核心特性

### 🔥 严格保持 KV Cache 命中

整个框架执行期间严格遵守 **KV Cache 保持策略**：

- **System Prompt** 全程不变。
- **工具绑定**（tool binding）全程不变。
- **阶段性总结**和**全量历史压缩**均在现有 KV Cache 前缀基础上进行——不重复编码，不花冤枉钱。

> 💡 *这有什么用？* DeepSeek 等 API 提供商对 cache 命中的 token 收费仅为原价的约十分之一。本框架从架构层面最大化 cache 命中率。

### 🧠 自动阶段性总结

内置应对 **"Lost in the Middle"**（中段遗忘 / 记忆 U 型曲线）的策略：

- 每隔可配置的 token 阈值，agent 暂停对话，对上一次总结以来的新内容进行一次阶段性总结。
- 总结以 `<对话内容阶段性总结>...</对话内容阶段性总结>` 明确标记，便于模型结构化理解。
- 总结过程**复用已有 KV Cache 前缀**，几乎不产生额外编码开销。

### 📦 全量历史压缩

当对话接近 API 提供商的最大上下文长度时：

- 框架自动触发**全量历史压缩**。
- 旧消息被替换为一份精简摘要，最近 N 轮对话原样保留。
- 历史压缩全过程**保持 KV Cache 命中**。

### 🧬 长期记忆（语义检索）

除了短期的对话上下文，框架还提供**跨会话的长期记忆**：

| 组件 | 技术选型 |
|------|---------|
| 嵌入模型 | BGE-M3（1024 维） |
| 向量存储 | PostgreSQL + pgvector |
| 接口 | LangGraph `Store`（异步） |

- agent 可通过 `write_memory` 工具**写入**记忆：用户偏好、重要事实、决策记录。
- agent 可通过 `read_memory` 工具**读取**记忆：基于最大内积搜索的语义检索。
- 检索到的记忆会**自动附加**到用户消息中，实现上下文感知回复。

### 🧰 文件管理工具

agent 可通过 `FileManagementToolkit` 读写、列出、管理磁盘上的文件——适用于生成 HTML 报告、保存输出、或任何文件系统级别的操作。

---

## 🏗️ 架构

```
┌──────────────────────────────────────────────────┐
│                  Main Agent                      │
│     (orchestration, memory, summarization)       │
├──────────────────────────────────────────────────┤
│  Sub-Agents:                                     │
│  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌───────┐ │
│  │   Map   │ │ Weather  │ │ Railway  │ │  Web  │ │
│  │  Agent  │ │  Agent   │ │  Agent   │ │Search │ │
│  │         │ │          │ │          │ │ Agent │ │
│  └─────────┘ └──────────┘ └──────────┘ └───────┘ │
├──────────────────────────────────────────────────┤
│  Tools: Memory R/W  |  File I/O  |  MCP          │
├──────────────────────────────────────────────────┤
│  Store: PostgreSQL + pgvector (BGE-M3)           │
└──────────────────────────────────────────────────┘
```


- **主 Agent**：统筹调度——委派子 agent、管理记忆、处理总结。
- **子 Agent**：由统一工厂函数生成，执行逻辑完全一致，仅 `name`、`model`、`system_prompt`、`tools` 等六个参数不同。
  - 🗺️ **地图 Agent** —— 地理信息查询、路线规划、地点搜索。
  - 🌤️ **天气 Agent** —— 实时天气、逐小时预报、未来三天预报、灾害天气预警。
  - 🚄 **铁路 Agent** —— 列车时刻查询、余票查询、车次检索。
  - 🌐 **网页搜索 Agent** —— 通用网页搜索与信息检索。
- **Human-in-the-loop**：在关键节点（如"是否生成 HTML 报告？"）中断等待用户确认。

---

## 🛠️ 技术栈

| 层级 | 选择 |
|------|------|
| Agent 框架 | LangGraph (`StateGraph`) |
| 大模型 | DeepSeek V4 Pro（API 调用） |
| 嵌入模型 | BGE-M3（`HuggingFaceEmbeddings`，离线加载） |
| 短期记忆 | LangGraph Checkpoint（SQLite，异步） |
| 长期记忆 | LangGraph Store（PostgreSQL + pgvector） |
| 工具集成 | MCP（`langchain-mcp-adapters`） |
| 文件工具 | `FileManagementToolkit` |

---

## 📝 开源协议

本项目采用 **GNU General Public License v3.0** 开源协议——详见 [LICENSE](LICENSE) 文件。

> GPL v3 确保所有衍生作品保持自由和开放。如果你修改并分发本软件，你必须以相同的协议公开你的源代码。

---

<div align="center">

### 愿你与 agent 对话时，常有惊喜 ✨

</div>

---
