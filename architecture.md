This refined plan for **"The Constraint-Aware Researcher"** moves the spotlight away from infrastructure and onto the architectural decisions that define a Lead-level AI project: **state management, durable execution, and rigid component boundaries.**

## ---

**Project: Constraint-Aware Agentic Research**

**Strategic Goal:** A high-fidelity proof-of-concept (PoC) demonstrating how to identify and mitigate bottlenecks in an autonomous research pipeline. This project proves mastery over stateful orchestration, durable execution, and the separation of exploratory logic from production artifact generation.

### **1\. The "Lean" Technology Stack**

The architecture is consolidated into a single-container runtime for maximum signal and minimum plumbing.

| Component | Technology | Strategic Rationale |
| :---- | :---- | :---- |
| **Control Loop** | **LangGraph** | Chosen for **explicit graph state, checkpointing, and replay.** It enables "Time-Travel" debugging and ensures the research process is durable and recoverable. |
| **Artifact Boundary** | **Typed Python Writer Module** | A small, explicit Python contract separates exploratory orchestration from deterministic artifact generation without introducing extra framework weight. |
| **LLM Gateway** | **OpenRouter** | Provides **provider abstraction with configurable per-role model routing**. The current implementation uses a free primary model with a paid fallback for bounded live-provider work. |
| **Durable Memory** | **ChromaDB** | Uses the PersistentClient to save embeddings directly to local disk (data/chroma/), avoiding the overhead of a separate database container. |
| **Immunity Layer** | **vcrpy** | Facilitates **deterministic replay** of HTTP calls via "cassettes" (data/cassettes/). Cassettes are periodically refreshed to ensure data freshness while protecting your IP during development. |
| **Runtime Config** | **Typed Python Dataclasses** | Centralizes provider selection, model routes, retry policy, persistence paths, and live/replay flags in one explicit startup contract. |

### ---

**2\. Systems Architecture & Data Flow**

The project runs within a single **Docker container** hosted in **WSL**, with storage mapped to the local filesystem for persistence and Windows-native review.

* **Stateful Exploration (LangGraph):** The "Brain" moves through a graph of nodes: Search $\\rightarrow$ Evaluation $\\rightarrow$ Refine. If the evaluation fails, it loops back with refined constraints before finalization.  
* **Structured Output (Typed Writer Boundary):** Once the research state is finalized, a dedicated writer module executes a fixed contract to format the data into a Markdown report.  
* **Runtime Bootstrap:** A small entrypoint loads typed runtime config, constructs providers, checkpointing, Chroma, and output paths, then runs the graph end to end.  
* **The Divide:** The /outputs directory is a bind-mount. This allows the agent to write a report in the container that you can immediately open and preview in Windows.

Important current limitation:

* **"Search" is not yet grounded retrieval.** In the synthetic backend, search replays fixed cassette responses. In the OpenRouter backend, search currently asks a model to generate evidence-shaped JSON. That validates provider plumbing and live integration, but it is not the same as true tool-backed web search or retrieval over external sources.
* **Constraint matching is still intentionally simple.** The current retrieval path works best when scenarios use literal, source-backed phrases. A future milestone should improve semantic matching so richer constraints do not depend on exact textual overlap.

Planned finish sequence:

* **Milestone 5: Grounded Retrieval.** Replace pseudo-search with a real retrieval boundary that preserves replayability and normalized evidence contracts. The current policy is seed-URL-first, allowlist-only, replay-first by default, and blocks Google/YouTube domains unless explicitly overridden.
* **Milestone 6: Provenance-Aware Output.** Carry source metadata through evaluation and into the Markdown writer so reports can cite concrete evidence and surface open gaps explicitly.
* **Milestone 7: Operator Surface And Hardening.** Add the narrow runtime surface and documentation needed to run non-synthetic inputs end to end and demo the project cleanly.

### ---

**3\. The "Lead" Narrative (Interview Strategy)**

This project isn't just about "making it work"; it's about **operational excellence**:

* **Reliability:** "By using vcrpy, I’ve ensured that our development loop is cost-efficient and deterministic. We can replay the exact research flow to debug reasoning errors without burning tokens or triggering search engine rate limits."  
* **Modernity:** "I chose LangGraph for its explicit state-machine approach and kept the writer boundary as plain typed Python because the PoC benefits more from clarity, replayability, and low-friction review than from additional framework surface area."  
* **Operational Discipline:** "Live provider usage is explicit and bounded. Default development runs stay offline, replay from cassettes, and only record new fixtures when a maintainer opts in."  
* **Optimization:** "The agent's primary task is to identify its own 'Narrow Pipe.' Today that means reasoning over evidence records and refinement hints. A future retrieval milestone can make the search stage truly grounded."
* **Closure Strategy:** "After milestone 4, the remaining work is intentionally narrow: make evidence grounded, make outputs traceable, then harden the runtime surface for demos and review."
* **Safety Posture:** "The retriever is designed to fail closed. It only touches explicit seed URLs on approved domains, applies per-domain request budgets and delays, and blocks Google/YouTube by default to avoid risky traffic patterns."
* **Demo Lesson:** "The first live grounding demo showed that orchestration alone is not enough; scenario phrasing, scenario-specific fixtures, and budget sizing all affect whether grounded retrieval terminates cleanly."

### ---

**4\. Conceptual Repository Structure**

Organized for "tourability" during a technical deep-dive or code review:

Plaintext

/research-agent-poc  
├── data/  
│   ├── chroma/            \# Persistent vector storage  
│   ├── checkpoints/       \# LangGraph checkpoint persistence  
│   └── cassettes/         \# VCR recordings (Periodic refresh required)  
├── outputs/               \# Final .md reports (Visible to Windows)  
├── src/  
│   ├── config.py          \# Typed runtime configuration  
│   ├── providers/         \# Synthetic and OpenRouter provider adapters  
│   ├── research/          \# LangGraph Nodes & State Schema  
│   ├── writer/            \# Typed report formatting boundary  
│   └── main.py            \# Runtime bootstrap entry point  
├── Dockerfile             \# Unified Python environment  
└── README.md              \# Architecture & "Narrow Pipe" logic documentation

### ---

**5\. Operational Dependencies**

* **External:** OpenRouter API Key exposed to the application as `OPENROUTER_API_KEY` (becomes relevant once the project moves beyond the synthetic cassette-backed backend into live provider integration).  
* **Secrets:** The application contract is the `OPENROUTER_API_KEY` environment variable. For container runs, Docker Secrets may remain the source of truth, but container startup should map the mounted secret into `OPENROUTER_API_KEY` before launching Python. Local runs may set the variable directly from the shell or an untracked local env helper.  
* **Runtime Controls:** Backend selection, retry policy, persistence paths, and OpenRouter live/replay behavior are controlled through environment-driven typed runtime config.  
* **Retrieval Controls:** Live retrieval is a separate explicit opt-in. Seed URLs, allowed domains, blocked domains, per-domain request caps, delay budgets, redirect caps, and byte limits are all local policy controls.  
* **Persistence:** Local disk writes for checkpoints, Chroma, and VCR cassettes ensure that docker stop/start does not result in data loss.  
* **Safety Defaults:** Default test and development behavior should remain replay-first. Live OpenRouter traffic and cassette recording should require explicit opt-in.

This version of the plan is sharp, defensible, and focuses on the high-value problems of agentic AI. It is ready for the Codex agent to prepare a full design..
