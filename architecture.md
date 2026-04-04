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
| **LLM Gateway** | **OpenRouter** | Provides **provider abstraction with configurable model fallbacks** (e.g., Gemini 3.1 Flash-Lite for search $\\rightarrow$ Claude 4.5 for synthesis). |
| **Durable Memory** | **ChromaDB** | Uses the PersistentClient to save embeddings directly to local disk (data/chroma/), avoiding the overhead of a separate database container. |
| **Immunity Layer** | **vcrpy** | Facilitates **deterministic replay** of HTTP calls via "cassettes" (data/cassettes/). Cassettes are periodically refreshed to ensure data freshness while protecting your IP during development. |

### ---

**2\. Systems Architecture & Data Flow**

The project runs within a single **Docker container** hosted in **WSL**, with storage mapped to the local filesystem for persistence and Windows-native review.

* **Stateful Exploration (LangGraph):** The "Brain" moves through a graph of nodes: Query\_Generation $\\rightarrow$ Search $\\rightarrow$ Evaluation. If the evaluation fails, it loops back with refined constraints.  
* **Structured Output (Typed Writer Boundary):** Once the research state is finalized, a dedicated writer module executes a fixed contract to format the data into a Markdown report.  
* **The Divide:** The /outputs directory is a bind-mount. This allows the agent to write a report in the container that you can immediately open and preview in Windows.

### ---

**3\. The "Lead" Narrative (Interview Strategy)**

This project isn't just about "making it work"; it's about **operational excellence**:

* **Reliability:** "By using vcrpy, I’ve ensured that our development loop is cost-efficient and deterministic. We can replay the exact research flow to debug reasoning errors without burning tokens or triggering search engine rate limits."  
* **Modernity:** "I chose LangGraph for its explicit state-machine approach and kept the writer boundary as plain typed Python because the PoC benefits more from clarity, replayability, and low-friction review than from additional framework surface area."  
* **Optimization:** "The agent's primary task is to identify its own 'Narrow Pipe.' It monitors retrieval latency and synthesis accuracy, adjusting its search breadth vs. depth based on available context."

### ---

**4\. Conceptual Repository Structure**

Organized for "tourability" during a technical deep-dive or code review:

Plaintext

/research-agent-poc  
├── data/  
│   ├── chroma/            \# Persistent vector storage  
│   └── cassettes/         \# VCR recordings (Periodic refresh required)  
├── outputs/               \# Final .md reports (Visible to Windows)  
├── src/  
│   ├── research/          \# LangGraph Nodes & State Schema  
│   ├── writer/            \# Typed report formatting boundary  
│   └── main.py            \# Entry point for Codex CLI  
├── Dockerfile             \# Unified Python environment  
└── README.md              \# Architecture & "Narrow Pipe" logic documentation

### ---

**5\. Operational Dependencies**

* **External:** OpenRouter API Key (becomes relevant once the project moves beyond the synthetic cassette-backed backend into live provider integration).  
* **Secrets:** Handled via \~/.secrets/ and passed to the container at runtime.  
* **Persistence:** Local disk writes for both Chroma and VCR cassettes ensure that docker stop/start does not result in data loss.

This version of the plan is sharp, defensible, and focuses on the high-value problems of agentic AI. It is ready for the Codex agent to prepare a full design..
