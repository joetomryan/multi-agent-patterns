# Multi-Agent Orchestration Patterns

<div align="center">

![Agentic AI](https://img.shields.io/badge/Agentic%20AI-Orchestration-0f2027?style=for-the-badge)
![LangGraph](https://img.shields.io/badge/LangGraph-State%20Machines-0f2027?style=for-the-badge)
![Nemotron](https://img.shields.io/badge/NVIDIA%20Nemotron-3%20Nano-76b900?style=for-the-badge)
![Production](https://img.shields.io/badge/Battle--Tested-Production-success?style=for-the-badge)

**Reusable multi-agent orchestration patterns for building production agentic AI systems. Covers task decomposition, parallel execution, supervisor hierarchies, reasoning loops, and model routing — with reference implementations in LangGraph, CrewAI, and raw Python.**

</div>

---

> **Context:** These patterns were extracted and generalized from production multi-agent systems I built as Founding AI Engineer at [100x.inc](https://100x.inc). The production codebase lives in the org — this repo contains framework-agnostic design patterns, architecture docs, and clean reference implementations you can adapt.

---

## Why This Exists

Most multi-agent tutorials show a toy demo — three agents writing a blog post. Real production systems are different. You deal with latency budgets, context window limits, cascading failures, cost control across dozens of LLM calls, and agents that need to coordinate state across long-running workflows.

This repo documents the patterns I've found actually work in production, along with the tradeoffs behind each one.

---

## Patterns

### 1. Supervisor-Worker Hierarchy

The most common production pattern. A supervisor agent decomposes a task, delegates to specialized workers, and synthesizes results. Workers have no knowledge of each other — the supervisor owns coordination.

**When to use:** Tasks that split cleanly into independent subtasks with a final aggregation step.

```mermaid
graph TD
    User["User Request"] --> Sup["Supervisor Agent<br/>━━━━━━━━━━<br/>• Task decomposition<br/>• Worker dispatch<br/>• Result synthesis"]

    Sup --> W1["Worker: Research<br/>━━━━━━━━━━<br/>RAG + Web Search"]
    Sup --> W2["Worker: Analysis<br/>━━━━━━━━━━<br/>Structured reasoning"]
    Sup --> W3["Worker: Execution<br/>━━━━━━━━━━<br/>Tool calling + API"]

    W1 -->|Results| Sup
    W2 -->|Results| Sup
    W3 -->|Results| Sup

    Sup --> Out["Final Response"]

    style Sup fill:#e94560,color:#fff
    style W1 fill:#0f3460,color:#fff
    style W2 fill:#0f3460,color:#fff
    style W3 fill:#0f3460,color:#fff
```

**Key design decisions:**
- Workers run in parallel via `asyncio.gather` — supervisor waits for all before synthesizing
- Each worker gets a scoped context window, not the full conversation history
- Supervisor prompt includes a **task routing table** — explicit rules for which worker handles what, not LLM-decided routing

```python
# Pattern: Parallel worker dispatch with scoped context
async def supervisor_node(state: AgentState) -> AgentState:
    task = state["user_request"]
    plan = await planner.decompose(task)

    # Dispatch workers in parallel with scoped context
    results = await asyncio.gather(*[
        workers[subtask.type].execute(
            query=subtask.query,
            context=subtask.scoped_context,  # NOT full history
            timeout=subtask.deadline_ms
        )
        for subtask in plan.subtasks
    ])

    synthesis = await synthesizer.combine(results, original_task=task)
    return {**state, "response": synthesis}
```

---

### 2. DAG Workflow with Conditional Routing

A directed acyclic graph where each node is a processing stage, and edges can be conditional. Unlike a simple chain, the graph can skip nodes, branch, or route based on intermediate results.

**When to use:** Multi-step workflows where the path depends on what's discovered at each stage. This is the pattern behind most production conversation engines.

```mermaid
graph LR
    A["Input Parser"] --> B["Intent Classifier"]
    B -->|"Factual"| C["RAG Retrieval"]
    B -->|"Action"| D["Tool Router"]
    B -->|"Conversational"| E["Direct Generation"]
    C --> F["Evidence Gate"]
    F -->|"Sufficient"| G["Grounded Response"]
    F -->|"Insufficient"| E
    D --> H["Tool Execution"]
    H --> G
    E --> G
    G --> I["Output Sanitizer"]

    style B fill:#e94560,color:#fff
    style F fill:#e94560,color:#fff
```

**Key insight:** The conditional edges are where production systems break. If your intent classifier is 90% accurate, 10% of requests go down the wrong path. I use **confidence thresholds with fallback** — if the classifier isn't confident, route to a safe default path rather than guessing.

```python
# Pattern: Confidence-gated conditional routing
def route_intent(state: AgentState) -> str:
    intent = state["classified_intent"]
    confidence = state["intent_confidence"]

    if confidence < CONFIDENCE_THRESHOLD:
        return "fallback_safe_path"  # Don't guess

    return {
        "factual": "rag_retrieval",
        "action": "tool_router",
        "conversational": "direct_generation",
    }.get(intent.type, "fallback_safe_path")
```

---

### 3. Reasoning Loop with Exit Conditions

An agent that iterates — plan, execute, observe, reflect — until it reaches a satisfactory answer or hits a resource limit. This is the ReAct pattern, but production-hardened with explicit exit conditions.

**When to use:** Open-ended tasks where the number of steps isn't known upfront. Research, debugging, complex analysis.

```mermaid
graph TD
    Start["Task Input"] --> Plan["Plan Next Step"]
    Plan --> Execute["Execute Action<br/>(tool call / generation)"]
    Execute --> Observe["Observe Result"]
    Observe --> Reflect["Reflect: Is this sufficient?"]
    Reflect -->|"No + budget remaining"| Plan
    Reflect -->|"Yes"| Output["Final Answer"]
    Reflect -->|"No + budget exhausted"| Partial["Best-Effort Answer<br/>+ Uncertainty Flag"]

    style Reflect fill:#e94560,color:#fff
    style Partial fill:#533483,color:#fff
```

**What kills this pattern in production:**
- **Infinite loops.** The agent decides it's "not sufficient" forever. Fix: hard cap on iterations AND token budget
- **Cost explosion.** Each loop iteration is a full LLM call. Fix: use a cheaper model for the reflect step (see Pattern 5)
- **Context bloat.** Each iteration adds to the context. Fix: summarize previous iterations instead of appending raw history

```python
# Pattern: Budget-aware reasoning loop
async def reasoning_loop(task: str, max_iterations: int = 5, max_tokens: int = 8000):
    history = []
    tokens_used = 0

    for i in range(max_iterations):
        plan = await planner.next_step(task, summarize(history))
        result = await executor.run(plan)
        tokens_used += result.token_count

        # Reflect using a CHEAPER model
        judgment = await reflector.evaluate(
            task, result,
            model="nemotron-3-nano"  # Fast + cheap for binary judgment
        )

        history.append({"step": plan, "result": result, "judgment": judgment})

        if judgment.sufficient:
            return FinalAnswer(result, confidence=judgment.confidence)

        if tokens_used > max_tokens:
            return BestEffort(result, exhausted=True)

    return BestEffort(history[-1]["result"], max_iterations_hit=True)
```

---

### 4. Parallel Agent Teams

Multiple independent agents work on the same problem from different angles, then a synthesis agent merges their outputs. Unlike supervisor-worker, the agents here aren't doing subtasks — they're providing **diverse perspectives** on the same task.

**When to use:** Tasks where quality matters more than speed, and different approaches might yield different insights. Analysis, code review, research synthesis.

```mermaid
graph TD
    Task["Task"] --> Fork["Fork"]

    Fork --> A1["Agent: Conservative<br/>━━━━━━━━━━<br/>Low temperature<br/>Structured output<br/>Evidence-heavy"]
    Fork --> A2["Agent: Creative<br/>━━━━━━━━━━<br/>High temperature<br/>Lateral thinking<br/>Novel connections"]
    Fork --> A3["Agent: Adversarial<br/>━━━━━━━━━━<br/>Devil's advocate<br/>Edge cases<br/>Failure modes"]

    A1 --> Merge["Synthesis Agent<br/>━━━━━━━━━━<br/>• Identify consensus<br/>• Resolve conflicts<br/>• Merge strengths"]
    A2 --> Merge
    A3 --> Merge

    Merge --> Out["Final Output"]

    style Fork fill:#0f3460,color:#fff
    style Merge fill:#e94560,color:#fff
```

**This pattern maps directly to Claude Code's agent teams** — a lead session coordinates parallel agents, each owning a piece of the problem. The key is making sure agents have enough independence that parallelization actually helps, rather than three agents producing the same output with slightly different wording.

---

### 5. Tiered Model Routing

Not every agent call needs your most expensive model. This pattern routes different stages of a workflow to different models based on the reasoning depth required.

**When to use:** Always. This is a cost optimization pattern that should be layered on top of any multi-agent system.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    TIERED MODEL ROUTING                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   Tier 1: Heavyweight Reasoning                                      │
│   ┌──────────────────────────────────────────────────────────────┐  │
│   │  Models: Claude Opus 4.6 / GPT-4o / Nemotron 3 Ultra        │  │
│   │  Use for: Planning, synthesis, complex generation            │  │
│   │  ~$15–25 / 1M output tokens                                 │  │
│   └──────────────────────────────────────────────────────────────┘  │
│                                                                      │
│   Tier 2: Fast Reasoning                                             │
│   ┌──────────────────────────────────────────────────────────────┐  │
│   │  Models: Claude Sonnet 4.5 / GPT-4o-mini / Nemotron 3 Super │  │
│   │  Use for: Classification, routing, structured extraction     │  │
│   │  ~$3–15 / 1M output tokens                                  │  │
│   └──────────────────────────────────────────────────────────────┘  │
│                                                                      │
│   Tier 3: Lightweight / Edge                                         │
│   ┌──────────────────────────────────────────────────────────────┐  │
│   │  Models: Nemotron 3 Nano / Claude Haiku 4.5                  │  │
│   │  Use for: Reflection, validation, boolean checks, filtering  │  │
│   │  ~$0.25–1 / 1M output tokens                                │  │
│   │  Nemotron 3 Nano: 4x throughput, 1M context, 3B active      │  │
│   └──────────────────────────────────────────────────────────────┘  │
│                                                                      │
│   ══════════════════════════════════════════════════════════════════ │
│                                                                      │
│   Rule: Use the CHEAPEST model that can do the job.                 │
│   A supervisor planning step needs Tier 1.                           │
│   A "is this answer good enough?" check needs Tier 3.               │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Why Nemotron 3 Nano is a game-changer for multi-agent systems:** Most agent architectures waste expensive tokens on simple decisions. Nemotron 3 Nano's hybrid Mamba-Transformer MoE architecture activates only 3B parameters per forward pass while maintaining strong reasoning accuracy. With 4x the throughput of its predecessor and a native 1M-token context window, it's built for exactly the kind of high-frequency, low-complexity calls that multi-agent systems generate — validation, classification, reflection, routing. I use it as the default for any agent call that doesn't require deep generation.

```python
# Pattern: Model router based on task complexity
MODEL_TIERS = {
    "plan":       {"model": "claude-opus-4-6",    "tier": 1},
    "synthesize": {"model": "claude-opus-4-6",    "tier": 1},
    "generate":   {"model": "claude-sonnet-4-5",  "tier": 2},
    "classify":   {"model": "nemotron-3-nano",    "tier": 3},
    "validate":   {"model": "nemotron-3-nano",    "tier": 3},
    "reflect":    {"model": "nemotron-3-nano",    "tier": 3},
    "gate":       {"model": "nemotron-3-nano",    "tier": 3},
}

async def routed_call(task_type: str, prompt: str, **kwargs):
    config = MODEL_TIERS[task_type]
    return await llm_client.complete(
        model=config["model"],
        prompt=prompt,
        **kwargs
    )
```

---

### 6. Context Compaction for Long-Running Agents

Agents that run for many iterations accumulate context. Eventually you hit the window limit and the system breaks. This pattern uses a compaction agent to summarize older context, preserving critical information while staying within budget.

**When to use:** Any agent that runs for more than 5-10 turns, or any system with persistent memory across sessions.

```
Conversation context over time:

Turn 1:  [████████░░░░░░░░░░░░░░░░░░░░░░] 8K tokens
Turn 5:  [██████████████████░░░░░░░░░░░░░] 36K tokens
Turn 10: [██████████████████████████░░░░░] 78K tokens
Turn 15: [█████████████████████████████▓▓] 120K tokens ← approaching limit

With compaction:

Turn 1:  [████████░░░░░░░░░░░░░░░░░░░░░░] 8K tokens
Turn 5:  [██████████████████░░░░░░░░░░░░░] 36K tokens
         ↓ compact turns 1-3 into summary
Turn 6:  [████░░░░██████████░░░░░░░░░░░░░] 22K tokens
Turn 10: [████████████████████░░░░░░░░░░░] 48K tokens
         ↓ compact turns 1-7 into summary
Turn 11: [████░░░░████████░░░░░░░░░░░░░░░] 30K tokens
```

**What to preserve during compaction:**
- Key decisions and their reasoning
- Tool call results (facts, not the call itself)
- User preferences and constraints stated earlier
- Active task state and progress

**What to discard:**
- Intermediate reasoning that led to a final answer
- Failed attempts (unless the failure is informative)
- Verbose tool outputs that have been summarized

---

## Framework Comparison (From Production Experience)

I've shipped systems in LangGraph, CrewAI, and raw Python. Here's an honest take:

| Dimension | LangGraph | CrewAI | Raw Python |
|:----------|:----------|:-------|:-----------|
| **Best for** | Complex stateful workflows with conditional logic | Role-based teams with clear task delegation | Full control, latency-critical systems |
| **State management** | Built-in, graph-scoped, excellent | Shared crew context, simpler | You build it yourself |
| **Debugging** | Graph visualization helps a lot | Harder — agent autonomy = unpredictability | Full control, but no tooling |
| **Latency overhead** | Minimal — state deltas only | Higher — full context passing between agents | Zero framework overhead |
| **When I avoid it** | Simple chains that don't need a graph | When I need sub-second latency | When the team needs to maintain it after me |

**My default:** LangGraph for anything with branching or state. Raw Python + asyncio for real-time systems where every millisecond matters. CrewAI for rapid prototyping when I need to validate a multi-agent idea before building it properly.

---

## Anti-Patterns (Things That Burned Me)

**"Let the LLM decide which agent to call"**
Sounds elegant. Fails in production. The LLM will occasionally route to the wrong agent, and your error rate becomes your routing accuracy. Use explicit rules or a fine-tuned classifier. Save LLM routing for genuinely ambiguous cases.

**"Give every agent the full conversation history"**
Context windows aren't free. Three agents with 50K tokens each = 150K tokens per turn. Scope each agent's context to what it actually needs. Your token bill will thank you.

**"One model for everything"**
The biggest cost mistake in multi-agent systems. A reflection check ("is this good enough? yes/no") does not need the same model as a complex synthesis step. See Pattern 5.

**"No timeout on agent calls"**
An agent that hangs blocks the entire workflow. Every external call — LLM, tool, retrieval — needs a timeout and a fallback. The fallback can be a cheaper model, a cached response, or a graceful degradation.

**"Testing agents by running them"**
Integration tests are necessary but insufficient. Unit test each node independently with mocked LLM responses. Assert on state transitions, not output text. You can't reliably assert on LLM output, but you can assert on what your code does with it.

---

## Running the Examples

```bash
git clone https://github.com/joetomryan/multi-agent-patterns.git
cd multi-agent-patterns

# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Set your API keys
cp .env.example .env
# Edit .env with your keys

# Run individual patterns
python patterns/supervisor_worker.py
python patterns/dag_conditional.py
python patterns/reasoning_loop.py
python patterns/parallel_teams.py
python patterns/tiered_routing.py
```

Each pattern is self-contained with inline comments explaining the design decisions.

---

## Repo Structure

```
multi-agent-patterns/
│
├── patterns/
│   ├── supervisor_worker.py        # Pattern 1: Supervisor-Worker
│   ├── dag_conditional.py          # Pattern 2: DAG with conditional routing
│   ├── reasoning_loop.py           # Pattern 3: ReAct with exit conditions
│   ├── parallel_teams.py           # Pattern 4: Parallel agent teams
│   ├── tiered_routing.py           # Pattern 5: Model tier routing
│   └── context_compaction.py       # Pattern 6: Long-running context mgmt
│
├── utils/
│   ├── llm_client.py               # Unified LLM interface (multi-provider)
│   ├── state.py                    # Shared state management primitives
│   └── monitoring.py               # Token tracking and cost estimation
│
├── docs/
│   ├── FRAMEWORK_COMPARISON.md     # LangGraph vs CrewAI vs raw Python
│   ├── COST_OPTIMIZATION.md        # Token budgeting strategies
│   └── FAILURE_MODES.md            # What goes wrong and how to fix it
│
├── tests/
│   ├── test_routing.py
│   ├── test_state_transitions.py
│   └── test_compaction.py
│
├── .env.example
├── requirements.txt
└── README.md
```

---

## Built From Production Experience

These patterns come from building and operating multi-agent systems at [100x.inc](https://100x.inc), where I designed the orchestration layer behind production AI agents used by 20+ firms. The abstractions here are framework-agnostic — the ideas apply whether you're using LangGraph, CrewAI, OpenAI Agents SDK, or rolling your own.

If you're building multi-agent systems and something here doesn't match your experience, I'd like to hear about it. Open an issue or reach out.

---

<div align="center">

**[Joe Tom Ryan](https://github.com/joetomryan)** · Founding AI Engineer · [LinkedIn](https://linkedin.com/in/joetomryan)

</div>
