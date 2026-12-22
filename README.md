# Local Dual-Model AI Engineering Orchestrator (v4.0)

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Open WebUI](https://img.shields.io/badge/Open_WebUI-Pipe_Function-111827)
![Ollama](https://img.shields.io/badge/Runtime-Ollama_Local-000000?logo=ollama&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-15%2F15_Passing-2EA44F?logo=pytest&logoColor=white)
![Execution](https://img.shields.io/badge/Execution-100%25_Offline-0F766E)
![License: MIT](https://mg.shields.io/badge/License-MIT-blue.svg)

A **deterministic-first, 100% offline** Open WebUI Pipe function that orchestrates a local **Drafter + Auditor + Auto-Repair** engineering loop on consumer GPUs—eliminating cloud API costs, preventing data leakage, and catching structural defects before code ever reaches your test suite.

---

## Core Engineering Philosophy

> **Deterministic-First, AI-When-Necessary:** Use deterministic Python logic wherever correctness, routing, parsing, and safety bounds can be explicitly defined and verified. Invoke local LLMs strictly where synthesis or reasoning is required—never allowing probabilistic outputs to bypass static validation or safety gates.

---

## Architecture & Control Flow

Rather than trusting a single-pass LLM response, `/code` requests pass through a structured **Draft → Static & LLM Audit → Bounded Auto-Repair → Re-Audit** pipeline:

```mermaid
flowchart TD
    A[User Prompt / Slash Command] --> B{Deterministic Command Router}
    B -->|/arch| C[System Architect Mode<br/><i>gpt-oss:20b</i>]
    B -->|/code| D[Fast Code Drafter<br/><i>gemma4:12b</i>]
    B -->|Standard Chat| E[Direct Local Chat<br/><i>gemma4:12b</i>]

    D --> F[Deterministic AST & Invariant Checks]
    F --> G[Structured Code Auditor<br/><i>gpt-oss:20b</i>]
    G -->|PASS| H[Verified Output + Audit Status Badge]
    G -->|FAIL: Defects Found| I[Targeted Auto-Repair Pass<br/><i>gemma4:12b</i>]
    I --> J[Re-Audit Verification Gate<br/><i>gpt-oss:20b</i>]
    J --> H
```

--- 

## Key Features

* **Dual-Model Separation of Concerns:** Pairs a fast, code-focused drafter (`gemma4:12b`) with a dedicated reasoning auditor (`gpt-oss:20b`) so generation speed and defect detection do not compromise one another.
* **Automated Draft–Audit–Repair Loop (`/code`):** Automatically detects syntax errors, missing edge-case guards, concurrency hazards, and incomplete logic—triggering a targeted repair pass and re-audit before returning code.
* **Architecture & Design Review Mode (`/arch`):** Routes system design, trade-off analysis, and failure-mode reviews directly to the reasoning model.
* **Deterministic Guardrails & Safe Fallbacks:** Enforces explicit command routing, structured audit parsing, bounded retry loops, and graceful error handling—zero external network calls.
* **Configurable Open WebUI Valves:** Tune model tags, temperature, context windows, and audit behavior directly inside the Open WebUI admin panel without editing source code.

---

## Previews

### 1. `/architect` Mode Overview & `/code` Static Review Gate
*Demonstrates `/architect` routing and `/code` drafting `src/lab_validation.py` with `gemma4:12b` alongside the `gpt-oss:20b` static review badge.*
![Architect Mode and Code Static Review](docs/1.png)

### 2. Dual-Model Code Generation (`validate_batch_record` — Part 1)
*Shows strict type annotations, timezone-aware ISO-8601 parsing, and global duplicate `sample_id` detection.*
![Generated Lab Validation Code Part 1](docs/2.png)

### 3. Edge-Case Guardrails & `Draft+Audit:passed` Footer (`validate_batch_record` — Part 2)
*Shows clock-skew, hold-time, and pH range validation rules concluding with the `Draft+Audit:passed` status footer.*
![Generated Lab Validation Code Part 2 and Audit Footer](docs/3.png)

---

## Slash Commands & Routing

| Command | Active Role(s) | Purpose |
| :--- | :--- | :--- |
| **`/code <prompt>`** | `gemma4:12b` → `gpt-oss:20b` | Runs the full **Draft → Audit → Auto-Repair → Re-Audit** loop with static review badges. |
| **`/arch <prompt>`** | `gpt-oss:20b` | Deep system architecture, schema design, trade-off analysis, and failure-mode review. |
| *(No prefix)* | `gemma4:12b` | Low-latency direct chat for quick questions, explanations, and brainstorming. |

---

## Hardware & Local Stack

Built and benchmarked for single-GPU local workstations (tested on **NVIDIA RTX 5080 16GB VRAM** + **AMD Ryzen 9 9950X3D**):

1. **Ollama** running locally (`http://localhost:11434`)
2. **Open WebUI** (Functions / Pipe integration)
3. **Pulled Local Models:**
   ```bash
   ollama pull gemma4:12b
   ollama pull gpt-oss:20b
