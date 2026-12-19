# Local Dual-Model AI Engineering Orchestrator

A local-first, multi-model AI engineering assistant built as an Open WebUI `Pipe` function (`v3.9`). It coordinates specialized local Ollama models for code drafting, Pydantic-validated static code auditing, bounded self-repair, project-isolated file retrieval, and step-by-step developer tutoring.

> **Copyright Notice:** © 2026 Ralph Justin Ramos. All rights reserved. Proprietary software — no license or permission is granted to copy, reproduce, modify, distribute, or use this code without explicit written permission from the author.

## Architecture Overview

```text
User Prompt (/code, /audit, /architect, /learn) + Project Context & Attachments
       │
       ▼
 Fast Drafter (gemma4:12b) ──► Initial code / implementation draft
       │
       ▼
 Structured Auditor (gpt-oss:20b, format="json") ──► Pydantic AuditVerdict
       │
       ├──► passed / inconclusive ──► Return verified response
       └──► failed (no fix) ──► Bounded 1-Retry Self-Repair ──► Re-verify & Return
```

![Local Dual-Model AI Engineering Orchestrator Preview](docs/ui_preview.png)

## Key Capabilities

* **Dual-Model Draft & Structured Audit (`/code`):** Routes initial code generation to a fast local model (`gemma4:12b`) and passes the draft plus live project context to a deeper reasoning model (`gpt-oss:20b`) with Ollama `format="json"` structured output.
* **Pydantic Schema Validation (`AuditVerdict`):** Enforces strict schema and logical consistency checks (`passed` | `failed` | `inconclusive`), automatically degrading malformed or contradictory verdicts to `inconclusive` rather than claiming success.
* **Bounded Self-Repair Loop:** When an audit fails without providing corrected code, the pipeline automatically feeds the structured findings back to the drafting model for a single bounded repair pass followed by re-verification.
* **Canonical Project Isolation (`_is_within_root`):** Uses `os.path.realpath` and `os.path.commonpath` to lock `PROJECT_CONTEXT.md` loading, file lookups, and `from src.*` dependency resolution strictly inside the configured `active_project` directory (failing closed when unconfigured).
* **Explicit Operating Modes:** Supports `/learn` (step-by-step tutor mode), `/architect` (design review), `/code` (draft + audit), and `/audit` (standalone structured audit) with word-boundary routing.
* **SHA-256 Attachment Deduplication:** Content-hashes uploaded files so distinct attachments sharing identical filenames and lengths are preserved.

## Configuration (Open WebUI Valves)

| Valve | Default | Description |
| :--- | :--- | :--- |
| `ollama_base_url` | `http://localhost:11434` | Local Ollama server endpoint |
| `quick_model` | `gemma4:12b` | Model used for fast code drafting and auto-repair |
| `deep_model` | `gpt-oss:20b` | Model used for structured JSON auditing, tutoring, and architecture |
| `projects_root` | `""` | Base workspace directory containing local repositories |
| `active_project` | `""` | Target project folder name inside `projects_root` |
| `allow_all_projects` | `False` | Explicit opt-in required to allow empty `active_project` |
| `github_username` | `""` | Optional GitHub username for repository metadata lookups |

## Running the Regression Suite

```bash
python -m pytest tests/test_pipe.py -v
```

Covers **11 unit and mocked integration tests** validating mode routing, `AuditVerdict` schema and status-consistency enforcement, bounded self-repair behavior, canonical path-isolation guardrails, and SHA-256 attachment deduplication.
