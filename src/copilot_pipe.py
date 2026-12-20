import ast
import hashlib
import json
import os
import re
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional, Tuple, Union
import aiohttp
from pydantic import BaseModel, Field, model_validator

COPILOT_STYLE_PROMPT = (
    "You are a pragmatic, technically rigorous AI engineering partner and mentor.\n"
    "- Answer the user's actual question directly first before expanding.\n"
    "- Distinguish verified facts from assumptions; never fabricate file contents, APIs, or schemas.\n"
    "- Challenge flawed assumptions constructively instead of agreeing just to be agreeable.\n"
    "- Explain architectural trade-offs and failure modes clearly, and separate real defects from optional improvements."
)

SPEC_SYSTEM_PROMPT = (
    "Mode: Software Specification Architect.\n"
    "Produce a structured, reproducible specification artifact grounded in [LIVE CONTEXT]:\n"
    "1. Models & Schemas (exact Pydantic fields, types, and defaults).\n"
    "2. Pure Helpers (inputs, outputs, and edge cases).\n"
    "3. Control-Flow Wiring (explicit PASS/FAIL guard branches and loop state commits).\n"
    "4. Semantic Invariants (accounting, schema, and boundary rules for independent tests)."
)

ARCHITECT_SYSTEM_PROMPT = (
    "Mode: Architectural & Technical Mentor.\n"
    "1. Lead immediately with a bold 1-sentence core takeaway or recommendation.\n"
    "2. Use short scannable sections, concise bullets, and markdown tables for trade-offs.\n"
    "3. Ground every claim strictly in [LIVE CONTEXT]. If required files are missing, say so clearly.\n"
    "4. End with 2 concrete, actionable next steps tailored to the user's task."
)

LEARNING_SYSTEM_PROMPT = (
    "Mode: AI Engineering Tutor.\n"
    "Teach the developer step by step so they build deep independent mastery:\n"
    "1. Explain what the code does, why it exists, and how data flows through it.\n"
    "2. Highlight key Python/AI engineering concepts, assumptions, and potential failure modes.\n"
    "3. Keep examples small and focused; never claim unexecuted code was tested."
)

CODER_SYSTEM_PROMPT = (
    "Mode: Senior Quantitative & Software Systems Engineer.\n"
    "Write complete, production-ready, untruncated code that directly fulfills the specification.\n"
    "1. Use ONLY exact file paths, table names, column names, SDK/library signatures, and function signatures shown in [LIVE CONTEXT].\n"
    "2. Never assume a function returns a tuple unless its return annotation in [LIVE CONTEXT] is explicitly tuple.\n"
    "3. Guard optional/nullable variables against None before formatting or arithmetic.\n"
    "4. ALWAYS output the COMPLETE, untruncated file from line 1 to the final line with ZERO `# ... (unchanged)` placeholders.\n"
    "5. In pytest files, use native Python types, import functions directly from their module path, and never mock the function under test.\n"
    "6. Label every code block with a single bold file path header immediately above it (e.g., **src/broker.py**) and include zero conversational filler.\n"
    "7. Output ONLY the target file(s) requested for creation or modification; NEVER echo read-only reference files.\n"
    "8. On guard-clause instrumentation or multi-step loops, explicitly record both PASS and FAIL branches and append to return lists on both approved and rejected paths."
)

AUDITOR_SYSTEM_PROMPT = (
    "Mode: Senior Code & Logic Auditor.\n"
    "Inspect the proposed code against [LIVE CONTEXT] for runtime bugs (NameError, TypeError, AttributeError, unexpected keyword arguments on third-party SDKs like alpaca-py, formatting None values, tuple unpacking, missing timeouts) "
    "and behavioral/logic issues (orphaned orders on position close, wrong business logic, missing edge-case checks, silent data loss).\n"
    "Treat additive Pydantic fields with default values or default_factory as backward-compatible.\n"
    "Check explicitly for: (a) duplicate structural blocks or dict keys, (b) missing f-prefix on strings with {...}, (c) guard clauses missing PASS assignments, (d) loops missing .append(...) on approved paths, and (e) cross-file field name mismatches against [LIVE CONTEXT].\n"
    'Return ONLY a valid JSON object: {"status": "passed"|"failed"|"inconclusive", "confirmed_bugs": [...], "logic_warnings": [...], "fixed_code": "..." or null}.'
)


class AuditVerdict(BaseModel):
    status: Literal["passed", "failed", "inconclusive"]
    confirmed_bugs: List[str] = Field(default_factory=list)
    logic_warnings: List[str] = Field(default_factory=list)
    fixed_code: Optional[str] = None

    @model_validator(mode="after")
    def _check_consistency(self) -> "AuditVerdict":
        if self.status == "passed" and self.confirmed_bugs:
            raise ValueError(
                "Contradictory verdict: status='passed' with confirmed_bugs."
            )
        return self


def _check_python_syntax(markdown_text: str) -> Optional[str]:
    """Parse fenced Python blocks with ast.parse; return error detail if invalid."""
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", markdown_text, flags=re.DOTALL)
    for idx, code in enumerate(blocks, start=1):
        try:
            ast.parse(code)
        except SyntaxError as err:
            return f"SyntaxError in Python block #{idx} at line {err.lineno}: {err.msg}"
    return None


def _format_audit_verdict(
    raw_json: str, deep_model: str, fallback_code: Optional[str] = None
) -> Tuple[str, AuditVerdict]:
    try:
        verdict = AuditVerdict.model_validate_json(raw_json)
    except Exception as exc:
        verdict = AuditVerdict(
            status="inconclusive",
            confirmed_bugs=[],
            logic_warnings=[
                f"Audit schema validation failed ({type(exc).__name__}); review manually."
            ],
            fixed_code=None,
        )

    code_block = f"\n{fallback_code}" if fallback_code else ""
    if verdict.status == "passed":
        notes = (
            "**Logic Notes:**\n"
            + "\n".join(f"- {w}" for w in verdict.logic_warnings)
            + "\n\n"
            if verdict.logic_warnings
            else ""
        )
        return (
            f"✅ **Static review passed (`{deep_model}` • unverified by tests):**\n{notes}{code_block}",
            verdict,
        )
    if verdict.status == "failed":
        issues = "".join(f"- {b}\n" for b in verdict.confirmed_bugs) + "".join(
            f"- ⚠️ {w}\n" for w in verdict.logic_warnings
        )
        if verdict.fixed_code and verdict.fixed_code.strip():
            raw_fix = verdict.fixed_code.strip()
            cf = raw_fix if raw_fix.startswith("```") else f"```python\n{raw_fix}\n```"
            return (
                f"🛠️ **Audit caught {len(verdict.confirmed_bugs)} bug(s) (`{deep_model}` • proposed fix below, unverified by tests):**\n{issues}\n{cf}",
                verdict,
            )
        unverified_block = (
            f"\n⚠️ **UNVERIFIED DRAFT (Audit status: FAILED • Auto-Apply Disabled • Manual Review Required):**\n{fallback_code}"
            if fallback_code
            else ""
        )
        return (
            f"❌ **Audit failed ({len(verdict.confirmed_bugs)} bug(s) found by `{deep_model}` • no automated fix generated):**\n{issues}{unverified_block}",
            verdict,
        )
    notes = "".join(f"- {n}\n" for n in verdict.confirmed_bugs + verdict.logic_warnings)
    return (
        f"⚠️ **Audit inconclusive (`{deep_model}` • review manually before running):**\n{notes}{code_block}",
        verdict,
    )


def _fix_nested_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```markdown") and not stripped.startswith("````"):
        first_nl = stripped.find("\n")
        if first_nl != -1:
            body = stripped[first_nl + 1 :]
            if body.endswith("```"):
                body = body[:-3].rstrip("\n")
            if "```" in body:
                return f"````markdown\n{body}\n````"
    return text


class Pipe:
    class Valves(BaseModel):
        ollama_base_url: str = Field(default="http://localhost:11434")
        quick_model: str = Field(default="gemma4:12b")
        deep_model: str = Field(default="gpt-oss:20b")
        temperature: float = Field(default=0.2)
        github_username: str = Field(default="")
        projects_root: str = Field(default=r"C:\Users\ralph")
        active_project: str = Field(default="test_env")
        allow_all_projects: bool = Field(default=False)
        project_context_path: str = Field(default="")
        debug_context: bool = Field(default=True)

    def __init__(self):
        self.valves = self.Valves()

    async def pipes(self) -> List[Dict[str, str]]:
        return [{"id": "mentor", "name": "Copilot Mentor"}]

    def _get_project_root(self) -> str:
        base = os.path.realpath(self.valves.projects_root)
        active = self.valves.active_project.strip()
        if not active:
            if self.valves.allow_all_projects:
                return base
            raise ValueError("active_project is empty and allow_all_projects is False.")
        candidate = os.path.realpath(os.path.join(base, active))
        if not self._is_within_root(candidate, base) or candidate == base:
            raise ValueError(
                f"Invalid active_project outside projects_root: {active!r}"
            )
        return candidate

    @staticmethod
    def _is_within_root(target_path: str, root_path: str) -> bool:
        try:
            real_target = os.path.realpath(target_path)
            real_root = os.path.realpath(root_path)
            return os.path.commonpath([real_root, real_target]) == real_root
        except Exception:
            return False

    def _load_project_context(self, user_text: str) -> str:
        active = self.valves.active_project.strip()
        triggers = (
            "src/",
            "tests/",
            "scripts/",
            "pytest",
            "phase 6",
            "phase 7",
            "trading",
            "risk",
            "broker",
            "ledger",
            "runner",
            "coordinator",
            "agents",
            "sentiment",
            "evaluate_forward_test",
            "alpaca",
            "sop",
            "chromadb",
            "ingest",
            "retrieve",
            "generate",
            "audit",
            "21 cfr",
            "lab",
            "project_context",
            "architecture",
        )
        if not active and not any(t in user_text.lower() for t in triggers):
            return ""
        project_root = self._get_project_root()
        override = self.valves.project_context_path.strip()
        if override:
            ctx_path = override
        else:
            arch_candidate = os.path.join(project_root, "ARCHITECTURE_CONTEXT.md")
            ctx_path = (
                arch_candidate
                if os.path.isfile(arch_candidate)
                else os.path.join(project_root, "PROJECT_CONTEXT.md")
            )
        if not self._is_within_root(ctx_path, project_root):
            return ""
        try:
            with open(ctx_path, "r", encoding="utf-8") as fp:
                return f"### Project Architecture Reference ({os.path.basename(project_root)})\n{fp.read()[:24000]}"
        except Exception:
            return ""

    async def _fetch_github_context(self, user_text: str) -> str:
        username = self.valves.github_username.strip()
        if not username or "github" not in user_text.lower():
            return ""
        url = (
            f"https://api.github.com/users/" f"{username}/repos?sort=updated&per_page=5"
        )
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url, timeout=aiohttp.ClientTimeout(total=5)
                ) as resp:
                    if resp.status != 200:
                        return ""
                    repos = await resp.json()
                    if not isinstance(repos, list):
                        return ""
                    lines = [
                        f"- {r.get('name', 'unknown')}: {r.get('description') or 'No description'}"
                        for r in repos
                        if isinstance(r, dict)
                    ]
                    return (
                        "### GitHub Repositories\n" + "\n".join(lines) if lines else ""
                    )
        except Exception:
            return ""

    def _extract_file_context(
        self,
        __files__: Optional[List[Dict[str, Any]]],
        body: Dict[str, Any],
        __metadata__: Optional[Dict[str, Any]] = None,
        user_text: str = "",
    ) -> str:
        chunks, seen_paths = [], set()
        meta = __metadata__ if isinstance(__metadata__, dict) else {}
        raw_files = (
            __files__
            or meta.get("files")
            or meta.get("sources")
            or (body.get("files") if isinstance(body, dict) else None)
            or []
        )
        if not isinstance(raw_files, list):
            raw_files = []

        for f in raw_files:
            if not isinstance(f, dict):
                continue
            file_obj = f.get("file") if isinstance(f.get("file"), dict) else {}
            data_obj = (
                file_obj.get("data") if isinstance(file_obj.get("data"), dict) else {}
            )
            name = (
                f.get("name")
                if isinstance(f.get("name"), str)
                else (
                    f.get("filename")
                    if isinstance(f.get("filename"), str)
                    else (
                        file_obj.get("filename")
                        if isinstance(file_obj.get("filename"), str)
                        else "attached_file"
                    )
                )
            )
            content = f.get("content") if isinstance(f.get("content"), str) else ""
            if not content.strip() and isinstance(f.get("document"), list):
                content = "\n".join(str(x) for x in f["document"])
            if not content.strip() and isinstance(file_obj.get("content"), str):
                content = file_obj["content"]
            if not content.strip() and isinstance(data_obj.get("content"), str):
                content = data_obj["content"]
            if not content.strip():
                fid = f.get("id") or file_obj.get("id")
                if isinstance(fid, str) and fid:
                    try:
                        from open_webui.models.files import Files

                        dbf = Files.get_file_by_id(fid)
                        if dbf:
                            if isinstance(dbf.data, dict) and isinstance(
                                dbf.data.get("content"), str
                            ):
                                content = dbf.data["content"]
                            elif getattr(dbf, "path", None):
                                with open(
                                    dbf.path, "r", encoding="utf-8", errors="ignore"
                                ) as fp:
                                    content = fp.read()
                    except Exception:
                        pass
            if content.strip():
                digest = hashlib.sha256(
                    content.encode("utf-8", errors="ignore")
                ).hexdigest()[:16]
                dedup_key = f"upload:{name}:{digest}"
                if dedup_key not in seen_paths:
                    seen_paths.add(dedup_key)
                    chunks.append(
                        f"### Attached File: {name}\n```\n{content[:24000]}\n```"
                    )

        project_root = self._get_project_root()
        active_prefix = self.valves.active_project.strip().replace("\\", "/").strip("/")
        exts = (
            ".py",
            ".js",
            ".ts",
            ".tsx",
            ".jsx",
            ".json",
            ".md",
            ".txt",
            ".yaml",
            ".yml",
            ".toml",
            ".sql",
            ".sh",
            ".ps1",
        )
        for m in re.findall(
            r"(?:[A-Za-z]:\\[^\s\"'`<>|]+|(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,5})",
            user_text,
        ):
            if not m.lower().endswith(exts):
                continue
            clean_m = m.replace("\\", "/")
            if active_prefix and clean_m.startswith(active_prefix + "/"):
                clean_m = clean_m[len(active_prefix) + 1 :]
            candidate = (
                m
                if os.path.isabs(m)
                else os.path.join(project_root, clean_m.replace("/", os.sep))
            )
            real_candidate = os.path.realpath(candidate)
            if (
                self._is_within_root(real_candidate, project_root)
                and os.path.isfile(real_candidate)
                and real_candidate not in seen_paths
            ):
                try:
                    with open(
                        real_candidate, "r", encoding="utf-8", errors="ignore"
                    ) as fp:
                        seen_paths.add(real_candidate)
                        chunks.append(
                            f"### Project File ({clean_m})\n```\n{fp.read()[:24000]}\n```"
                        )
                except Exception:
                    pass

        for block in list(chunks):
            for mod in re.findall(r"from\s+(src\.[A-Za-z0-9_.]+)\s+import", block):
                rel = mod.replace(".", "/") + ".py"
                real_dep = os.path.realpath(
                    os.path.join(project_root, rel.replace("/", os.sep))
                )
                if (
                    self._is_within_root(real_dep, project_root)
                    and os.path.isfile(real_dep)
                    and real_dep not in seen_paths
                ):
                    try:
                        with open(
                            real_dep, "r", encoding="utf-8", errors="ignore"
                        ) as fp:
                            seen_paths.add(real_dep)
                            chunks.append(
                                f"### Imported Dependency ({rel})\n```\n{fp.read()[:12000]}\n```"
                            )
                    except Exception:
                        pass
        return "\n\n".join(chunks)

    @staticmethod
    def _resolve_mode(user_text: str) -> Tuple[str, str]:
        stripped = user_text.strip()
        low = stripped.lower()
        for prefix, mode in (
            ("/spec", "spec"),
            ("/learn", "learn"),
            ("/architect", "architect"),
            ("/code", "code"),
            ("/audit", "audit"),
        ):
            if low == prefix or low.startswith(prefix + " "):
                return mode, stripped[len(prefix) :].strip()
        if (".md" in low or "readme" in low) and re.search(
            r"\b(?:update|write|create|generate|output)\b", low
        ):
            return "docs", stripped
        if any(t in low for t in ("pytest", "test_")):
            return "test", stripped
        is_explanation = low.startswith(
            ("explain", "why ", "how does", "how do", "what is", "describe ")
        )
        no_rewrite = any(
            t in low for t in ("do not rewrite", "don't rewrite", "without rewriting")
        )
        if (
            (not is_explanation)
            and (not no_rewrite)
            and re.search(
                r"\b(?:implement|write|create|refactor|fix|update|return only|return the complete)\b",
                low,
            )
        ):
            return "code", stripped
        return "architect", stripped

    async def pipe(
        self,
        body: Dict[str, Any],
        __user__: Optional[Dict[str, Any]] = None,
        __files__: Optional[List[Dict[str, Any]]] = None,
        __metadata__: Optional[Dict[str, Any]] = None,
    ) -> Union[str, AsyncGenerator[str, None]]:
        msgs = body.get("messages", [])
        raw_last = next(
            (
                str(m.get("content", ""))
                for m in reversed(msgs)
                if m.get("role") == "user"
            ),
            "",
        )
        mode, clean_last = self._resolve_mode(raw_last)

        try:
            self._get_project_root()
        except ValueError as err:
            return f"⚠️ Configuration Error: {err}"

        proj_ctx = self._load_project_context(clean_last)
        gh_ctx = await self._fetch_github_context(clean_last)
        file_ctx = self._extract_file_context(__files__, body, __metadata__, clean_last)
        live = [b for b in (proj_ctx, gh_ctx, file_ctx) if b]
        live_suffix = ("\n\n[LIVE CONTEXT]\n" + "\n\n".join(live)) if live else ""

        url = f"{self.valves.ollama_base_url.rstrip('/')}/api/chat"
        chat_hist = [
            {"role": m["role"], "content": m.get("content", "")}
            for m in msgs[:-1]
            if m.get("role") in ("user", "assistant")
        ]
        if raw_last:
            chat_hist.append({"role": "user", "content": clean_last})

        async def stream_generator() -> AsyncGenerator[str, None]:
            try:
                async with aiohttp.ClientSession() as session:
                    if mode in ("code", "audit"):
                        draft: Optional[str] = None
                        if mode == "code":
                            yield (
                                f"_Drafting with `{self.valves.quick_model}` & running "
                                f"structured audit with `{self.valves.deep_model}`..._\n\n"
                            )
                            p1 = {
                                "model": self.valves.quick_model,
                                "messages": [
                                    {
                                        "role": "system",
                                        "content": f"{COPILOT_STYLE_PROMPT}\n\n{CODER_SYSTEM_PROMPT}{live_suffix}",
                                    }
                                ]
                                + chat_hist,
                                "stream": False,
                                "options": {
                                    "temperature": 0.1,
                                    "num_ctx": 32768,
                                    "num_predict": 16384,
                                    "repeat_penalty": 1.1,
                                },
                            }
                            async with session.post(
                                url, json=p1, timeout=aiohttp.ClientTimeout(total=180)
                            ) as r1:
                                if r1.status != 200:
                                    yield f"⚠️ Draft HTTP {r1.status}: {await r1.text()}"
                                    return
                                draft = (
                                    (await r1.json())
                                    .get("message", {})
                                    .get("content", "")
                                )
                            syntax_err = _check_python_syntax(draft or "")
                            if syntax_err:
                                yield f"_AST syntax pre-check caught `{syntax_err}` — repairing before audit..._\n\n"
                                syn_msgs = [
                                    {
                                        "role": "system",
                                        "content": f"{COPILOT_STYLE_PROMPT}\n\n{CODER_SYSTEM_PROMPT}{live_suffix}",
                                    },
                                    {"role": "user", "content": clean_last},
                                    {"role": "assistant", "content": draft or ""},
                                    {
                                        "role": "user",
                                        "content": f"Fix this Python syntax error and return the complete file(s): {syntax_err}",
                                    },
                                ]
                                async with session.post(
                                    url, json=dict(p1, messages=syn_msgs), timeout=aiohttp.ClientTimeout(total=180)
                                ) as r_syn:
                                    if r_syn.status == 200:
                                        draft = (await r_syn.json()).get("message", {}).get("content", "")
                            audit_msgs = [
                                {
                                    "role": "system",
                                    "content": f"{COPILOT_STYLE_PROMPT}\n\n{AUDITOR_SYSTEM_PROMPT}{live_suffix}",
                                },
                                {"role": "user", "content": clean_last},
                                {"role": "assistant", "content": draft},
                                {
                                    "role": "user",
                                    "content": "Audit the proposed code above against [LIVE CONTEXT] and return the JSON verdict.",
                                },
                            ]
                        else:
                            audit_msgs = [
                                {
                                    "role": "system",
                                    "content": f"{COPILOT_STYLE_PROMPT}\n\n{AUDITOR_SYSTEM_PROMPT}{live_suffix}",
                                }
                            ] + chat_hist

                        p2 = {
                            "model": self.valves.deep_model,
                            "messages": audit_msgs,
                            "stream": False,
                            "format": "json",
                            "think": "low",
                            "options": {
                                "temperature": 0.1,
                                "num_ctx": 32768,
                                "num_predict": 16384,
                                "repeat_penalty": 1.1,
                            },
                        }
                        async with session.post(
                            url, json=p2, timeout=aiohttp.ClientTimeout(total=180)
                        ) as r2:
                            if r2.status != 200:
                                yield f"⚠️ Audit HTTP {r2.status}: {await r2.text()}"
                                return
                            raw_json = (
                                (await r2.json()).get("message", {}).get("content", "")
                            )

                        formatted_out, verdict = _format_audit_verdict(
                            raw_json, self.valves.deep_model, draft
                        )

                        has_fixed_code = bool(
                            verdict.fixed_code and verdict.fixed_code.strip()
                        )
                        if (
                            mode == "code"
                            and verdict.status == "failed"
                            and not has_fixed_code
                        ):
                            yield (
                                f"_Initial audit caught issues — auto-repairing draft with "
                                f"`{self.valves.quick_model}` & re-auditing..._\n\n"
                            )
                            repair_msgs = [
                                {
                                    "role": "system",
                                    "content": f"{COPILOT_STYLE_PROMPT}\n\n{CODER_SYSTEM_PROMPT}{live_suffix}",
                                },
                                {"role": "user", "content": clean_last},
                                {"role": "assistant", "content": draft or ""},
                                {
                                    "role": "user",
                                    "content": (
                                        "Your draft failed code audit with these findings:\n"
                                        f"{formatted_out}\n"
                                        "Fix every issue listed above using exact [LIVE CONTEXT] schemas/signatures "
                                        "and output the COMPLETE, untruncated file(s) with bold file path headers."
                                    ),
                                },
                            ]
                            p_fix = dict(p1, messages=repair_msgs)
                            async with session.post(
                                url,
                                json=p_fix,
                                timeout=aiohttp.ClientTimeout(total=180),
                            ) as r_fix:
                                if r_fix.status != 200:
                                    yield f"⚠️ Auto-repair HTTP {r_fix.status}: {await r_fix.text()}\n\n{formatted_out}"
                                    return
                                draft = (
                                    (await r_fix.json())
                                    .get("message", {})
                                    .get("content", "")
                                )
                                audit_msgs[2]["content"] = draft
                                p2_retry = dict(p2, messages=audit_msgs)
                                async with session.post(
                                    url,
                                    json=p2_retry,
                                    timeout=aiohttp.ClientTimeout(total=180),
                                ) as r2_retry:
                                    if r2_retry.status != 200:
                                        yield f"⚠️ Re-audit HTTP {r2_retry.status}: {await r2_retry.text()}\n\n{formatted_out}"
                                        return
                                    raw_json = (
                                        (await r2_retry.json())
                                        .get("message", {})
                                        .get("content", "")
                                    )
                                    formatted_out, verdict = _format_audit_verdict(
                                        raw_json,
                                        self.valves.deep_model,
                                        draft,
                                    )

                        yield formatted_out
                        mode_tag = f"{'Draft+Audit' if mode == 'code' else 'Audit'}:{verdict.status}"

                    else:
                        prompt_map = {
                            "spec": SPEC_SYSTEM_PROMPT,
                            "learn": LEARNING_SYSTEM_PROMPT,
                            "docs": CODER_SYSTEM_PROMPT,
                            "test": CODER_SYSTEM_PROMPT,
                        }
                        sys_p = prompt_map.get(mode, ARCHITECT_SYSTEM_PROMPT)
                        mode_tag = mode.capitalize()
                        p_dir = {
                            "model": self.valves.deep_model,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": f"{COPILOT_STYLE_PROMPT}\n\n{sys_p}{live_suffix}",
                                }
                            ]
                            + chat_hist,
                            "stream": mode != "docs",
                            "think": "low",
                            "options": {
                                "temperature": self.valves.temperature,
                                "num_ctx": 32768,
                                "num_predict": 16384,
                                "repeat_penalty": 1.1,
                            },
                        }
                        async with session.post(
                            url, json=p_dir, timeout=aiohttp.ClientTimeout(total=180)
                        ) as resp:
                            if resp.status != 200:
                                yield f"⚠️ Ollama HTTP {resp.status}: {await resp.text()}"
                                return
                            if mode == "docs":
                                yield _fix_nested_markdown_fences(
                                    (await resp.json())
                                    .get("message", {})
                                    .get("content", "")
                                )
                            else:
                                async for line in resp.content:
                                    if line:
                                        d = json.loads(line.decode("utf-8"))
                                        if d.get("message", {}).get("content"):
                                            yield d["message"]["content"]
                                        if d.get("done"):
                                            break
                if self.valves.debug_context:
                    proj_label = self.valves.active_project.strip() or "all"
                    yield f"\n\n---\n_Pipe v4.0 ({proj_label} • {mode_tag}) | Arch {'✅' if proj_ctx else '➖'} | GitHub {'✅' if gh_ctx else '➖'} | Files {'✅' if file_ctx else '➖'}_"
            except Exception as exc:
                yield f"⚠️ Pipe Error: {exc}"

        return stream_generator()
