from pathlib import Path
import pytest
from pydantic import ValidationError
import asyncio
from unittest.mock import patch
from src.copilot_pipe import (
    AuditVerdict,
    Pipe,
    _fix_nested_markdown_fences,
    _format_audit_verdict,
)


def test_nested_markdown_fence_upgrade():
    raw = "```markdown\n# Title\n```python\nprint(1)\n```\n```"
    fixed = _fix_nested_markdown_fences(raw)
    assert fixed.startswith("````markdown\n")
    assert fixed.endswith("\n````")


def test_slash_mode_overrides_and_boundaries():
    assert Pipe._resolve_mode("/learn Explain RRF") == ("learn", "Explain RRF")
    assert Pipe._resolve_mode("/architect Design review") == ("architect", "Design review")
    assert Pipe._resolve_mode("/code Add helper") == ("code", "Add helper")
    assert Pipe._resolve_mode("/audit Check src/api.py") == ("audit", "Check src/api.py")
    assert Pipe._resolve_mode("/coder Test") == ("architect", "/coder Test")
    assert Pipe._resolve_mode("Explain why this needs to be updated") == (
        "architect",
        "Explain why this needs to be updated",
    )


def test_project_isolation_and_fail_closed_empty_project(tmp_path: Path):
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()
    (proj_a / "app.py").write_text("PROJECT_A_OK = True", encoding="utf-8")
    (proj_a / "PROJECT_CONTEXT.md").write_text("ARCH_A", encoding="utf-8")
    (proj_b / "secret.py").write_text("SECRET_B = True", encoding="utf-8")
    (proj_b / "PROJECT_CONTEXT.md").write_text("SECRET_CTX", encoding="utf-8")

    p = Pipe()
    p.valves.projects_root = str(tmp_path)
    p.valves.active_project = "proj_a"
    assert "ARCH_A" in p._load_project_context("General question with no keywords")

    p.valves.project_context_path = str(proj_b / "PROJECT_CONTEXT.md")
    assert p._load_project_context("check src/") == ""

    ctx = p._extract_file_context(None, {}, None, "Inspect app.py and ../proj_b/secret.py")
    assert "PROJECT_A_OK" in ctx
    assert "SECRET_B" not in ctx

    p.valves.active_project = ""
    with pytest.raises(ValueError):
        p._get_project_root()

    p.valves.allow_all_projects = True
    assert p._get_project_root() == str(tmp_path.resolve())


def test_duplicate_attachment_names_different_content_retained(tmp_path: Path):
    p = Pipe()
    p.valves.projects_root = str(tmp_path)
    p.valves.allow_all_projects = True
    p.valves.active_project = ""
    files = [
        {"name": "notes.txt", "content": "ALPHA_123"},
        {"name": "notes.txt", "content": "BRAVO_456"},
    ]
    ctx = p._extract_file_context(files, {}, None, "")
    assert "ALPHA_123" in ctx
    assert "BRAVO_456" in ctx


def test_audit_verdict_schema_and_formatting():
    out_invalid, verdict_invalid = _format_audit_verdict("not valid json", "gpt-oss:20b", "```python\nx=1\n```")
    assert verdict_invalid.status == "inconclusive"
    assert "inconclusive" in out_invalid.lower()

    out_fail_no_fix, verdict_fail = _format_audit_verdict(
        '{"status": "failed", "confirmed_bugs": ["Undefined var x"], "logic_warnings": [], "fixed_code": null}',
        "gpt-oss:20b",
    )
    assert verdict_fail.status == "failed"
    assert "no automated fix generated" in out_fail_no_fix


    with pytest.raises(ValidationError):
        AuditVerdict.model_validate_json(
            '{"status": "passed", "confirmed_bugs": ["Bug"], "logic_warnings": [], "fixed_code": null}'
        )

class _FakeResponse:
    def __init__(self, status: int, payload: object = None, text_body: str = ""):
        self.status = status
        self._payload = payload
        self._text = text_body

    async def json(self):
        return self._payload

    async def text(self):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeSession:
    def __init__(self, post_responses=None, get_responses=None, recorded_calls=None):
        self._post = list(post_responses or [])
        self._get = list(get_responses or [])
        self.calls = recorded_calls if recorded_calls is not None else []

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, json))
        return self._post.pop(0)

    def get(self, url, timeout=None):
        self.calls.append(("GET", url, None))
        return self._get.pop(0)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _collect_pipe(pipe_obj: Pipe, body: dict) -> str:
    async def _run():
        res = await pipe_obj.pipe(body)
        if isinstance(res, str):
            return res
        parts = []
        async for chunk in res:
            parts.append(chunk)
        return "".join(parts)

    return asyncio.run(_run())


def test_code_orchestration_draft_and_audit():
    p = Pipe()
    p.valves.allow_all_projects = True
    p.valves.active_project = ""
    calls = []
    responses = [
        _FakeResponse(200, {"message": {"content": "```python\ndef add(a, b): return a + b\n```"}}),
        _FakeResponse(
            200,
            {
                "message": {
                    "content": '{"status": "passed", "confirmed_bugs": [], "logic_warnings": [], "fixed_code": null}'
                }
            },
        ),
    ]
    with patch("aiohttp.ClientSession", side_effect=lambda: _FakeSession(post_responses=responses, recorded_calls=calls)):
        out = _collect_pipe(
            p,
            {
                "messages": [
                    {"role": "user", "content": "Previous context"},
                    {"role": "assistant", "content": "Understood"},
                    {"role": "user", "content": "/code Implement add(a, b)"},
                ]
            },
        )
    assert "Static review passed" in out
    assert "def add(a, b): return a + b" in out
    assert len(calls) == 2
    assert calls[0][2]["model"] == p.valves.quick_model
    assert calls[1][2]["model"] == p.valves.deep_model
    assert "def add(a, b): return a + b" in calls[1][2]["messages"][2]["content"]


def test_ollama_http_error_handling():
    p = Pipe()
    p.valves.allow_all_projects = True
    p.valves.active_project = ""
    responses = [_FakeResponse(503, text_body="Ollama model unavailable")]
    with patch("aiohttp.ClientSession", side_effect=lambda: _FakeSession(post_responses=responses)):
        out = _collect_pipe(p, {"messages": [{"role": "user", "content": "/code Implement helper"}]})
    assert "Draft HTTP 503" in out


def test_github_rest_api_endpoint_called():
    p = Pipe()
    p.valves.github_username = "rjayrms"
    calls = []
    get_res = [_FakeResponse(200, [{"name": "lab-sop-rag-assistant", "description": "cGMP RAG"}])]
    with patch("aiohttp.ClientSession", side_effect=lambda: _FakeSession(get_responses=get_res, recorded_calls=calls)):
        gh_ctx = asyncio.run(p._fetch_github_context("Check my github repos"))
        assert calls[0][1] == (
        "https://api.github.com/users/"
        + "rjayrms/repos?sort=updated&per_page=5"
    )

    assert "lab-sop-rag-assistant" in gh_ctx

def test_self_repair_triggered_and_reaudited():
    p = Pipe()
    p.valves.allow_all_projects = True
    p.valves.active_project = ""
    calls = []
    responses = [
        _FakeResponse(200, {"message": {"content": "```python\nx = y\n```"}}),
        _FakeResponse(
            200,
            {
                "message": {
                    "content": '{"status": "failed", "confirmed_bugs": ["NameError: y is not defined"], "logic_warnings": [], "fixed_code": null}'
                }
            },
        ),
        _FakeResponse(200, {"message": {"content": "```python\ny = 1\nx = y\n```"}}),
        _FakeResponse(
            200,
            {
                "message": {
                    "content": '{"status": "passed", "confirmed_bugs": [], "logic_warnings": [], "fixed_code": null}'
                }
            },
        ),
    ]
    with patch(
        "aiohttp.ClientSession",
        side_effect=lambda: _FakeSession(post_responses=responses, recorded_calls=calls),
    ):
        out = _collect_pipe(p, {"messages": [{"role": "user", "content": "/code Define x"}]})
    assert len(calls) == 4
    assert "y = 1\nx = y" in calls[3][2]["messages"][2]["content"]
    assert "Static review passed" in out

def test_self_repair_bounded_to_one_retry():
    p = Pipe()
    p.valves.allow_all_projects = True
    p.valves.active_project = ""
    calls = []
    fail_json = '{"status": "failed", "confirmed_bugs": ["Still broken"], "logic_warnings": [], "fixed_code": null}'
    responses = [
        _FakeResponse(200, {"message": {"content": "```python\nbad1\n```"}}),
        _FakeResponse(200, {"message": {"content": fail_json}}),
        _FakeResponse(200, {"message": {"content": "```python\nbad2\n```"}}),
        _FakeResponse(200, {"message": {"content": fail_json}}),
    ]
    with patch(
        "aiohttp.ClientSession",
        side_effect=lambda: _FakeSession(post_responses=responses, recorded_calls=calls),
    ):
        out = _collect_pipe(p, {"messages": [{"role": "user", "content": "/code Write code"}]})
    assert len(calls) == 4
    assert "Audit failed" in out

def test_self_repair_http_error_reported():
    p = Pipe()
    p.valves.allow_all_projects = True
    p.valves.active_project = ""
    fail_json = '{"status": "failed", "confirmed_bugs": ["Bug"], "logic_warnings": [], "fixed_code": null}'
    responses = [
        _FakeResponse(200, {"message": {"content": "```python\nbad\n```"}}),
        _FakeResponse(200, {"message": {"content": fail_json}}),
        _FakeResponse(502, text_body="Bad Gateway"),
    ]
    with patch(
        "aiohttp.ClientSession",
        side_effect=lambda: _FakeSession(post_responses=responses),
    ):
        out = _collect_pipe(p, {"messages": [{"role": "user", "content": "/code Write code"}]})
    assert "Auto-repair HTTP 502" in out
from src.copilot_pipe import _check_python_syntax


def test_spec_slash_mode_routing():
    assert Pipe._resolve_mode("/spec Add trailing stop") == ("spec", "Add trailing stop")


def test_architecture_context_auto_discovery(tmp_path: Path):
    proj = tmp_path / "proj_arch"
    proj.mkdir()
    (proj / "ARCHITECTURE_CONTEXT.md").write_text("ARCH_V4_DISCOVERED", encoding="utf-8")

    p = Pipe()
    p.valves.projects_root = str(tmp_path)
    p.valves.active_project = "proj_arch"
    assert "ARCH_V4_DISCOVERED" in p._load_project_context("General prompt")


def test_failed_audit_preserves_unverified_draft():
    out, verdict = _format_audit_verdict(
        '{"status": "failed", "confirmed_bugs": ["Bug 1"], "logic_warnings": [], "fixed_code": null}',
        "gpt-oss:20b",
        "```python\nx = 1\n```",
    )
    assert verdict.status == "failed"
    assert "no automated fix generated" in out
    assert "UNVERIFIED DRAFT" in out
    assert "x = 1" in out


def test_python_ast_syntax_precheck():
    assert _check_python_syntax("```python\ndef ok():\n    return 1\n```") is None
    err = _check_python_syntax("```python\ndef broken(:\n    pass\n```")
    assert err is not None and "SyntaxError" in err


