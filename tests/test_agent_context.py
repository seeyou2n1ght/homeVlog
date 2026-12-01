"""Context delivery must select real paths and preserve instruction boundaries."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("agent_context", ROOT / "scripts/agent_context.py")
agent_context = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent_context)


def test_matching_and_nonmatching_tools():
    result = agent_context.guidance({"tool_input": {"cmd": "Get-Content src/stages/scanner.py"}})
    assert "Do not introduce blocking per-file media probing" in result
    assert "Metadata Contract" in result
    assert agent_context.guidance({"tool_input": {"cmd": "Get-Content README.md"}}) == ""


def test_windows_absolute_paths_and_no_suffix_false_positive():
    result = agent_context.guidance({"tool_input": {"file_path": str(ROOT / "src/stages/scanner.py")}})
    assert "must remain lightweight" in result
    assert agent_context.guidance({"tool_input": {"file_path": "src/stages/scanner.py.bak"}}) == ""


def test_each_configured_glob_and_source_is_valid():
    for route in json.loads(agent_context.ROUTES.read_text(encoding="utf-8")):
        for pattern in route["paths"]:
            assert any(p.is_file() for p in ROOT.glob(pattern)), pattern
        for source in route["sources"]:
            body = (ROOT / source["file"]).read_text(encoding="utf-8")
            if source.get("heading"):
                assert agent_context.section(body, source["heading"])


def test_heading_scope_does_not_leak_next_section():
    result = agent_context.section("# A\na\n## Child\nb\n# B\nsecret\n", "A")
    assert "Child" in result
    assert "secret" not in result


def test_unrelated_metadata_cannot_trigger_routes():
    assert agent_context.guidance({"tool_input": {"cmd": "git status"},
                                   "previous_output": "src/stages/scanner.py"}) == ""
