"""Inject approved project guidance without changing tool arguments or permissions.

Codex/Claude: PreToolUse additionalContext. AGY: PreInvocation prompt routing;
its PreToolUse contract cannot inject context. No network or repository writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ROUTES = Path(__file__).with_name("agent_context_routes.json")


def section(text: str, title: str) -> str:
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        match = re.match(r"^(#{1,6}) (.+?)\s*$", line)
        if match and match[2] == title:
            depth = len(match[1])
            end = index + 1
            while end < len(lines):
                other = re.match(r"^(#{1,6}) ", lines[end])
                if other and len(other[1]) <= depth:
                    break
                end += 1
            return "".join(lines[index:end]).strip()
    raise ValueError(f"Context heading not found: {title}")


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)


def guidance(payload: dict, root: Path = ROOT, routes_path: Path = ROUTES) -> str:
    # Only inspect tool input/prompt, never historical tool output or metadata.
    values = payload.get("tool_input", payload.get("toolCall", {}).get("args", payload.get("toolCall", {}).get("parameters", {})))
    if not values:
        values = payload.get("lastUserInput", payload.get("prompt", ""))
    text = "\n".join(strings(values)).replace("\\", "/").lower()
    routes = json.loads(routes_path.read_text(encoding="utf-8"))
    blocks = []
    seen = set()
    for route in routes:
        # Globs are expanded against real repository files, not interpreted as shell code.
        paths = [p.relative_to(root).as_posix().lower()
                 for pattern in route["paths"] for p in root.glob(pattern) if p.is_file()]
        matches = any(re.search(r"(?<![\w.-])" + re.escape(p) + r"(?![\w./-])", text)
                      for p in paths)
        if not matches:
            continue
        for source in route["sources"]:
            key = (source["file"], source.get("heading"))
            if key in seen:
                continue
            seen.add(key)
            document = root / source["file"]
            body = document.read_text(encoding="utf-8")
            if source.get("heading"):
                body = section(body, source["heading"])
            blocks.append(f"Source: {source['file']}\n{body.strip()}")
    return "\n\n".join(blocks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", choices=["codex", "claude", "agy"], required=True)
    parser.add_argument("--startup", action="store_true")
    parser.add_argument("--queue", action="store_true", help="AGY PostToolUse: queue guidance for PreInvocation")
    args = parser.parse_args()
    payload = json.load(sys.stdin)
    if args.startup:
        # Old Claude has no native AGENTS.md discovery; AGY gets the canonical global text.
        global_rules = Path.home() / ".codex/AGENTS.md"
        context = global_rules.read_text(encoding="utf-8")
        if args.host == "claude":
            context += "\n\n" + (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    elif args.host == "agy":
        session = payload.get("conversationId")
        if not session:
            raise ValueError("AGY hook requires conversationId")
        cache = Path(tempfile.gettempdir()) / "homevlog-agent-context.sqlite"
        with sqlite3.connect(cache, timeout=5) as database:
            database.execute("CREATE TABLE IF NOT EXISTS pending (session TEXT, digest TEXT, body TEXT, PRIMARY KEY(session, digest))")
            if args.queue:
                context = guidance(payload)
                if context:
                    digest = hashlib.sha256(context.encode()).hexdigest()
                    database.execute("INSERT OR IGNORE INTO pending VALUES (?, ?, ?)", (session, digest, context))
                print("{}")
                return
            database.execute("BEGIN IMMEDIATE")
            context = "\n\n".join(row[0] for row in database.execute("SELECT body FROM pending WHERE session = ? ORDER BY digest", (session,)))
            database.execute("DELETE FROM pending WHERE session = ?", (session,))
    else:
        context = guidance(payload)
    if not context:
        print("{}")
        return
    # Include a content fingerprint for inspectable delivery; do not cache an assumed delivery.
    digest = hashlib.sha256(context.encode()).hexdigest()[:12]
    context = f"HomeVlog context ({digest})\n\n" + context
    if args.host == "agy":
        result = {"injectSteps": [{"ephemeralMessage": context}]}
        if args.startup:
            result = {"injectSteps": [{"systemMessage": {"systemMessage": context}}]}
    else:
        result = {"hookSpecificOutput": {
            "hookEventName": "SessionStart" if args.startup else "PreToolUse",
            "additionalContext": context,
        }}
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
