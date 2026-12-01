"""Install machine-local context hooks; preserve unrelated handlers and permissions."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/agent_context.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", choices=["codex", "claude", "agy"], required=True)
    args = parser.parse_args()
    locations = {"codex": ".codex/hooks.json", "claude": ".claude/settings.local.json", "agy": ".agents/hooks.json"}
    path = ROOT / locations[args.host]
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    command = f'python -X utf8 "{SCRIPT.as_posix()}" --host {args.host}'

    def handler(suffix=""):
        return {"type": "command", "command": command + suffix, "timeout": 10}

    if args.host == "agy":
        data["homevlog-context"] = {
            "SessionStart": [handler(" --startup")],
            "PostToolUse": [{"matcher": "run_command|read_file|sed_file|view_file|replace_file_content|multi_replace_file_content|write_to_file", "hooks": [handler(" --queue")]}],
            "PreInvocation": [handler()],
        }
    else:
        hooks = data.setdefault("hooks", {})
        events = {"PreToolUse": [{"matcher": "*", "hooks": [handler()]}]}
        if args.host == "claude":
            events["SessionStart"] = [{"matcher": "startup|resume|clear|compact", "hooks": [handler(" --startup")]}]
        for event, additions in events.items():
            existing = hooks.get(event, [])
            if any(SCRIPT.as_posix() in str(group) or str(SCRIPT) in str(group) for group in existing):
                raise SystemExit(f"Context hook already installed in {path}; inspect before updating")
            hooks[event] = existing + additions
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)
    print(path)
    if args.host == "codex":
        print("Review and trust this exact hook in Codex Settings > Hooks before relying on delivery.")


if __name__ == "__main__":
    main()
