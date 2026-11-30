"""Admin CLI.

python -m biosentinel.cli create-user <username> <officer|supervisor|admin>
python -m biosentinel.cli verify-audit
python -m biosentinel.cli ping-llm
"""

from __future__ import annotations

import argparse
import getpass
import sys

from biosentinel.approvals import audit
from biosentinel.auth.rbac import Role
from biosentinel.auth.security import UserService
from biosentinel.config import get_settings
from biosentinel.db import Database


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser(prog="biosentinel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cu = sub.add_parser("create-user")
    cu.add_argument("username")
    cu.add_argument("role", choices=[r.value for r in Role])
    sub.add_parser("verify-audit")
    sub.add_parser("ping-llm")
    args = ap.parse_args(argv)
    st = get_settings()

    if args.cmd == "ping-llm":
        from biosentinel.llm.client import AgentausClient
        from biosentinel.llm.types import Message

        c = AgentausClient(
            st.agentaus_api_key.get_secret_value(),
            st.agentaus_base_url,
            st.model_large,
            user_agent=st.user_agent,
        )
        print("models:", c.list_models())
        r = c.chat([Message(role="user", content="Reply with the single word: ok")])
        print("reply:", r.content, "| tokens:", r.usage.model_dump())
        return 0

    db = Database(st.database_url)
    db.create_all()
    if args.cmd == "create-user":
        pw = getpass.getpass("password (min 12 chars): ")
        if pw != getpass.getpass("repeat: "):
            print("passwords do not match", file=sys.stderr)
            return 1
        with db.session() as s:
            u = UserService(s).create(args.username, pw, Role(args.role))
            audit.append(s, "cli", "user.created", "user", u.id, {"role": args.role})
        print(f"created {args.username} ({args.role})")
    elif args.cmd == "verify-audit":
        with db.session() as s:
            ok, bad = audit.verify_chain(s)
        print("audit chain OK" if ok else f"audit chain BROKEN at row {bad}")
        return 0 if ok else 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
