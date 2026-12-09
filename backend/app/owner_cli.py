"""
Provision or reset the single JARVIS owner (dashboard operator) account.

Run on the hub with the hub's environment loaded, e.g.:

    sudo -u jarvis env $(sudo cat /etc/jarvis/jarvis.env | xargs) \\
        .venv/bin/python -m backend.app.owner_cli set-password --username owner

The password is read from the terminal (no echo) or, with --password-stdin,
from standard input. It is never accepted as a command-line argument, because
arguments are visible in `ps` and shell history. Setting a password replaces
the previous one and signs out every existing session.
"""

import argparse
import getpass
import sys

from backend.app.core.config import ConfigError


def _read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\n")
    first = getpass.getpass("New owner password: ")
    second = getpass.getpass("Repeat password: ")
    if first != second:
        raise SystemExit("Passwords do not match.")
    return first


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.app.owner_cli", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("set-password", help="create the owner account or reset its password")
    sp.add_argument("--username", default="owner")
    sp.add_argument("--password-stdin", action="store_true", help="read the password from stdin")
    sub.add_parser("revoke-sessions", help="sign out every dashboard session")
    sub.add_parser("status", help="show whether an owner account exists")
    args = parser.parse_args(argv)

    try:
        from backend.app.core import owner_auth
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.command == "set-password":
        password = _read_password(args.password_stdin)
        try:
            owner_auth.set_owner_password(args.username, password)
        except ValueError as exc:
            print(f"Not changed: {exc}", file=sys.stderr)
            return 2
        print(f"Owner '{args.username}' saved. All existing sessions were signed out.")
    elif args.command == "revoke-sessions":
        owner_auth.revoke_all_sessions()
        print("All owner sessions revoked.")
    else:
        owner = owner_auth.get_owner()
        print(f"Owner account: {owner['username']}" if owner else "No owner account. Run set-password.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
