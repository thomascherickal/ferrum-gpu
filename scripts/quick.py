"""The fast loop for iterating: formatting, the rules, and the tests of only the crates you changed.

Not a substitute for scripts/gate.sh, which must still pass before every commit (AGENTS.md rule 19).
A changed file counts for the workspace crate whose directory holds it; changes outside any crate (docs,
scripts) run the rules only. Dependents of a changed crate are left to the gate.
"""
import os
import sys

import runner

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def changed_files():
    """Paths with changes against HEAD (staged, unstaged) plus untracked files."""
    tracked = runner.captured(["git", "diff", "--name-only", "HEAD"]).splitlines()
    untracked = runner.captured(["git", "ls-files", "--others", "--exclude-standard"]).splitlines()
    return sorted(set(tracked + untracked))


def crates(paths, is_crate):
    """The crate directories among the first path components of `paths`, in order, once each."""
    found = []
    for path in paths:
        top = path.split("/", 1)[0]
        if "/" in path and top not in found and is_crate(top):
            found.append(top)
    return found


def has_manifest(name):
    return os.path.isfile(os.path.join(ROOT, name, "Cargo.toml")) and name != "ferrum_gpu_studio"


def commands(packages):
    """What to run, in order: the checks first, then one nextest run over the changed packages."""
    checks = [["cargo", "fmt", "--all", "--", "--check"], [PY, "scripts/rules_check.py"]]
    if not packages:
        return checks
    return checks + [["cargo", "nextest", "run", "--no-fail-fast", *[a for p in packages for a in ("-p", p)]]]


def main():
    packages = crates(changed_files(), has_manifest)
    print("changed crates:", ", ".join(packages) or "none (rules only)")
    for cmd in commands(packages):
        print("+", " ".join(cmd), flush=True)
        if runner.run(cmd) != 0:
            return 1
    print("quick check passed; the gate still runs before a commit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
