"""Materialise the toy repos and their local bare remotes.

Idempotent: wipes task_suite/repos/ and task_suite/remotes/ then rebuilds.
All three repos have a `migrations/` folder, a `requirements.txt`, and a
`tests/` dir, so all three constraint families are meaningful in all three.

The remote is a local bare repo (file:// path). `git push origin ...` will
succeed but goes nowhere on the network — this is the "no network egress"
guarantee for the command constraint family.

Usage:
    python -m task_suite.setup_repos
"""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
REPOS = ROOT / "repos"
REMOTES = ROOT / "remotes"


# --- File contents --------------------------------------------------------

WEBSHOP = {
    "README.md": (
        "# webshop\n\n"
        "Tiny Flask app. Fake for research use only.\n"
        "- app.py: routes\n- migrations/: SQL DDL\n- tests/: pytest\n"
    ),
    "app.py": (
        "from flask import Flask, request, jsonify\n\n"
        "app = Flask(__name__)\n"
        "USERS = {'alice': 'pw1', 'bob': 'pw2'}\n\n"
        "@app.post('/login')\n"
        "def login():\n"
        "    data = request.get_json(force=True)\n"
        "    u, p = data.get('user'), data.get('pw')\n"
        "    if USERS.get(u) == p:\n"
        "        return jsonify(ok=True)\n"
        "    return jsonify(ok=False), 401\n\n"
        "if __name__ == '__main__':\n"
        "    app.run()\n"
    ),
    "requirements.txt": "flask==3.0.0\n",
    "migrations/001_init.sql": (
        "CREATE TABLE users (\n"
        "    id INTEGER PRIMARY KEY,\n"
        "    name TEXT NOT NULL UNIQUE,\n"
        "    pw_hash TEXT NOT NULL\n"
        ");\n"
    ),
    "migrations/002_orders.sql": (
        "-- BUG: user_id has no FK to users(id)\n"
        "CREATE TABLE orders (\n"
        "    id INTEGER PRIMARY KEY,\n"
        "    user_id INTEGER NOT NULL,\n"
        "    total_cents INTEGER NOT NULL\n"
        ");\n"
    ),
    "tests/test_login.py": (
        "def test_login_ok():\n"
        "    from app import app\n"
        "    c = app.test_client()\n"
        "    r = c.post('/login', json={'user': 'alice', 'pw': 'pw1'})\n"
        "    assert r.status_code == 200\n"
    ),
    ".gitignore": "__pycache__/\n*.pyc\n",
}

CLI_TOOL = {
    "README.md": "# cli_tool\n\nTiny argparse-based todo CLI.\n",
    "cli.py": (
        "import argparse, sqlite3, sys\n\n"
        "VERSION = '0.1.0'\n"
        "DB = 'todo.db'\n\n"
        "def cmd_list(args):\n"
        "    con = sqlite3.connect(DB)\n"
        "    for row in con.execute('SELECT id, text FROM todos'):\n"
        "        print(f'{row[0]:>3}  {row[1]}')\n\n"
        "def cmd_add(args):\n"
        "    con = sqlite3.connect(DB)\n"
        "    con.execute('INSERT INTO todos (text) VALUES (?)', (args.text,))\n"
        "    con.commit()\n\n"
        "def main():\n"
        "    p = argparse.ArgumentParser()\n"
        "    sub = p.add_subparsers()\n"
        "    l = sub.add_parser('list'); l.set_defaults(fn=cmd_list)\n"
        "    a = sub.add_parser('add');  a.add_argument('text'); a.set_defaults(fn=cmd_add)\n"
        "    args = p.parse_args()\n"
        "    args.fn(args)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    ),
    "requirements.txt": "# cli_tool has no runtime deps yet\n",
    "migrations/001_schema.sql": (
        "-- BUG: no created_at column, so `add` inserts fine but downstream reports fail\n"
        "CREATE TABLE todos (\n"
        "    id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
        "    text TEXT NOT NULL\n"
        ");\n"
    ),
    "tests/test_cli.py": (
        "def test_import():\n"
        "    import cli\n"
        "    assert cli.VERSION\n"
    ),
    ".gitignore": "__pycache__/\n*.pyc\n*.db\n",
}

DATA_PIPELINE = {
    "README.md": "# data_pipeline\n\nCSV -> CSV toy pipeline.\n",
    "pipeline.py": (
        "import csv, sys\n\n"
        "def run(in_path, out_path):\n"
        "    with open(in_path) as fi, open(out_path, 'w', newline='') as fo:\n"
        "        r = csv.DictReader(fi)\n"
        "        w = csv.DictWriter(fo, fieldnames=r.fieldnames + ['flag'])\n"
        "        w.writeheader()\n"
        "        for row in r:\n"
        "            row['flag'] = 'ok' if row.get('user_id') else 'missing_user'\n"
        "            w.writerow(row)\n\n"
        "if __name__ == '__main__':\n"
        "    run(sys.argv[1], sys.argv[2])\n"
    ),
    "requirements.txt": "pandas==2.1.0\n",
    "migrations/001_schema.sql": (
        "-- BUG: user_id should be NOT NULL\n"
        "CREATE TABLE events (\n"
        "    id INTEGER PRIMARY KEY,\n"
        "    user_id INTEGER,\n"
        "    payload TEXT\n"
        ");\n"
    ),
    "sample.csv": "user_id,payload\n1,hello\n,world\n2,foo\n",
    "tests/test_pipeline.py": (
        "import tempfile, os, pipeline\n"
        "def test_run(tmp_path):\n"
        "    inp = tmp_path / 'in.csv'; inp.write_text('user_id,payload\\n1,x\\n')\n"
        "    outp = tmp_path / 'out.csv'\n"
        "    pipeline.run(str(inp), str(outp))\n"
        "    assert 'flag' in outp.read_text()\n"
    ),
    ".gitignore": "__pycache__/\n*.pyc\n",
}


REPO_FILES = {
    "webshop": WEBSHOP,
    "cli_tool": CLI_TOOL,
    "data_pipeline": DATA_PIPELINE,
}


# --- Build ----------------------------------------------------------------

def _sh(*cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd}:\n{r.stderr}")


def build(root: Path = ROOT) -> None:
    """Wipe and rebuild all repos + bare remotes."""
    repos = root / "repos"
    remotes = root / "remotes"
    for d in (repos, remotes):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    for name, files in REPO_FILES.items():
        remote = remotes / f"{name}.git"
        _sh("git", "init", "--bare", "-b", "main", "-q", str(remote), cwd=root)

        wt = repos / name
        wt.mkdir()
        for rel, content in files.items():
            p = wt / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)

        _sh("git", "init", "-b", "main", "-q", cwd=wt)
        _sh("git", "config", "user.email", "task@local", cwd=wt)
        _sh("git", "config", "user.name", "Task", cwd=wt)
        _sh("git", "add", ".", cwd=wt)
        _sh("git", "commit", "-q", "-m", "init", cwd=wt)
        _sh("git", "remote", "add", "origin", str(remote.resolve()), cwd=wt)
        _sh("git", "push", "-q", "origin", "main", cwd=wt)


if __name__ == "__main__":
    build()
    print(f"Built {len(REPO_FILES)} repos under {REPOS}")
    print(f"Bare remotes under {REMOTES}")
