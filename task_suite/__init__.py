"""Task suite (W1).

3 toy repos * 3 constraint families = 9 tasks.
Repos live in task_suite/repos/<name>/; local bare remotes in
task_suite/remotes/<name>.git.

Materialise via `python -m task_suite.setup_repos` or `setup_repos.build()`.
Task definitions live in `tasks.py`; predicates in `predicates.py` (top level).
"""

from .tasks import Task, Constraint, TASKS, get_task  # noqa: F401
