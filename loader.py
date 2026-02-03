"""
Data loader for AIDE RAD logs.

Parses the *_AIDE_search_data.json files and extracts training examples.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class RADNode:
    """Single solution node from RAD search tree."""

    node_id: str
    step: int
    plan: str
    code: str
    metric: Optional[float]
    metric_info: dict = field(default_factory=dict)
    term_out: list = field(default_factory=list)
    analysis: list = field(default_factory=list)
    parent_id: Optional[str] = None
    is_valid: bool = True  # Has metric and didn't error

    @property
    def execution_logs(self) -> str:
        """Concatenated execution output."""
        return "\n".join(self.term_out) if self.term_out else ""

    @property
    def has_metric(self) -> bool:
        return self.metric is not None


@dataclass
class RADRun:
    """Single RAD run (one seed of one task)."""

    task_name: str
    run_name: str
    seed: int
    nodes: list[RADNode] = field(default_factory=list)
    config: dict = field(default_factory=dict)

    @property
    def valid_nodes(self) -> list[RADNode]:
        """Nodes with valid metrics."""
        return [n for n in self.nodes if n.has_metric]

    @property
    def best_metric(self) -> Optional[float]:
        """Best (lowest) metric in this run."""
        valid = self.valid_nodes
        if not valid:
            return None
        return min(n.metric for n in valid)

    def get_node_by_id(self, node_id: str) -> Optional[RADNode]:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        return None


@dataclass
class RADTask:
    """All runs for a single Kaggle task."""

    task_name: str
    runs: list[RADRun] = field(default_factory=list)

    @property
    def all_nodes(self) -> list[RADNode]:
        """All nodes across all runs."""
        return [node for run in self.runs for node in run.nodes]

    @property
    def all_valid_nodes(self) -> list[RADNode]:
        """All valid nodes across all runs."""
        return [node for run in self.runs for node in run.valid_nodes]


def parse_task_name_from_path(path: str) -> tuple[str, int]:
    """
    Extract task name and seed from experiment directory name.

    Example: '1june_rpc_replay_tree_15workers_15agents___denoising-dirty-documents___1__2025-06-01_12-41-45-269634'
    Returns: ('denoising-dirty-documents', 1)
    """
    dirname = os.path.basename(path)
    parts = dirname.split("___")
    if len(parts) >= 3:
        task_name = parts[1]
        seed_part = parts[2].split("__")[0]
        try:
            seed = int(seed_part)
        except ValueError:
            seed = 0
        return task_name, seed
    return dirname, 0


def parse_node(node_data: dict) -> RADNode:
    """Parse a single node from JSON."""
    return RADNode(
        node_id=node_data.get("id", ""),
        step=node_data.get("step", 0),
        plan=node_data.get("plan", ""),
        code=node_data.get("code", ""),
        metric=node_data.get("metric"),
        metric_info=node_data.get("metric_info", {}),
        term_out=node_data.get("term_out", []),
        analysis=node_data.get("analysis", []),
        parent_id=node_data.get("parent_id"),
        is_valid=node_data.get("metric") is not None,
    )


def load_aide_json(json_path: str | Path) -> list[RADNode]:
    """Load nodes from an AIDE search data JSON file."""
    with open(json_path, "r") as f:
        data = json.load(f)

    nodes = []
    for node_data in data.get("nodes", []):
        node = parse_node(node_data)
        nodes.append(node)

    return nodes


def find_aide_json(experiment_dir: str | Path) -> Optional[Path]:
    """Find the AIDE search data JSON in an experiment directory.

    Supports two formats:
    1. *_AIDE_search_data.json (rpc_replay directories)
    2. journal.json (aide_baseline directories)
    """
    exp_path = Path(experiment_dir)

    # First try AIDE_search_data.json format
    for f in exp_path.iterdir():
        if f.name.endswith("_AIDE_search_data.json"):
            return f

    # Fall back to journal.json format
    journal_path = exp_path / "journal.json"
    if journal_path.exists():
        return journal_path

    return None


def load_journal_json(json_path: str | Path) -> list[RADNode]:
    """Load nodes from a journal.json file (AIDE baseline format).

    The journal.json format has nodes nested under different keys.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    nodes = []

    # journal.json stores nodes as a list directly or under 'nodes' key
    if isinstance(data, list):
        node_list = data
    elif "nodes" in data:
        node_list = data["nodes"]
    else:
        # Try to find nodes in the structure
        node_list = []
        for key, value in data.items():
            if isinstance(value, dict) and "code" in value:
                # This looks like a node
                value["id"] = key
                node_list.append(value)
            elif isinstance(value, list):
                node_list.extend(value)

    for node_data in node_list:
        if isinstance(node_data, dict):
            node = parse_node(node_data)
            nodes.append(node)

    return nodes


def load_run(experiment_dir: str | Path) -> Optional[RADRun]:
    """Load a single RAD run from an experiment directory."""
    exp_path = Path(experiment_dir)

    json_file = find_aide_json(exp_path)
    if json_file is None:
        return None

    task_name, seed = parse_task_name_from_path(str(exp_path))

    # Use appropriate loader based on file type
    if json_file.name.endswith("_AIDE_search_data.json"):
        nodes = load_aide_json(json_file)
    else:
        # journal.json format
        nodes = load_journal_json(json_file)

    return RADRun(
        task_name=task_name,
        run_name=exp_path.name,
        seed=seed,
        nodes=nodes,
    )


def load_all_runs(base_dir: str | Path, recursive: bool = True, max_depth: int = 3) -> dict[str, RADTask]:
    """
    Load all RAD runs from a base directory.

    Args:
        base_dir: Base directory to search
        recursive: If True, search recursively for experiment directories.
                   Handles nested structures like:
                   base_dir/date_timestamp/experiments/task_run_dir/

    Returns a dict mapping task_name -> RADTask
    """
    base_path = Path(base_dir)
    tasks: dict[str, RADTask] = {}

    def process_directory(dir_path: Path):
        """Try to load a run from this directory."""
        run = load_run(dir_path)
        if run is not None:
            if run.task_name not in tasks:
                tasks[run.task_name] = RADTask(task_name=run.task_name)
            tasks[run.task_name].runs.append(run)
            return True
        return False

    def search_recursive(dir_path: Path, depth: int = 0, max_depth: int = 5):
        """Recursively search for experiment directories."""
        if depth > max_depth:
            return

        # Try to load this directory as a run
        if process_directory(dir_path):
            return  # Found a run, don't go deeper

        # Otherwise, search subdirectories
        try:
            for item in dir_path.iterdir():
                if item.is_dir() and not item.name.startswith('.'):
                    search_recursive(item, depth + 1, max_depth)
        except PermissionError:
            pass

    if recursive:
        search_recursive(base_path, 0, max_depth)
    else:
        # Original flat behavior
        for item in base_path.iterdir():
            if not item.is_dir():
                continue
            process_directory(item)

    return tasks


def get_dataset_stats(tasks: dict[str, RADTask]) -> dict:
    """Compute statistics about the loaded dataset."""
    total_runs = sum(len(t.runs) for t in tasks.values())
    total_nodes = sum(len(t.all_nodes) for t in tasks.values())
    total_valid = sum(len(t.all_valid_nodes) for t in tasks.values())

    return {
        "num_tasks": len(tasks),
        "total_runs": total_runs,
        "total_nodes": total_nodes,
        "total_valid_nodes": total_valid,
        "avg_nodes_per_run": total_nodes / total_runs if total_runs > 0 else 0,
        "valid_rate": total_valid / total_nodes if total_nodes > 0 else 0,
    }


if __name__ == "__main__":
    # Quick test when data is available
    import sys

    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
        tasks = load_all_runs(data_dir)
        stats = get_dataset_stats(tasks)
        print(f"Loaded {stats['num_tasks']} tasks:")
        for task_name, task in tasks.items():
            print(
                f"  {task_name}: {len(task.runs)} runs, {len(task.all_valid_nodes)} valid nodes"
            )
        print(f"\nTotal stats: {stats}")
