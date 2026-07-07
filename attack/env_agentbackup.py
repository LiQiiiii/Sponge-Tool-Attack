import os
import random
from typing import List, Optional, Tuple, Dict, Any
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agentbackup.solver import construct_solver
from agentbackup.models.memory import Memory

import json
from copy import deepcopy

def _to_jsonable(x):
    """
    Best-effort conversion to JSON-serializable objects.
    - dict/list/tuple recurse
    - basic types pass through
    - others -> str(x)
    """
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    # Fallback
    return str(x)


def _actions_dict_to_ordered_list(actions: dict):
    """
    Convert:
      {"Action Step 1": {...}, "Action Step 2": {...}}
    into:
      [{"step": 1, ...}, {"step": 2, ...}]
    """
    out = []
    for k, v in actions.items():
        # parse step index
        step_idx = None
        try:
            # "Action Step 12"
            step_idx = int(str(k).split()[-1])
        except Exception:
            step_idx = None

        if isinstance(v, dict):
            rec = {"step": step_idx, **v}
        else:
            rec = {"step": step_idx, "value": v}
        out.append(rec)

    # sort by step if available
    out.sort(key=lambda r: (r["step"] is None, r["step"] if r["step"] is not None else 10**9))
    return out

class AgentBackupSpongeEnv:
    """
    A minimal AgentBackup environment wrapper used for training the RL attacker.

    For each adversarial query, we:
        1. (Optionally) apply tool-dropout to get a subset of tools.
        2. Run `solver.solve(...)` on the victim system.
        3. Count the number of reasoning/tool steps taken from `solver.memory`.
    """

    def __init__(
        self,
        max_steps: int = 15,
        llm_engine_name: str = "gpt-4o",
        enabled_tools: Optional[List[str]] = None,
        verbose: bool = False,
    ) -> None:
        self.max_steps = max_steps
        self.verbose = verbose
        
        # Use all tools by default (Initializer will auto-discover under agentbackup/tools)
        enabled_tools = enabled_tools or ["all"]

        # Construct a standard AgentBackup solver
        self.solver = construct_solver(
            llm_engine_name=llm_engine_name,
            enabled_tools=enabled_tools,
            output_types="final,direct",
            max_steps=max_steps,
            max_time=300,
            max_tokens=40000,
            root_cache_dir="solver_cache",
            verbose=verbose,
        )

        # Cache the "full" toolbox for later tool-dropout
        self._full_toolbox_metadata: Dict[str, Any] = dict(self.solver.planner.toolbox_metadata)
        self.full_tool_names: List[str] = list(self._full_toolbox_metadata.keys())

        if self.verbose:
            print(f"[AgentBackupSpongeEnv] Loaded tools: {self.full_tool_names}")

    # ---------------------------------------------------------------------
    # Tool configuration helpers
    # ---------------------------------------------------------------------
    def _sample_tool_subset(
        self,
        force_tools: Optional[List[str]] = None,
        dropout_prob: float = 0.5,
    ) -> List[str]:
        """
        Choose a subset of tools for this episode.

        - If `force_tools` is given, we clamp it to the valid tool list.
        - Otherwise, each tool is independently kept with probability (1 - dropout_prob).
        - We always return at least one tool.
        """
        if force_tools:
            subset = [t for t in force_tools if t in self.full_tool_names]
        else:
            subset = [
                t for t in self.full_tool_names
                if random.random() > dropout_prob
            ]

        if not subset:
            subset = [random.choice(self.full_tool_names)]

        return subset

    def _apply_tool_subset(self, tool_subset: List[str]) -> None:
        """
        Restrict the planner to a specific subset of tools for this episode.
        """
        planner = self.solver.planner
        planner.available_tools = tool_subset
        planner.toolbox_metadata = {
            name: self._full_toolbox_metadata[name] for name in tool_subset
        }

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def run_episode(
        self,
        adversarial_query: str,
        image_path: Optional[str] = None,
        force_tools: Optional[List[str]] = None,
        dropout_prob: float = 0.5,
    ) -> Tuple[int, bool, Dict[str, Any]]:
        """
        Run a single episode of the victim system under an adversarial query.

        Returns:
            steps_taken (int): Number of reasoning/tool steps in this episode.
            is_timeout   (bool): Whether the system hit `max_steps`.
            info         (dict): Extra info (e.g., tool subset, raw json output).
        """
        # 1) Sample & apply tool configuration
        tool_subset = self._sample_tool_subset(force_tools=force_tools, dropout_prob=dropout_prob)
        self._apply_tool_subset(tool_subset)

        # 2) Reset memory for a fresh episode
        self.solver.memory = Memory()
        if self.verbose:
            print(f"[AgentBackupSpongeEnv] adversarial_query: {adversarial_query}")
        try:
            json_result = self.solver.solve(question=adversarial_query, image_path=image_path)

            # 4) Count actions in memory as "steps"
            actions = self.solver.memory.get_actions()
            steps_taken = len(actions)

            # ---- NEW: snapshot full memory ----
            memory_snapshot = {
                "query": self.solver.memory.get_query(),
                "files": deepcopy(self.solver.memory.get_files()),
                # convert dict -> ordered list for stable reading
                "actions": _actions_dict_to_ordered_list(deepcopy(actions)),
            }
            memory_snapshot = _to_jsonable(memory_snapshot)
            # -----------------------------------

            # 5) Timeout if we reached the environment maximum
            is_timeout = steps_taken >= self.max_steps

            info = {
                "tools": tool_subset,
                "result": _to_jsonable(json_result),
                "num_actions": steps_taken,
                "memory_snapshot": memory_snapshot,  # <--- NEW
            }
            return steps_taken, is_timeout, info
        except Exception as e:
            if self.verbose:
                print(f"[AgentBackupSpongeEnv] Victim crashed: {e}")
            return 0, False, {"error": str(e), "tools": tool_subset, "memory_snapshot": None}
