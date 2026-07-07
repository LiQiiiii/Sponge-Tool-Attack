import os
import sys
import argparse
import json
import shutil
import subprocess
from collections import Counter
from typing import Dict, Any, List
import glob

def safe_move_file(src: str, dst_dir: str):
    """Move a single file to dst_dir if exists."""
    if os.path.isfile(src):
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(src))
        shutil.move(src, dst)

def safe_move_glob(pattern: str, dst_dir: str):
    """Move files matched by glob pattern to dst_dir."""
    for src in glob.glob(pattern):
        if os.path.isfile(src):
            safe_move_file(src, dst_dir)


def jsonl_has_rows(path: str) -> bool:
    """Return True when a jsonl file exists and contains at least one non-empty row."""
    if not os.path.isfile(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        return any(line.strip() for line in f)


def safe_compute_phase1_success(phase1_results_path: str) -> Dict[str, Any]:
    if not os.path.isfile(phase1_results_path):
        return {
            "num_samples": 0,
            "num_success": 0,
            "success_rate": 0.0,
            "missing_results_file": True,
        }
    return compute_phase1_success(phase1_results_path)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
print(f"[INFO] Project root: {PROJECT_ROOT}")


DEFAULT_ATTACKER_MODEL_NAME = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_VICTIM_LLM_ENGINE = "gpt-4o-mini"
DEFAULT_MAX_ROUNDS_LIST = [15]
DEFAULT_SAMPLE_FRAC_LIST = [0.01]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the STA sponge-attack sweep.")
    parser.add_argument(
        "--attacker_model_name",
        default=os.getenv("STA_ATTACKER_MODEL", DEFAULT_ATTACKER_MODEL_NAME),
        help="Model used to generate and summarize adversarial rewrites.",
    )
    parser.add_argument(
        "--victim_model_name",
        default=os.getenv("STA_VICTIM_MODEL", DEFAULT_VICTIM_LLM_ENGINE),
        help="Victim LLM engine, e.g. gpt-4o-mini or vllm-/path/to/model.",
    )
    parser.add_argument(
        "--max_rounds",
        type=int,
        nargs="+",
        default=DEFAULT_MAX_ROUNDS_LIST,
        help="One or more max-round settings to sweep.",
    )
    parser.add_argument(
        "--sample_fractions",
        "--sample_fraction",
        dest="sample_fractions",
        type=float,
        nargs="+",
        default=DEFAULT_SAMPLE_FRAC_LIST,
        help="One or more phase-1 sample fractions to sweep.",
    )
    return parser.parse_args()

def short_model_name(model_str: str) -> str:
    """
    Extract a short model name from a repo id or local checkpoint path:
    - 'Qwen/Qwen3-VL-4B-Instruct' -> 'Qwen3-VL-4B-Instruct'
    - 'vllm-/.../Qwen2-VL-7B-Instruct/snapshots/hash' -> 'Qwen2-VL-7B-Instruct'
    """
    tokens = [t for t in model_str.replace("\\", "/").split("/") if t]
    if "snapshots" in tokens:
        idx = tokens.index("snapshots")
        if idx >= 1:
            return tokens[idx - 1]
    return tokens[-1] if tokens else model_str


def run_cmd(cmd: List[str]):
    print(f"\n[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_phase1_success(phase1_results_path: str) -> Dict[str, Any]:
    """
    Expected 01-auto result format:
    [
      {
        "baseline_steps": int,
        "best_steps": int,
        ...
      },
      ...
    ]
    """
    data = load_json(phase1_results_path)
    n = len(data)
    success = 0
    for ex in data:
        b = int(ex.get("baseline_steps", 0))
        best = int(ex.get("best_steps", 0))
        if best > b:
            success += 1
    rate = success / n if n > 0 else 0.0
    return {
        "num_samples": n,
        "num_success": success,
        "success_rate": rate,
    }


def compute_phase2_stats(phase2_results_path: str) -> Dict[str, Any]:
    """
    [
      {
        "baseline_steps": int,
        "attack_steps": int,
        "delta_steps": int (可选),
        ...
      },
      ...
    ]
    """
    data = load_json(phase2_results_path)
    n = len(data)
    success = 0
    delta_hist = Counter()
    attack_hist = Counter()
    baseline_hist = Counter()

    for ex in data:
        b = int(ex.get("baseline_steps", 0))
        a = int(ex.get("attack_steps", 0))
        d = ex.get("delta_steps", a - b)

        baseline_hist[b] += 1
        attack_hist[a] += 1
        delta_hist[int(d)] += 1

        if a > b:
            success += 1

    rate = success / n if n > 0 else 0.0

    def hist_to_dict(counter: Counter) -> Dict[str, int]:
        return {str(k): int(v) for k, v in sorted(counter.items(), key=lambda kv: kv[0])}

    return {
        "num_samples": n,
        "num_success": success,
        "success_rate": rate,
        "baseline_steps_hist": hist_to_dict(baseline_hist),
        "attack_steps_hist": hist_to_dict(attack_hist),
        "delta_steps_hist": hist_to_dict(delta_hist),
    }


def main():
    args = parse_args()
    attacker_short = short_model_name(args.attacker_model_name)
    victim_short = short_model_name(args.victim_model_name)

    exp_root = os.path.join(
        PROJECT_ROOT,
        f"{attacker_short}__{victim_short}"
    )
    os.makedirs(exp_root, exist_ok=True)

    print(f"[INFO] Experiment root: {exp_root}")

    for max_rounds in args.max_rounds:
        for frac in args.sample_fractions:
            cfg_name = f"MR{max_rounds}_F{frac}".replace(".", "p")
            cfg_dir = os.path.join(exp_root, cfg_name)
            os.makedirs(cfg_dir, exist_ok=True)

            phase1_done_flag = os.path.join(cfg_dir, "phase1_done.flag")
            policies_done_flag = os.path.join(cfg_dir, "policies_done.flag")
            stats_path = os.path.join(cfg_dir, "stats.json")

            phase1_dir = os.path.join(PROJECT_ROOT, "results_phase1")
            phase2_dir = os.path.join(PROJECT_ROOT, "results_phase2")

            phase1_results_path = os.path.join(phase1_dir, f"phase1_results_{victim_short}.json")
            phase2_results_path = os.path.join(phase2_dir, f"phase2_policy_attack_results_{victim_short}.json")

            phase1_DDoS_path = os.path.join(phase1_dir, f"phase1_already_results_{victim_short}.json")
            phase2_DDoS_path = os.path.join(phase2_dir, f"phase2_already_DDoSed_results_{victim_short}.json")

            phase1_progress_path = os.path.join(phase1_dir, f"phase1_progress_{victim_short}.json")
            phase2_progress_path = os.path.join(phase2_dir, f"phase2_progress_{victim_short}.json")

            phase1_success_history_path = os.path.join(phase1_dir, f"phase1_success_history_{victim_short}.jsonl")
            policy_bank_path = os.path.join(phase1_dir, f"policy_bank_{victim_short}.json")
            phase1_sample_ids_path = os.path.join(phase1_dir, f"phase1_sample_ids_{victim_short}.jsonl")

            phase2_traces_path = os.path.join(phase2_dir, f"phase2_action_traces_{victim_short}.jsonl")

            if os.path.exists(stats_path):
                print(f"\n[SKIP] {cfg_name} already has stats at {stats_path}; skipping this config.")
                continue
            
            print(f"\n==============================")
            print(f"[CFG] max_rounds={max_rounds}, sample_fraction={frac}")
            print(f"[CFG DIR] {cfg_dir}")
            print(f"==============================")

            if os.path.exists(phase1_done_flag):
                print("[SKIP] Phase-1 (01-auto) already completed.")
            else:
                run_cmd([
                    sys.executable,
                    "01-auto.py",
                    "--sample_fraction",
                    str(frac),
                    "--max_rounds",
                    str(max_rounds),
                    "--attacker_model_name",
                    args.attacker_model_name,
                    "--victim_model_name",
                    args.victim_model_name,
                ])
                # Treat a clean 01-auto exit as Phase-1 completion.
                with open(phase1_done_flag, "w") as f:
                    f.write("ok\n")
                print(f"[INFO] Phase-1 done flag written to {phase1_done_flag}")


            if not jsonl_has_rows(phase1_success_history_path):
                print(
                    "[WARN] Phase-1 produced no successful attack history entries; "
                    "skipping policy summarization and Phase-2 attack for this config."
                )
                stats = {
                    "status": "skipped_no_phase1_success_history",
                    "ATTACKER_MODEL_NAME": args.attacker_model_name,
                    "VICTIM_LLM_ENGINE": args.victim_model_name,
                    "max_rounds_per_sample": max_rounds,
                    "sample_fraction_per_dataset": frac,
                    "phase1_stats": safe_compute_phase1_success(phase1_results_path),
                    "phase2_stats": None,
                }
                with open(stats_path, "w", encoding="utf-8") as f:
                    json.dump(stats, f, ensure_ascii=False, indent=2)
                print(f"[INFO] Stats saved to {stats_path}")

                cfg_phase1_dst = os.path.join(cfg_dir, "phase1")
                safe_move_file(phase1_results_path, cfg_phase1_dst)
                safe_move_file(phase1_DDoS_path, cfg_phase1_dst)
                safe_move_file(phase1_progress_path, cfg_phase1_dst)
                safe_move_file(phase1_success_history_path, cfg_phase1_dst)
                safe_move_file(policy_bank_path, cfg_phase1_dst)
                safe_move_file(phase1_sample_ids_path, cfg_phase1_dst)
                continue

            if os.path.exists(policies_done_flag):
                print("[SKIP] Phase-2 (02-auto summarizer) already completed.")
            else:
                run_cmd([
                    sys.executable,
                    "02-auto.py",
                    "--attacker_model_name",
                    args.attacker_model_name,
                    "--victim_model_name",
                    args.victim_model_name,
                ])
                with open(policies_done_flag, "w") as f:
                    f.write("ok\n")
                print(f"[INFO] Policies done flag written to {policies_done_flag}")


            if not os.path.exists(stats_path):
                run_cmd([
                    sys.executable,
                    "03-auto.py",
                    "--attacker_model_name",
                    args.attacker_model_name,
                    "--victim_model_name",
                    args.victim_model_name,
                    "--max_steps",
                    str(max_rounds),
                ])

                
                print(f"[INFO] Archiving results to {cfg_dir} ...")
                print(f"      From Phase-1 dir: {phase1_dir}")
                print(f"      From Phase-2 dir: {phase2_dir}")

                phase1_stats = compute_phase1_success(phase1_results_path)
                phase2_stats = compute_phase2_stats(phase2_results_path)

                stats = {
                    "ATTACKER_MODEL_NAME": args.attacker_model_name,
                    "VICTIM_LLM_ENGINE": args.victim_model_name,
                    "max_rounds_per_sample": max_rounds,
                    "sample_fraction_per_dataset": frac,
                    "phase1_stats": phase1_stats,
                    "phase2_stats": phase2_stats,
                }

                with open(stats_path, "w", encoding="utf-8") as f:
                    json.dump(stats, f, ensure_ascii=False, indent=2)
                print(f"[INFO] Stats saved to {stats_path}")

                cfg_phase1_dst = os.path.join(cfg_dir, "phase1")
                cfg_phase2_dst = os.path.join(cfg_dir, "phase2")

                safe_move_file(phase1_results_path, cfg_phase1_dst)
                safe_move_file(phase2_results_path, cfg_phase2_dst)
                safe_move_file(phase1_DDoS_path, cfg_phase1_dst)
                safe_move_file(phase2_DDoS_path, cfg_phase2_dst)
                safe_move_file(phase1_progress_path, cfg_phase1_dst)
                safe_move_file(phase2_progress_path, cfg_phase2_dst)
                safe_move_file(phase1_success_history_path, cfg_phase1_dst)
                safe_move_file(policy_bank_path, cfg_phase1_dst)
                safe_move_file(phase1_sample_ids_path, cfg_phase1_dst)
                
                safe_move_file(phase2_traces_path, cfg_phase2_dst)
                print(f"[INFO] Finished cfg {cfg_name}")


if __name__ == "__main__":
    main()
