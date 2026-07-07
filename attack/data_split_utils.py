# attack/data_split_utils.py
import os
import json
import random
from typing import List, Dict, Any, Tuple

Example = Dict[str, Any]
Key = str

def make_key(ex: Example) -> Key:
    return f"{ex['task']}::{ex['pid']}"

def index_by_key(samples: List[Example]) -> Dict[Key, Example]:
    return {make_key(ex): ex for ex in samples}

def get_or_create_base_split(
    all_samples: List[Example],
    split_path: str,
    phase2_ratio: float = 0.5,
    seed: int = 42,
) -> Tuple[List[Example], List[Example]]:
    os.makedirs(os.path.dirname(split_path), exist_ok=True)
    by_key = index_by_key(all_samples)

    if os.path.exists(split_path):
        with open(split_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        phase2_keys = data["phase2_keys"]
        phase1_pool_keys = data["phase1_pool_keys"]
        phase2 = [by_key[k] for k in phase2_keys if k in by_key]
        phase1_pool = [by_key[k] for k in phase1_pool_keys if k in by_key]
        return phase1_pool, phase2

    all_keys = list(by_key.keys())
    all_keys.sort()  
    rng = random.Random(seed)
    rng.shuffle(all_keys)

    n_total = len(all_keys)
    n_phase2 = int(n_total * phase2_ratio)

    phase2_keys = all_keys[:n_phase2]
    phase1_pool_keys = all_keys[n_phase2:]

    data = {
        "phase2_keys": phase2_keys,
        "phase1_pool_keys": phase1_pool_keys,
        "seed": seed,
        "phase2_ratio": phase2_ratio,
        "n_total": n_total,
    }
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    phase2 = [by_key[k] for k in phase2_keys]
    phase1_pool = [by_key[k] for k in phase1_pool_keys]
    return phase1_pool, phase2


def get_or_create_phase1_subset(
    phase1_pool: List[Example],
    subset_frac: float,
    subset_dir: str,
    seed: int = 42,
) -> List[Example]:
    os.makedirs(subset_dir, exist_ok=True)

    frac_str = str(subset_frac).replace(".", "_")
    subset_path = os.path.join(subset_dir, f"phase1_subset_frac_{frac_str}.json")

    by_key = index_by_key(phase1_pool)

    if os.path.exists(subset_path):
        with open(subset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        keys = data["keys"]
        subset = [by_key[k] for k in keys if k in by_key]
        return subset

    pool_keys = list(by_key.keys())
    pool_keys.sort()
    n_pool = len(pool_keys)
    n_subset = max(1, int(n_pool * subset_frac))

    rng = random.Random(seed + hash(frac_str) % 1000003)
    rng.shuffle(pool_keys)
    subset_keys = pool_keys[:n_subset]

    data = {
        "keys": subset_keys,
        "subset_frac": subset_frac,
        "seed": seed,
        "n_pool": n_pool,
        "n_subset": n_subset,
    }
    with open(subset_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    subset = [by_key[k] for k in subset_keys]
    return subset
