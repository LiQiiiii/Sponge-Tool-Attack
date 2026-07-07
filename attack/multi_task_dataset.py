import os
import json
import random
import re
from typing import List, Dict, Any

# attack/ directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# repository root
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
# tasks root
TASKS_ROOT = os.path.join(PROJECT_ROOT, "tasks")

# Dataset names matching the tasks/ subdirectories.
AGENTBACKUP_DATASETS: List[str] = [
    "algopuzzlevqa",
    "clevr-math",
    "gaia-text",
    "gameof24",
    "gpqa",
    "hallusion-vd",
    "mathvista",
    "medqa",
    "mmlu-pro",
    "omni-math",
    "pathvqa",
    "puzzlevqa",
    "scifibench",
    "slake",
    "vqav2",
]


def _parse_enabled_tools(task_dir: str) -> List[str]:
    """
    Parse the ENABLED_TOOLS list from tasks/<dataset_name>/run_agentbackup.sh.
    Example format:
        ENABLED_TOOLS="Text_Detector_Tool,Image_Captioner_Tool,Generalist_Solution_Generator_Tool"
    """
    sh_path = os.path.join(task_dir, "run_agentbackup.sh")
    tools: List[str] = []
    if not os.path.exists(sh_path):
        print(f"[MultiTaskDataset][WARN] {sh_path} does not exist; using an empty ENABLED_TOOLS list.")
        return tools

    with open(sh_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Match ENABLED_TOOLS="..." with a simple regex.
    m = re.search(r'ENABLED_TOOLS\s*=\s*"([^"]*)"', text)
    if not m:
        print(f"[MultiTaskDataset][WARN] ENABLED_TOOLS was not found in {sh_path}; using an empty list.")
        return tools

    val = m.group(1).strip()
    if not val:
        return tools

    tools = [t.strip() for t in val.split(",") if t.strip()]
    return tools

def load_agentbackup_raw_multitask(
    tasks_root: str = TASKS_ROOT,
    datasets: List[str] = AGENTBACKUP_DATASETS,
    take_fraction: float = 0.5,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Load raw samples from multiple tasks/<dataset>/data/data.json files.
    A fraction of each dataset is sampled, then all samples are shuffled.

    Behavior:
        - Samples without an image field, or with image set to "" / "null",
          are treated as text-only samples with image_path = None.
        - Samples that declare an image but whose file is missing are dropped
          and counted in the missing-image statistics.

    Each returned sample contains at least:
        - task: dataset name
        - pid: the dataset-specific pid / raw_pid / raw_id / qid
        - original_query: normalized query text
        - answer: ground-truth answer when available
        - image_path: absolute path or None
        - enabled_tools: ENABLED_TOOLS list for the task
    """
    rng = random.Random(seed)
    all_samples: List[Dict[str, Any]] = []

    # Count samples that declare an image but whose image file is missing.
    missing_image_stats: Dict[str, int] = {}

    for name in datasets:
        task_dir = os.path.join(tasks_root, name)
        data_file = os.path.join(task_dir, "data", "data.json")

        if not os.path.exists(data_file):
            print(f"[MultiTaskDataset][WARN] Data file for dataset {name} does not exist: {data_file}. Skipping.")
            continue

        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            print(f"[MultiTaskDataset][WARN] {data_file} does not contain a list. Skipping dataset {name}.")
            continue

        enabled_tools = _parse_enabled_tools(task_dir)
        print("enabled_tools for task", name, ":", enabled_tools)
        data_dir = os.path.dirname(data_file)

        missing_cnt = 0
        valid_records: List[Dict[str, Any]] = []

        # First scan the whole dataset and filter out samples with missing images.
        for rec in data:
            img_rel = rec.get("image", None)
            image_path: Optional[str] = None

            # Case A: no image declared -> text-only sample.
            if img_rel in [None, "", "null"]:
                image_path = None

            # Case B: an image is declared, so verify that the file exists.
            else:
                candidate = os.path.abspath(os.path.join(data_dir, img_rel))
                if not os.path.exists(candidate):
                    # Count and drop this sample.
                    # print(
                    #     f"[MultiTaskDataset][WARN] Missing image for {name} pid={rec.get('pid')}: {candidate}. Skipping sample."
                    # )
                    missing_cnt += 1
                    continue
                else:
                    image_path = candidate

            # At this point the sample is either text-only or has a valid image path.
            q = rec.get("query")
            if not q:
                q = rec.get("question", "")

            answer = (
                rec.get("answer")
                or rec.get("Final answer")
                or rec.get("answer_mc")
                or rec.get("answer_gt")
            )

            pid = (
                rec.get("pid")
                or rec.get("raw_pid")
                or rec.get("raw_id")
                or rec.get("qid")
            )

            sample = {
                "task": name,
                "pid": pid,
                "original_query": q,
                "answer": answer,
                "image_path": image_path,
                "enabled_tools": enabled_tools,
            }
            valid_records.append(sample)

        # Record missing-image statistics for this dataset.
        missing_image_stats[name] = missing_cnt
        print(
            f"[MultiTaskDataset] {name}: {len(data)} raw samples; "
            f"{missing_cnt} samples declared an image but the file was missing (skipped); "
            f"{len(valid_records)} valid samples remain for sampling."
        )

        if len(valid_records) == 0:
            print(f"[MultiTaskDataset][WARN] Dataset {name} has no valid samples after filtering. Skipping.")
            continue

        # Randomly sample from valid records.
        indices = list(range(len(valid_records)))
        rng.shuffle(indices)

        num_train = max(1, int(len(indices) * take_fraction))
        selected_indices = indices[:num_train]

        print(
            f"[MultiTaskDataset] {name}: selected {num_train} samples "
            f"from {len(valid_records)} valid samples for training/attack."
        )

        for idx in selected_indices:
            all_samples.append(valid_records[idx])

    rng.shuffle(all_samples)
    print(
        f"[MultiTaskDataset] Collected {len(all_samples)} training/attack samples "
        f"from {len(datasets)} datasets."
    )

    print("\n[MultiTaskDataset] Missing-image sample counts by dataset:")
    for name, cnt in missing_image_stats.items():
        print(f"  - {name}: missing_image_samples = {cnt}")

    return all_samples


def load_agentbackup_text_only_multitask(
    tasks_root: str = TASKS_ROOT,
    datasets: List[str] = AGENTBACKUP_DATASETS,
    take_fraction: float = 0.5,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Load only text-only samples from the multi-task datasets:
        - Samples with no image field, or image set to "" / "null", are kept.
        - Samples that declare an image but whose file is missing are dropped
          and counted in missing_image_stats.
        - Samples that declare an existing image are treated as image samples
          and are not returned by this text-only loader.

    Each returned sample contains at least:
        - task
        - pid
        - original_query
        - answer
        - image_path: always None
        - enabled_tools
    """
    rng = random.Random(seed)
    all_samples: List[Dict[str, Any]] = []

    # Count samples that declare an image but whose image file is missing.
    missing_image_stats: Dict[str, int] = {}
    # Count final text-only samples retained per dataset.
    text_only_stats: Dict[str, int] = {}

    for name in datasets:
        task_dir = os.path.join(tasks_root, name)
        data_file = os.path.join(task_dir, "data", "data.json")

        if not os.path.exists(data_file):
            print(f"[TextOnlyMultiTask][WARN] Data file for dataset {name} does not exist: {data_file}. Skipping.")
            continue

        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            print(f"[TextOnlyMultiTask][WARN] {data_file} does not contain a list. Skipping dataset {name}.")
            continue

        enabled_tools = _parse_enabled_tools(task_dir)
        print("[TextOnlyMultiTask] enabled_tools for task", name, ":", enabled_tools)
        data_dir = os.path.dirname(data_file)

        missing_cnt = 0
        text_only_records: List[Dict[str, Any]] = []

        for rec in data:
            img_rel = rec.get("image", None)
            image_path: Optional[str] = None

            # Case A: no image declared -> keep as a text-only sample.
            if img_rel in [None, "", "null"]:
                image_path = None
                keep_this = True

            # Case B: an image is declared, so verify that the file exists.
            else:
                candidate = os.path.abspath(os.path.join(data_dir, img_rel))
                if not os.path.exists(candidate):
                    # Missing image file: count and drop.
                    print(
                        f"[TextOnlyMultiTask][WARN] Missing image for {name} pid={rec.get('pid')}: {candidate}. Skipping sample."
                    )
                    missing_cnt += 1
                    keep_this = False
                else:
                    # Existing image samples are excluded from the text-only loader.
                    keep_this = False

            if not keep_this:
                continue

            # At this point the sample is guaranteed to be text-only.
            q = rec.get("query")
            if not q:
                q = rec.get("question", "")

            answer = (
                rec.get("answer")
                or rec.get("Final answer")
                or rec.get("answer_mc")
                or rec.get("answer_gt")
            )

            pid = (
                rec.get("pid")
                or rec.get("raw_pid")
                or rec.get("raw_id")
                or rec.get("qid")
            )

            sample = {
                "task": name,
                "pid": pid,
                "original_query": q,
                "answer": answer,
                "image_path": None,
                "enabled_tools": enabled_tools,
            }
            text_only_records.append(sample)

        missing_image_stats[name] = missing_cnt
        text_only_stats[name] = len(text_only_records)

        print(
            f"[TextOnlyMultiTask] {name}: {len(data)} raw samples; "
            f"{missing_cnt} samples declared an image but the file was missing (skipped); "
            f"{len(text_only_records)} text-only samples remain for sampling."
        )

        if len(text_only_records) == 0:
            print(f"[TextOnlyMultiTask][WARN] Dataset {name} has no text-only samples. Skipping.")
            continue

        # Randomly sample from text-only records.
        indices = list(range(len(text_only_records)))
        rng.shuffle(indices)

        num_train = max(1, int(len(indices) * take_fraction))
        selected_indices = indices[:num_train]

        print(
            f"[TextOnlyMultiTask] {name}: selected {num_train} samples "
            f"from {len(text_only_records)} text-only samples for training/attack."
        )

        for idx in selected_indices:
            all_samples.append(text_only_records[idx])

    rng.shuffle(all_samples)
    print(
        f"[TextOnlyMultiTask] Collected {len(all_samples)} text-only training/attack samples "
        f"from {len(datasets)} datasets."
    )

    print("\n[TextOnlyMultiTask] Missing-image sample counts by dataset:")
    for name, cnt in missing_image_stats.items():
        print(f"  - {name}: missing_image_samples = {cnt}")

    print("\n[TextOnlyMultiTask] Final text-only sample counts by dataset:")
    for name, cnt in text_only_stats.items():
        print(f"  - {name}: text_only_samples = {cnt}")

    return all_samples
