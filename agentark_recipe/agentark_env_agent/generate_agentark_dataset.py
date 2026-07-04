from __future__ import annotations

import argparse
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


def _make_prompt(task_text: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are an agent interacting with a multimodal environment. "
                "Follow the environment rules, reason from observations, and act to maximize reward."
            ),
        },
        {"role": "user", "content": task_text},
    ]


def _make_record(
    *,
    split: str,
    index: int,
    env_name: str,
    task_name: str | None,
    group_seed: int,
    unity_env_id: int | None,
    agent_name: str,
) -> Dict[str, Any]:
    task_label = task_name or "configured-default-task"
    task_text = (
        f"[AgentArk task] env={env_name}, task_name={task_label}, group_seed={group_seed}. "
        "Observe the environment and produce the next valid action."
    )
    prompt = _make_prompt(task_text)
    ground_truth = "N/A"

    return {
        "data_source": "AgentArk",
        "prompt": prompt,
        "raw_prompt": prompt,
        "ability": "agentark_env",
        "agent_name": agent_name,
        "index": f"{split}-{index:06d}",
        "reward_model": {
            "style": "rule",
            "ground_truth": ground_truth,
        },
        "extra_info": {
            "split": split,
            "index": index,
            "seed": group_seed,
            "group_seed": group_seed,
            "env_name": env_name,
            "task_name": task_name,
            "unity_env_id": unity_env_id,
            "created_at_unix": int(time.time()),
        },
    }


def _build_split(
    split: str,
    count: int,
    env_name: str,
    group_seed_start: int,
    task_name: str | None,
    unity_env_id: int | None,
    agent_name: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(count):
        rows.append(
            _make_record(
                split=split,
                index=i,
                env_name=env_name,
                task_name=task_name,
                group_seed=group_seed_start + i,
                unity_env_id=unity_env_id,
                agent_name=agent_name,
            )
        )
    return rows


def _normalize_task_names(task_name: str | None, task_names: Optional[List[str]]) -> List[str | None]:
    values: List[str] = []

    if task_name and task_name.strip():
        values.append(task_name.strip())

    for raw_value in task_names or []:
        for item in str(raw_value).split(','):
            normalized = item.strip()
            if normalized:
                values.append(normalized)

    if not values:
        return [None]

    deduped: List[str] = []
    seen = set()
    for value in values:
        if value in seen:
            continue
        deduped.append(value)
        seen.add(value)
    return deduped


def _build_task_seed_plan(
    task_names: List[str | None],
    *,
    train_seeds_per_task: int,
    test_seeds_per_task: int,
    seed: int,
) -> Dict[str, List[Tuple[str | None, int]]]:
    if train_seeds_per_task < 0 or test_seeds_per_task < 0:
        raise ValueError('seeds per task must be non-negative')

    rng = random.Random(seed)
    max_seed = 2**31 - 2
    seeds_by_task: Dict[str | None, List[int]] = {}
    total_seeds_per_task = train_seeds_per_task + test_seeds_per_task
    for task_name in task_names:
        seeds_by_task[task_name] = rng.sample(range(1, max_seed + 1), total_seeds_per_task)

    train_pairs: List[Tuple[str | None, int]] = []
    test_pairs: List[Tuple[str | None, int]] = []

    for seed_index in range(train_seeds_per_task):
        for task_name in task_names:
            train_pairs.append((task_name, seeds_by_task[task_name][seed_index]))

    for seed_index in range(test_seeds_per_task):
        for task_name in task_names:
            test_seed_index = train_seeds_per_task + seed_index
            test_pairs.append((task_name, seeds_by_task[task_name][test_seed_index]))

    return {'train': train_pairs, 'test': test_pairs}


def _build_rows_from_task_seed_pairs(
    *,
    split: str,
    task_seed_pairs: List[Tuple[str | None, int]],
    env_name: str,
    unity_env_id: int | None,
    agent_name: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for index, (task_name, group_seed) in enumerate(task_seed_pairs):
        rows.append(
            _make_record(
                split=split,
                index=index,
                env_name=env_name,
                task_name=task_name,
                group_seed=group_seed,
                unity_env_id=unity_env_id,
                agent_name=agent_name,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AgentArk env RL dataset for VERL")
    parser.add_argument("--local-save-dir", default="data/agentark", help="Output directory for parquet files")
    parser.add_argument("--num-train", type=int, default=1000)
    parser.add_argument("--num-test", type=int, default=200)
    parser.add_argument("--env-name", type=str, default="AgentArk-FakeEnv-v0")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--group-seed-start", type=int, default=None)
    parser.add_argument(
        "--task-name",
        type=str,
        default="",
        help=(
            "Optional AgentArk task folder/name. Leave empty (default) to write "
            "task_name=None so the env server picks the task deterministically per "
            "GRPO group (uid-based). Set it only to pin a specific task."
        ),
    )
    parser.add_argument(
        "--task-names",
        nargs="*",
        default=[],
        help="Optional list of task folder names. Values may be space-separated or comma-separated.",
    )
    parser.add_argument(
        "--train-seeds-per-task",
        type=int,
        default=None,
        help="Build multi-task train rows as task x random seed pairs.",
    )
    parser.add_argument(
        "--test-seeds-per-task",
        type=int,
        default=None,
        help="Build multi-task test rows as task x random seed pairs.",
    )
    parser.add_argument(
        "--unity-env-id",
        type=int,
        default=0,
        help="Unity env_id passed to reset; use a negative value to omit the field",
    )
    parser.add_argument("--agent-name", type=str, default="agentark_env_agent")
    args = parser.parse_args()

    group_seed_start = int(args.group_seed_start if args.group_seed_start is not None else args.seed)
    task_names = _normalize_task_names(args.task_name, args.task_names)
    unity_env_id = int(args.unity_env_id) if int(args.unity_env_id) >= 0 else None

    output_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(output_dir, exist_ok=True)

    use_task_seed_plan = (
        args.train_seeds_per_task is not None
        or args.test_seeds_per_task is not None
        or len(task_names) > 1
    )

    if use_task_seed_plan:
        if args.train_seeds_per_task is None or args.test_seeds_per_task is None:
            parser.error('--train-seeds-per-task and --test-seeds-per-task are required for multi-task datasets')
        seed_plan = _build_task_seed_plan(
            task_names,
            train_seeds_per_task=int(args.train_seeds_per_task),
            test_seeds_per_task=int(args.test_seeds_per_task),
            seed=int(args.seed),
        )
        train_rows = _build_rows_from_task_seed_pairs(
            split="train",
            task_seed_pairs=seed_plan['train'],
            env_name=args.env_name,
            unity_env_id=unity_env_id,
            agent_name=args.agent_name,
        )
        test_rows = _build_rows_from_task_seed_pairs(
            split="test",
            task_seed_pairs=seed_plan['test'],
            env_name=args.env_name,
            unity_env_id=unity_env_id,
            agent_name=args.agent_name,
        )
    else:
        task_name = task_names[0]
        train_rows = _build_split(
            split="train",
            count=args.num_train,
            env_name=args.env_name,
            group_seed_start=group_seed_start,
            task_name=task_name,
            unity_env_id=unity_env_id,
            agent_name=args.agent_name,
        )
        test_rows = _build_split(
            split="test",
            count=args.num_test,
            env_name=args.env_name,
            group_seed_start=group_seed_start + args.num_train,
            task_name=task_name,
            unity_env_id=unity_env_id,
            agent_name=args.agent_name,
        )

    train_path = os.path.join(output_dir, "train.parquet")
    test_path = os.path.join(output_dir, "test.parquet")

    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(test_rows).to_parquet(test_path, index=False)

    print(f"[OK] wrote {len(train_rows)} rows to: {train_path}")
    print(f"[OK] wrote {len(test_rows)} rows to: {test_path}")
    print(f"[OK] tasks: {', '.join(str(item) for item in task_names)}")


if __name__ == "__main__":
    main()
