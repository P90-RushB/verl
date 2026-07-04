import copy

import torch

from verl.utils.dataset.rl_dataset import RLHFDataset


class CustomAgentArkEnvDataset(RLHFDataset):
    """Dataset for AgentArk env-backed GRPO training.

    The prompt is text-only; observations (including images) are produced by the
    AgentArk env server at rollout time. Each row carries the env reset keys
    (``task_name`` / ``group_seed`` / ``unity_env_id``) inside ``extra_info`` so the
    agent loop can acquire and reset the matching env.
    """

    def __getitem__(self, item):
        row_dict: dict = copy.deepcopy(self.dataframe[item])

        messages = self._build_messages(row_dict, key=self.prompt_key)
        row_dict["raw_prompt"] = messages
        row_dict["agent_name"] = "agentark_env_agent"
        row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        row_dict.pop(self.image_key, None)
        row_dict.pop(self.video_key, None)
        row_dict.pop(self.audio_key, None)

        if "extra_info" not in row_dict or row_dict["extra_info"] is None:
            row_dict["extra_info"] = {}
        row_dict["index"] = row_dict["extra_info"].get("index", 0)
        return row_dict
