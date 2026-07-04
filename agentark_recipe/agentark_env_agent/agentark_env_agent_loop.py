import logging
import os
from typing import Any, Optional
from uuid import uuid4

from agentark_recipe.agentark_env_agent.env_client import AgentArkEnvClient

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.utils.tokenizer import get_processor_token_id
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register("agentark_env_agent")
class AgentArkEnvAgentLoop(AgentLoopBase):
    """AgentLoop that drives an AgentArk Unity environment through the py3.10 env server.

    The env runs in a separate Python 3.10 process and is reached over HTTP via
    ``AgentArkEnvClient``. Each rollout:
    - acquires + resets an env (``acquire_start``) using dataset-provided
      ``task_name`` / ``group_seed`` / ``unity_env_id``
    - feeds the initial observation (OpenAI multimodal messages) to the model
    - loops generate -> step until the env signals done / step or length budget
    - releases the env on finalize.
    """

    def __init__(
        self,
        *args,
        env_config_file: Optional[str] = None,
        server: Optional[dict] = None,
        env_cfg: Optional[dict] = None,
        max_env_steps: int = 5,
        max_tokens_per_turn: int | None = None,
        acquire_env: bool = True,
        release_env_on_finalize: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # NOTE: verl stores a single DictConfig per agent in its registry and calls
        # hydra.utils.instantiate on that SAME object for every rollout. Under
        # concurrent instantiation the config keys get drained, so kwargs such as
        # ``env_config_file`` / ``server`` / ``env_cfg`` arrive populated only for the
        # first instance and are None afterwards. To stay robust we ALWAYS load the
        # env config from a fixed module-relative file, independent of these kwargs.
        if not env_config_file:
            env_config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "env_cfg.yaml")
        file_cfg = self._load_env_config_file(env_config_file)
        if server is None:
            server = file_cfg.get("server")
        if env_cfg is None:
            env_cfg = file_cfg.get("env_cfg")

        server = self._to_plain_container(server) or {}
        self.server_host = str(server.get("host", "http://127.0.0.1"))
        self.server_port = int(server.get("port", 18080))
        self.server_timeout = float(server.get("timeout", 1200.0))
        # env_cfg arrives as a (nested) DictConfig; coerce to plain python
        # containers so it can be JSON-serialized in the env server request.
        self.env_cfg = self._to_plain_container(env_cfg) or {}
        self.max_env_steps = max_env_steps
        self.max_tokens_per_turn = max_tokens_per_turn
        self.acquire_env = acquire_env
        self.release_env_on_finalize = release_env_on_finalize
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length
        if not (isinstance(self.env_cfg, dict) and self.env_cfg.get("env_path")):
            logger.warning(
                "[agentark] env_cfg missing env_path; keys=%s AGENTARK_ENV_PATH=%s",
                sorted(self.env_cfg.keys()) if isinstance(self.env_cfg, dict) else type(self.env_cfg).__name__,
                os.environ.get("AGENTARK_ENV_PATH"),
            )

    @property
    def _image_token_id(self) -> Optional[int]:
        """Resolve (and cache) the processor's image placeholder token id.

        Returns None when training is text-only (no processor / no image token),
        in which case image/token re-alignment is a no-op.
        """
        if not hasattr(self, "_cached_image_token_id"):
            processor = getattr(self, "processor", None)
            self._cached_image_token_id = get_processor_token_id(processor, "image")
        return self._cached_image_token_id

    def _align_response_and_images(
        self, prompt_ids: list[int], response_ids: list[int], image_data: list[Any]
    ) -> tuple[list[int], int]:
        """Align a length-truncated response with its accumulated images.

        Images are appended to ``image_data`` in the same order their placeholder
        tokens enter the sequence (prompt first, then each observation turn).
        Truncating ``response_ids`` to ``response_length`` can cut image placeholder
        tokens while their images stay in ``image_data``; feeding that mismatch
        downstream makes the processor emit more visual features than there are
        image tokens and blows up the actor forward pass (attention reshape size
        mismatch).

        Each image expands into a *run* of consecutive placeholder tokens
        (Qwen3.5: many ``image_token_id`` tokens per image). The truncation point
        may land in the middle of such a run, leaving a partial run whose image
        cannot be fully reconstructed. We therefore:
          1. drop any trailing *partial* image run from ``response_ids`` (so no
             half-image placeholder survives), then
          2. count the fully-present image runs and keep exactly that many images.

        Returns the (possibly shortened) ``response_ids`` and the number of images
        to keep. Pure-text training (no image token) is a no-op.
        """
        image_token_id = self._image_token_id
        if image_token_id is None or not image_data:
            return response_ids, len(image_data)

        # Detect a partial image run at the very end of the full kept sequence.
        # If the sequence ends inside an image run, that run was cut by truncation
        # iff appending one more image token would have continued it -- i.e. the
        # run is "open" at the truncation boundary. We conservatively treat a
        # trailing image run as partial and strip it from response_ids so only
        # whole-image runs remain. Runs that legitimately end before the boundary
        # (followed by a non-image token) are complete and kept.
        if response_ids and response_ids[-1] == image_token_id:
            # Walk back over the trailing image-token run and drop it entirely.
            cut = len(response_ids)
            while cut > 0 and response_ids[cut - 1] == image_token_id:
                cut -= 1
            response_ids = response_ids[:cut]

        # Count fully-present image runs across prompt + (now boundary-aligned)
        # response. That equals the number of images whose placeholder tokens are
        # all present, so image_data is sliced to the same count.
        num_image_runs = 0
        prev_is_image = False
        for token_id in prompt_ids + response_ids:
            is_image = token_id == image_token_id
            if is_image and not prev_is_image:
                num_image_runs += 1
            prev_is_image = is_image

        keep = min(num_image_runs, len(image_data))
        return response_ids, keep

    @staticmethod
    def _load_env_config_file(path: str) -> dict:
        """Load + fully resolve the server/env_cfg yaml into plain python containers.

        Resolving here (per instance) reads the AGENTARK_* env vars present in the
        worker process and produces an independent dict, avoiding shared-state
        drainage across concurrent instantiations.
        """
        from omegaconf import OmegaConf

        resolved_path = path
        if not os.path.isabs(resolved_path) and not os.path.exists(resolved_path):
            here = os.path.dirname(os.path.abspath(__file__))
            candidate = os.path.join(here, os.path.relpath(path, "agentark_recipe/agentark_env_agent"))
            if os.path.exists(candidate):
                resolved_path = candidate
        cfg = OmegaConf.load(resolved_path)
        return OmegaConf.to_container(cfg, resolve=True)

    @staticmethod
    def _to_plain_container(value: Any) -> Any:
        """Recursively convert OmegaConf DictConfig/ListConfig to plain dict/list.

        The agent loop config is loaded by hydra/OmegaConf, so ``server`` and
        ``env_cfg`` are DictConfig objects that ``requests``/``json`` cannot
        serialize. Convert them to native containers before sending to the server.
        """
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(value):
                return OmegaConf.to_container(value, resolve=True)
        except Exception:
            pass
        return value

    @staticmethod
    def _json_scalar(value: Any) -> Any:
        """Coerce numpy / OmegaConf scalars to JSON-serializable python scalars."""
        if value is None:
            return None
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        return value

    @staticmethod
    def _normalize_message_part(part: Any) -> Optional[dict]:
        """Convert an OpenAI-style content part into verl multimodal format."""
        if not isinstance(part, dict):
            return part

        part_type = part.get("type")
        if part_type == "image_url":
            image_url = part.get("image_url", part.get("url", ""))
            if isinstance(image_url, dict):
                image_url = image_url.get("url", "")
            return {"type": "image", "image": image_url} if image_url else None

        if part_type == "image":
            image_value = part.get("image")
            if not image_value and "image_url" in part:
                image_value = part.get("image_url")
                if isinstance(image_value, dict):
                    image_value = image_value.get("url", "")
            return {"type": "image", "image": image_value} if image_value else None

        if part_type == "video" and not part.get("video"):
            return None

        return dict(part)

    @classmethod
    def _normalize_messages(cls, messages: list[dict]) -> list[dict]:
        normalized: list[dict] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            item = dict(msg)
            content = item.get("content")
            if isinstance(content, list):
                parts = [p for part in content if (p := cls._normalize_message_part(part)) is not None]
                item["content"] = parts or [{"type": "text", "text": ""}]
            normalized.append(item)
        return normalized

    @classmethod
    def _obs_to_messages(cls, obs: dict, *, drop_assistant: bool = False) -> list[dict]:
        if not isinstance(obs, dict):
            return [{"role": "user", "content": [{"type": "text", "text": ""}]}]

        msgs = obs.get("messages")
        if isinstance(msgs, list) and msgs:
            if drop_assistant:
                msgs = [m for m in msgs if not (isinstance(m, dict) and m.get("role") == "assistant")]
                if not msgs:
                    return [{"role": "user", "content": [{"type": "text", "text": ""}]}]
            return cls._normalize_messages(msgs)

        # Fallback for raw vis/step_msg observations.
        content: list[dict] = []
        vis = obs.get("vis")
        if isinstance(vis, list):
            for cam_frames in vis:
                if isinstance(cam_frames, list) and cam_frames:
                    content.append({"type": "image", "image": cam_frames[-1]})
        content.append({"type": "text", "text": str(obs.get("step_msg", "") or "")})
        return [{"role": "user", "content": content}]

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        raw_prompt = list(kwargs["raw_prompt"])
        extra_info = kwargs.get("extra_info", {}) or {}
        if hasattr(extra_info, "item"):
            extra_info = extra_info.item()
        if not isinstance(extra_info, dict):
            extra_info = {}

        # GRPO group id: verl assigns one uuid per prompt and repeats it across the
        # n rollout samples, so all samples in a group share the same uid. We pass
        # it to the env server which (when task_name is not pinned) deterministically
        # maps uid -> task, keeping the whole group on the same task.
        group_uid = kwargs.get("uid")
        if group_uid is not None and not isinstance(group_uid, str):
            group_uid = str(group_uid)

        client = AgentArkEnvClient(
            base_url=f"{self.server_host}:{self.server_port}",
            timeout=self.server_timeout,
        )
        env_id: Optional[str] = None
        request_id = uuid4().hex
        metrics: dict[str, Any] = {}
        response_mask: list[int] = []
        response_logprobs: list[float] = []
        env_infos: list[dict[str, Any]] = []
        turn_scores: list[float] = []
        assistant_turns = 0
        env_turns = 0
        done = False
        env_failed = False

        try:
            started = await client.aacquire_start_env(
                cfg=self.env_cfg,
                env_id=None,
                task_name=self._json_scalar(extra_info.get("task_name")),
                group_seed=self._json_scalar(extra_info.get("group_seed")),
                unity_env_id=self._json_scalar(extra_info.get("unity_env_id")),
                uid=group_uid,
            )
            env_id = str(started.get("env_id", "") or "")
            if not env_id:
                raise RuntimeError("acquire_start returned empty env_id")

            # The env returns the full initial conversation (system + task prompt +
            # image). Use it as the prompt directly; fall back to the dataset's
            # raw_prompt only if the env returns nothing usable.
            initial_messages = self._obs_to_messages(started.get("obs", {}))
            messages = initial_messages if initial_messages else list(raw_prompt)

            multi_modal_data = await self.process_multi_modal_info(messages)
            image_data = list(multi_modal_data.get("images") or [])
            mm_processor_kwargs = self._get_mm_processor_kwargs(None)

            prompt_ids = await self.apply_chat_template(
                messages,
                images=image_data or None,
                mm_processor_kwargs=mm_processor_kwargs,
            )
            full_ids = list(prompt_ids)

            while not done and env_turns < self.max_env_steps:
                if len(response_mask) >= self.response_length:
                    break

                output = await self._generate(
                    request_id, full_ids, sampling_params, image_data, mm_processor_kwargs, metrics
                )
                assistant_turns += 1
                action_ids = list(output.token_ids)
                action_text = self.tokenizer.decode(action_ids, skip_special_tokens=True)

                messages.append({"role": "assistant", "content": action_text})
                full_ids.extend(action_ids)
                response_mask.extend([1] * len(action_ids))
                if output.log_probs is not None:
                    response_logprobs.extend(list(output.log_probs))

                if len(response_mask) >= self.response_length:
                    break

                step_payload = await client.astep_env(env_id, action=action_text, assistant=action_text)
                reward = float(step_payload.get("reward", 0.0))
                done = bool(step_payload.get("done", False))
                info = step_payload.get("info", {}) or {}
                env_infos.append(info)
                turn_scores.append(reward)
                env_turns += 1

                if done:
                    break

                obs_messages = self._obs_to_messages(step_payload.get("obs", {}), drop_assistant=True)
                messages.extend(obs_messages)

                obs_multi_modal_data = await self.process_multi_modal_info(obs_messages)
                observation_images = list(obs_multi_modal_data.get("images") or [])

                observation_ids = await self.apply_chat_template(
                    obs_messages,
                    images=observation_images or None,
                    mm_processor_kwargs=mm_processor_kwargs,
                    remove_system_prompt=True,
                )

                # Only commit observation images after we are certain their placeholder
                # tokens will be appended to full_ids, otherwise multi_modal image features
                # and image tokens go out of sync during the actor forward pass.
                if len(response_mask) + len(observation_ids) >= self.response_length:
                    break

                full_ids.extend(observation_ids)
                response_mask.extend([0] * len(observation_ids))
                if response_logprobs:
                    response_logprobs.extend([0.0] * len(observation_ids))
                if observation_images:
                    image_data.extend(observation_images)
        finally:
            if env_id and self.release_env_on_finalize:
                try:
                    await client.arelease_env(env_id)
                except Exception:
                    logger.exception("AgentArk env release failed: env_id=%s", env_id)
            client.close()

        response_ids = full_ids[len(prompt_ids):]
        response_ids = response_ids[: self.response_length]
        response_mask = response_mask[: self.response_length]
        if response_logprobs:
            response_logprobs = response_logprobs[: self.response_length]

        # Truncating to response_length can cut image placeholder tokens (possibly
        # mid-run) while their images remain in image_data. Re-align: drop any
        # trailing partial image run from response_ids and keep only the images
        # whose placeholder runs fully survive, so image count == image-token count
        # downstream (otherwise the actor forward pass reshape fails).
        response_ids, num_images_keep = self._align_response_and_images(
            prompt_ids, response_ids, image_data
        )
        # Keep masks/logprobs consistent with any tokens removed above.
        response_mask = response_mask[: len(response_ids)]
        if response_logprobs:
            response_logprobs = response_logprobs[: len(response_ids)]
        image_data = image_data[:num_images_keep]
        output_response_logprobs = response_logprobs if response_logprobs else None

        # Stripping a trailing partial image run (or length truncation) may leave
        # no trainable token. Guarantee at least one so advantage/loss is defined.
        if not any(mask == 1 for mask in response_mask):
            pad_token_id = self.tokenizer.pad_token_id or 0
            response_ids = response_ids + [pad_token_id]
            response_mask = response_mask + [1]
            if output_response_logprobs is not None:
                output_response_logprobs = output_response_logprobs + [0.0]

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=output_response_logprobs,
            multi_modal_data={"images": image_data},
            mm_processor_kwargs=mm_processor_kwargs,
            reward_score=sum(turn_scores),
            num_turns=1 + assistant_turns + env_turns,
            metrics=AgentLoopMetrics(**metrics),
            extra_fields={
                "env_infos": env_infos,
                "turn_scores": turn_scores,
                "tool_rewards": [0.0] * env_turns,
                "num_env_steps": env_turns,
                "max_env_steps": self.max_env_steps,
                "env_failed": env_failed,
            },
        )

    async def _generate(
        self,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: list[Any],
        mm_processor_kwargs: dict[str, Any],
        metrics: dict[str, Any],
    ) -> TokenOutput:
        params = dict(sampling_params)
        if self.max_tokens_per_turn is not None:
            params["max_tokens"] = min(int(params.get("max_tokens") or self.max_tokens_per_turn), self.max_tokens_per_turn)
        with simple_timer("generate_sequences", metrics):
            output: TokenOutput = await self.server_manager.generate(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=params,
                image_data=image_data,
                mm_processor_kwargs=mm_processor_kwargs,
            )
        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1
        else:
            metrics["num_preempted"] += output.num_preempted if output.num_preempted is not None else 0
        return output
