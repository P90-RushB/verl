"""Minimal HTTP client for the AgentArk env server.

The env server runs in a separate Python 3.10 process (it depends on
``mlagents_envs`` and the Unity runtime). The verl training environment must NOT
import the ``agent_ark`` package, so this client is fully self-contained and only
depends on ``requests``. It mirrors the env server HTTP API
(``/v1/envs/acquire_start``, ``/v1/envs/{id}/step``, ``/v1/envs/{id}/release``).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__file__)

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


def _base64_png_to_pil(data: str):
    if Image is None:
        return data
    raw = base64.b64decode(data)
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


def decode_obs(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Decode png-base64 ``vis`` frames back into PIL images.

    Observations using the OpenAI ``messages`` schema pass through untouched;
    only the legacy ``vis`` frame layout is decoded.
    """
    if not isinstance(obs, dict) or obs.get("vis_format") != "png_base64":
        return obs

    decoded = dict(obs)
    vis = decoded.get("vis")
    if not isinstance(vis, list):
        return decoded

    out_vis = []
    for cam_frames in vis:
        if not isinstance(cam_frames, list):
            out_vis.append([])
            continue
        frame_list = []
        for frame_b64 in cam_frames:
            frame_list.append(_base64_png_to_pil(frame_b64) if isinstance(frame_b64, str) else frame_b64)
        out_vis.append(frame_list)
    decoded["vis"] = out_vis
    return decoded


class AgentArkEnvClient:
    """Thin async wrapper over the AgentArk env server HTTP API.

    Resilience:
    - per-call HTTP timeout (``timeout``),
    - bounded retries with backoff for transient failures (timeouts, connection
      errors, and 5xx responses). Deterministic 4xx client errors are not retried.
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 1200.0,
        *,
        max_retries: int = 2,
        retry_backoff_s: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = float(retry_backoff_s)
        self._session = requests.Session()

    def _url(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return self.base_url + path

    @staticmethod
    def _raise_for_status_with_detail(resp: requests.Response):
        try:
            resp.raise_for_status()
            return
        except requests.HTTPError as e:
            try:
                detail = json.dumps(resp.json(), ensure_ascii=False)
            except Exception:
                detail = resp.text
            raise requests.HTTPError(f"{e}. response_body={detail}", response=resp, request=resp.request)

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
            return True
        if isinstance(exc, requests.HTTPError):
            resp = getattr(exc, "response", None)
            status = getattr(resp, "status_code", None)
            return status is not None and 500 <= int(status) < 600
        return False

    def _post(self, path: str, payload: Dict[str, Any], *, timeout: Optional[float] = None) -> Dict[str, Any]:
        eff_timeout = self.timeout if timeout is None else timeout
        attempt = 0
        while True:
            try:
                resp = self._session.post(self._url(path), json=payload, timeout=eff_timeout)
                self._raise_for_status_with_detail(resp)
                return resp.json()
            except Exception as exc:
                if attempt < self.max_retries and self._is_retryable(exc):
                    wait = self.retry_backoff_s * (2**attempt)
                    logger.warning(
                        "env client %s failed (%s); retry %d/%d after %.1fs",
                        path,
                        type(exc).__name__,
                        attempt + 1,
                        self.max_retries,
                        wait,
                    )
                    time.sleep(wait)
                    attempt += 1
                    continue
                raise

    async def aacquire_start_env(
        self,
        cfg: Dict[str, Any],
        env_id: Optional[str] = None,
        *,
        task_name: Optional[str] = None,
        group_seed: Optional[int] = None,
        unity_env_id: Optional[int] = None,
        uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = await asyncio.to_thread(
            self._post,
            "/v1/envs/acquire_start",
            {
                "cfg": cfg,
                "env_id": env_id,
                "task_name": task_name,
                "group_seed": group_seed,
                "unity_env_id": unity_env_id,
                "uid": uid,
            },
        )
        if isinstance(payload.get("obs"), dict):
            payload["obs"] = decode_obs(payload["obs"])
        return payload

    async def astep_env(
        self,
        env_id: str,
        action: Optional[str],
        assistant: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = await asyncio.to_thread(
            self._post,
            f"/v1/envs/{env_id}/step",
            {"action": action, "assistant": assistant},
        )
        if isinstance(payload.get("obs"), dict):
            payload["obs"] = decode_obs(payload["obs"])
        return payload

    async def arelease_env(self, env_id: str) -> Dict[str, Any]:
        return await asyncio.to_thread(self._post, f"/v1/envs/{env_id}/release", {})

    def close(self):
        self._session.close()
