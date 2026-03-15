import copy
from typing import Any, Iterable

import cv2
import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces

from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from stable_baselines3.common.type_aliases import DictReplayBufferSamples
from stable_baselines3.common.vec_env import VecNormalize


class CompressedImagesHerReplayBuffer(HerReplayBuffer):
    """
    HER buffer с отдельным хранением сжатых изображений.

    Что делает:
    - не аллоцирует raw image arrays внутри DictReplayBuffer
    - хранит image-ключи отдельно в сжатом виде (PNG/JPG)
    - при sample() декодирует их обратно и подмешивает в батч

    Ожидается, что image keys имеют CHW layout и dtype uint8.
    """

    VERSION = 1

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        env,
        device: th.device | str = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        n_sampled_goal: int = 4,
        goal_selection_strategy: str = "future",
        copy_info_dict: bool = False,
        image_keys: Iterable[str] = (
            "camera_top",
            "camera_top_prev",
            "camera_side",
            "camera_side_prev",
        ),
        codec: str = "png",          # "png" or "jpg"
        jpeg_quality: int = 90,
    ):
        assert isinstance(observation_space, spaces.Dict), "Expected Dict observation space"
        self.full_observation_space = observation_space

        self.image_keys = tuple(image_keys)
        self.codec = codec.lower()
        if self.codec not in ("png", "jpg", "jpeg"):
            raise ValueError(f"Unsupported codec={codec!r}, use 'png' or 'jpg'")
        self.jpeg_quality = int(jpeg_quality)

        for key in self.image_keys:
            if key not in observation_space.spaces:
                raise KeyError(f"Image key {key!r} is not present in observation_space")
            shape = observation_space.spaces[key].shape
            dtype = observation_space.spaces[key].dtype
            if len(shape) != 3:
                raise ValueError(f"{key}: expected CHW image, got shape={shape}")
            if dtype != np.uint8:
                raise ValueError(f"{key}: expected uint8 image dtype, got {dtype}")

        self.image_shapes = {k: tuple(observation_space.spaces[k].shape) for k in self.image_keys}
        self.image_dtypes = {k: observation_space.spaces[k].dtype for k in self.image_keys}

        # ВАЖНО:
        # передаём в родительский Dict/HER buffer observation space БЕЗ image keys,
        # чтобы raw image arrays не аллоцировались в self.observations/self.next_observations
        reduced_spaces = {
            k: v for k, v in observation_space.spaces.items()
            if k not in self.image_keys
        }
        reduced_observation_space = spaces.Dict(reduced_spaces)

        super().__init__(
            buffer_size=buffer_size,
            observation_space=reduced_observation_space,
            action_space=action_space,
            env=env,
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            handle_timeout_termination=handle_timeout_termination,
            n_sampled_goal=n_sampled_goal,
            goal_selection_strategy=goal_selection_strategy,
            copy_info_dict=copy_info_dict,
        )

        # Отдельное хранилище сжатых кадров: [buffer_pos, env_idx] -> bytes
        self.compressed_obs: dict[str, np.ndarray] = {
            k: np.empty((self.buffer_size, self.n_envs), dtype=object) for k in self.image_keys
        }
        self.compressed_next_obs: dict[str, np.ndarray] = {
            k: np.empty((self.buffer_size, self.n_envs), dtype=object) for k in self.image_keys
        }
        for k in self.image_keys:
            self.compressed_obs[k][:] = None
            self.compressed_next_obs[k][:] = None

    # ------------------------------------------------------------------
    # Pickle / save / load
    # ------------------------------------------------------------------
    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["_compressed_images_rb_version"] = self.VERSION
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        version = state.pop("_compressed_images_rb_version", 0)
        super().__setstate__(state)

        if version == 0:
            # На случай старых pickle без version field
            if not hasattr(self, "compressed_obs") or not hasattr(self, "compressed_next_obs"):
                raise RuntimeError(
                    "Loaded replay buffer does not contain compressed image storages."
                )

        # Немного защит от кривой загрузки
        if not hasattr(self, "full_observation_space"):
            self.full_observation_space = self.observation_space

    # ------------------------------------------------------------------
    # Encode / decode helpers
    # ------------------------------------------------------------------
    def _encode_image(self, img_chw: np.ndarray) -> bytes:
        if img_chw.ndim != 3:
            raise ValueError(f"Expected CHW image, got shape={img_chw.shape}")

        c, h, w = img_chw.shape
        if c == 1:
            img_to_encode = img_chw[0]  # HW
        else:
            img_to_encode = np.transpose(img_chw, (1, 2, 0))  # HWC

        if self.codec == "png":
            ok, encoded = cv2.imencode(".png", img_to_encode)
        else:
            ok, encoded = cv2.imencode(
                ".jpg",
                img_to_encode,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)],
            )

        if not ok:
            raise RuntimeError("cv2.imencode() failed")

        return encoded.tobytes()

    def _decode_image(self, blob: bytes, key: str) -> np.ndarray:
        arr = np.frombuffer(blob, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise RuntimeError(f"cv2.imdecode() failed for key={key!r}")

        expected_shape = self.image_shapes[key]
        expected_dtype = self.image_dtypes[key]
        c, h, w = expected_shape

        if c == 1:
            if decoded.ndim != 2:
                raise RuntimeError(f"{key}: expected grayscale decode, got shape={decoded.shape}")
            decoded = decoded[None, :, :]
        else:
            if decoded.ndim != 3:
                raise RuntimeError(f"{key}: expected color decode, got shape={decoded.shape}")
            decoded = np.transpose(decoded, (2, 0, 1))

        if decoded.shape != expected_shape:
            raise RuntimeError(
                f"{key}: decoded shape mismatch, got {decoded.shape}, expected {expected_shape}"
            )

        return decoded.astype(expected_dtype, copy=False)

    def _ensure_batched_image(self, x: np.ndarray, key: str) -> np.ndarray:
        """Приводит image observation к shape [n_envs, C, H, W]."""
        expected = self.image_shapes[key]
        if x.shape == expected:
            if self.n_envs != 1:
                raise RuntimeError(
                    f"{key}: got single image shape {x.shape} but n_envs={self.n_envs}"
                )
            return x[None, ...]

        expected_batched = (self.n_envs, *expected)
        if x.shape != expected_batched:
            raise RuntimeError(
                f"{key}: expected shape {expected_batched}, got {x.shape}"
            )
        return x

    def _strip_image_keys(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        # self.observation_space уже reduced (без image keys)
        out = {}
        for key in self.observation_space.spaces.keys():
            out[key] = np.array(obs[key], copy=True)
        return out

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------
    def add(
        self,
        obs: dict[str, np.ndarray],
        next_obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        # Сначала сохраняем image keys отдельно в сжатом виде
        for key in self.image_keys:
            obs_imgs = self._ensure_batched_image(np.asarray(obs[key]), key)
            next_obs_imgs = self._ensure_batched_image(np.asarray(next_obs[key]), key)

            for env_idx in range(self.n_envs):
                self.compressed_obs[key][self.pos, env_idx] = self._encode_image(obs_imgs[env_idx])
                self.compressed_next_obs[key][self.pos, env_idx] = self._encode_image(next_obs_imgs[env_idx])

        # В основной storage идут только не-image keys
        obs_reduced = self._strip_image_keys(obs)
        next_obs_reduced = self._strip_image_keys(next_obs)

        super().add(
            obs=obs_reduced,
            next_obs=next_obs_reduced,
            action=action,
            reward=reward,
            done=done,
            infos=infos,
        )

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    def _decode_batch(
        self,
        storage: dict[str, np.ndarray],
        key: str,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
    ) -> th.Tensor:
        out = np.empty((len(batch_indices), *self.image_shapes[key]), dtype=self.image_dtypes[key])

        for i, (buf_idx, env_idx) in enumerate(zip(batch_indices.tolist(), env_indices.tolist())):
            blob = storage[key][buf_idx, env_idx]
            if blob is None:
                raise RuntimeError(
                    f"Missing compressed image for key={key!r}, idx=({buf_idx}, {env_idx})"
                )
            out[i] = self._decode_image(blob, key)

        return self.to_torch(out)

    def _inject_images(
        self,
        data: DictReplayBufferSamples,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
    ) -> DictReplayBufferSamples:
        observations = dict(data.observations)
        next_observations = dict(data.next_observations)

        for key in self.image_keys:
            observations[key] = self._decode_batch(
                self.compressed_obs, key, batch_indices, env_indices
            )
            next_observations[key] = self._decode_batch(
                self.compressed_next_obs, key, batch_indices, env_indices
            )

        return DictReplayBufferSamples(
            observations=observations,
            actions=data.actions,
            next_observations=next_observations,
            dones=data.dones,
            rewards=data.rewards,
        )

    def _get_real_samples(
        self,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
        env: VecNormalize | None = None,
    ) -> DictReplayBufferSamples:
        data = super()._get_real_samples(batch_indices, env_indices, env)
        return self._inject_images(data, batch_indices, env_indices)

    def _get_virtual_samples(
        self,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
        env: VecNormalize | None = None,
    ) -> DictReplayBufferSamples:
        data = super()._get_virtual_samples(batch_indices, env_indices, env)
        return self._inject_images(data, batch_indices, env_indices)