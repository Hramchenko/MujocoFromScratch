import torch as th
import torch.nn as nn
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor





class TwoCamerasGoalExtractor(BaseFeaturesExtractor):
    """
    Ожидает obs формата:
    {
      "observation": {"state": (S,), "image_top": (3,H,W), "image_side": (3,H,W)},
      "desired_goal": (G,),
      "achieved_goal": (G,)   # можно игнорировать
    }
    """
    def __init__(self, observation_space, features_dim=512):
        super().__init__(observation_space, features_dim)

        #obs_space = observation_space.spaces["observation"]
        state_dim = observation_space["observation"].shape[0]
        goal_dim = observation_space["desired_goal"].shape[0]
        c, h, w = observation_space["camera_top"].shape  # CHW

        def make_cnn():
            # простой CNN-энкодер; можно усложнить
            return nn.Sequential(
                nn.Conv2d(2*c, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Flatten(),
            )

        self.cnn_top = make_cnn()
        self.cnn_side = make_cnn()

        # чтобы узнать размер после flatten, прогоняем dummy
        with th.no_grad():
            dummy = th.zeros(1, c*2, h, w)
            cnn_out_dim = self.cnn_top(dummy).shape[1]

        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
        )
        self.goal_mlp = nn.Sequential(
            nn.Linear(goal_dim, 128),
            nn.ReLU(),
        )

        fused_in = cnn_out_dim * 2 + 128 + 128
        self.fuse = nn.Sequential(
            nn.Linear(fused_in, features_dim),
            nn.ReLU(),
        )

    def get_camera_obs(self, obs, camera):
        r = torch.cat([obs[camera], obs[camera + "_prev"]], 1)
        r = r.float() / 255.0
        return r

    def forward(self, obs):
        # images uint8 -> float [0,1]
        top = self.get_camera_obs(obs, "camera_top")
        side = self.get_camera_obs(obs, "camera_side")

        z_top = self.cnn_top(top)
        z_side = self.cnn_side(side)

        z_state = self.state_mlp(obs["observation"])
        z_goal = self.goal_mlp(obs["desired_goal"])

        z = th.cat([z_top, z_side, z_state, z_goal], dim=1)
        return self.fuse(z)
    


import gymnasium as gym
import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class SmallCNNEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),

            nn.Linear(256, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.net(x)


class TwoCamerasGoalExtractorAux(BaseFeaturesExtractor):
    """
    obs:
    {
        "observation": (S,),
        "desired_goal": (G,),
        "achieved_goal": (G,),
        "camera_top": (3,H,W),
        "camera_top_prev": (3,H,W),
        "camera_side": (3,H,W),
        "camera_side_prev": (3,H,W),
        "privileged_cube_state": (P,),   # extractor forward() это игнорирует
    }
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 512,
        img_latent_dim: int = 128,
        visual_latent_dim: int = 256,
        state_latent_dim: int = 128,
        goal_latent_dim: int = 128,
        privileged_dim: int = 13,
    ):
        super().__init__(observation_space, features_dim)

        state_dim = observation_space["observation"].shape[0]
        goal_dim = observation_space["desired_goal"].shape[0]
        c, h, w = observation_space["camera_top"].shape
        assert c in (1, 3), f"Expected CHW image, got {observation_space['camera_top'].shape}"

        self.encoder = SmallCNNEncoder(in_channels=c, out_dim=img_latent_dim)

        cam_feat_dim = img_latent_dim * 2  # [z_t, z_t - z_prev]

        self.visual_fuse = nn.Sequential(
            nn.Linear(cam_feat_dim * 2, visual_latent_dim),  # top + side
            nn.ReLU(inplace=True),
        )

        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, state_latent_dim),
            nn.ReLU(inplace=True),
        )

        self.goal_mlp = nn.Sequential(
            nn.Linear(goal_dim, goal_latent_dim),
            nn.ReLU(inplace=True),
        )

        # Auxiliary head предсказывает privileged state ТОЛЬКО из visual latent
        self.aux_head = nn.Sequential(
            nn.Linear(visual_latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, privileged_dim),
        )

        self.final_fuse = nn.Sequential(
            nn.Linear(visual_latent_dim + state_latent_dim + goal_latent_dim, features_dim),
            nn.ReLU(inplace=True),
        )

    def _img(self, obs: dict, key: str) -> th.Tensor:
        return obs[key].float() / 255.0

    def _encode_camera_pair(self, obs: dict, camera_key: str) -> th.Tensor:
        img_t = self._img(obs, camera_key)
        img_prev = self._img(obs, camera_key + "_prev")

        z_t = self.encoder(img_t)
        z_prev = self.encoder(img_prev)

        z_delta = z_t - z_prev
        return th.cat([z_t, z_delta], dim=1)

    def encode_visual(self, obs: dict) -> th.Tensor:
        z_top = self._encode_camera_pair(obs, "camera_top")
        z_side = self._encode_camera_pair(obs, "camera_side")
        z_vis = th.cat([z_top, z_side], dim=1)
        return self.visual_fuse(z_vis)

    def forward_with_aux(self, obs: dict):
        z_vis = self.encode_visual(obs)
        aux_pred = self.aux_head(z_vis)

        z_state = self.state_mlp(obs["observation"].float())
        z_goal = self.goal_mlp(obs["desired_goal"].float())

        features = self.final_fuse(th.cat([z_vis, z_state, z_goal], dim=1))
        return features, aux_pred

    def forward(self, obs: dict) -> th.Tensor:
        features, _ = self.forward_with_aux(obs)
        return features
    
import torch as th
import torch.nn.functional as F
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np

class PrivilegedAuxCallback(BaseCallback):
    def __init__(
        self,
        aux_coef: float = 0.05,
        batch_size: int = 256,
        train_every_n_steps: int = 1,
        privileged_key: str = "privileged_cube_state",
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.aux_coef = aux_coef
        self.batch_size = batch_size
        self.train_every_n_steps = train_every_n_steps
        self.privileged_key = privileged_key

    def _her_ready(self, replay_buffer) -> bool:
        # Для HER нужен хотя бы один завершённый эпизод
        if not hasattr(replay_buffer, "ep_length"):
            return True
        return np.any(replay_buffer.ep_length > 0)

    def _on_step(self) -> bool:
        model = self.model
        replay_buffer = model.replay_buffer

        if model.num_timesteps < model.learning_starts:
            return True

        if (self.n_calls % self.train_every_n_steps) != 0:
            return True

        # Для HER этого условия мало, но тоже полезно
        if replay_buffer.size() < self.batch_size:
            return True

        # Главное условие
        if not self._her_ready(replay_buffer):
            return True

        replay_data = replay_buffer.sample(
            self.batch_size,
            env=model._vec_normalize_env,
        )

        extractor = model.policy.actor.features_extractor
        _, aux_pred = extractor.forward_with_aux(replay_data.observations)

        aux_target = replay_data.observations[self.privileged_key].float()
        aux_loss = F.smooth_l1_loss(aux_pred, aux_target)

        model.policy.actor.optimizer.zero_grad(set_to_none=True)
        (self.aux_coef * aux_loss).backward()
        model.policy.actor.optimizer.step()

        self.logger.record("train/aux_loss", float(aux_loss.item()))
        return True