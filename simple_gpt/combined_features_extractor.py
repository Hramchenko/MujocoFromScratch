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

        obs_space = observation_space.spaces["observation"]
        state_dim = obs_space.spaces["state"].shape[0]
        goal_dim = observation_space.spaces["desired_goal"].shape[0]
        c, h, w = obs_space.spaces["image_top"].shape  # CHW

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
            dummy = th.zeros(1, c, h, w)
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
        o = obs["observation"]
        r = torch.cat([o[camera], o[camera + "_prev"]], 1)
        r = r.float() / 255.0
        return r

    def forward(self, obs):
        # images uint8 -> float [0,1]
        top = self.get_camera_obs(obs, "camera_top")
        side = self.get_camera_obs(obs, "camera_side")

        z_top = self.cnn_top(top)
        z_side = self.cnn_side(side)

        z_state = self.state_mlp(obs["observation"]["state"])
        z_goal = self.goal_mlp(obs["desired_goal"])

        z = th.cat([z_top, z_side, z_state, z_goal], dim=1)
        return self.fuse(z)