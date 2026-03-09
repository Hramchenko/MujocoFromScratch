from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

class MySmartHerBuffer(HerReplayBuffer):
    def _sample_goals(self, batch_indices, env_indices):
        # TODO: твоя логика выбора hindsight goals вместо равномерного future/final/episode
        # пример: брать будущие achieved_goal с весами по расстоянию до "настоящей" цели (CHER-like)
        return super()._sample_goals(batch_indices, env_indices)
