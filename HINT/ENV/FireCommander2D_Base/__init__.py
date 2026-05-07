# -*- coding: UTF-8 -*-
from ENV.FireCommander2D_Base.fire_commander_env import FireCommanderEnv


class Gym:
    def make(self, env_id, args, rank):
        reset_type = env_id.split('-v')[1]
        env = FireCommanderEnv(int(reset_type), args, rank)
        return env

gym = Gym()
