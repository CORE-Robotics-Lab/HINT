# -*- coding: UTF-8 -*-
from ENV.FireCommander2D_BC.fire_commander_env import FireCommanderEnv


class Gym:
    def make(self, env_id, args, rank):
        if '-v' in env_id:
            ValueError("Invalid env_id format. Must contain '-bc'.")
        elif '-bc' in env_id:
            env = FireCommanderEnv(args, rank)
        return env

gym = Gym()
