# -*- coding: UTF-8 -*-
from ENV.FireCommander2D_Het.fire_commander_env import FireCommanderEnv


class Gym:
    def make(self, env_id, args, rank):
        if '-v' in env_id:
            reset_type = env_id.split('-v')[1]
            env = FireCommanderEnv(int(reset_type), args, rank)
        elif '-bc' in env_id:
            ValueError("Invalid env_id format. Must contain '-v'.")
        return env

gym = Gym()
