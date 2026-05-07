# -*- coding: UTF-8 -*-
from ENV.Ocean2D_BC.OceanRealMultiEnv import OceanRealMulti


class Gym:
    def make(self, env_id, args, rank):
        if '-v' in env_id:
            ValueError("Invalid env_id format. Must contain '-bc'.")
        elif '-bc' in env_id:
            env = OceanRealMulti(args, rank)
        return env

gym = Gym()
