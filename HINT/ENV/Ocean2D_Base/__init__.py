# -*- coding: UTF-8 -*-
from ENV.Ocean2D_Base.OceanRealMultiEnv import OceanRealMulti


class Gym:
    def make(self, env_id, args, rank):
        reset_type = env_id.split('-v')[1]
        env = OceanRealMulti(int(reset_type), args, rank)
        return env

gym = Gym()
