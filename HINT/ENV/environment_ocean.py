from __future__ import division


def create_env(env_id, args, rank=100):
    if 'v0' in env_id:
        import ENV.Ocean2D_Base as oceanEnv
    elif 'v1' in env_id and 'het' in env_id:
        import ENV.Ocean2D_Het as oceanEnv    
    elif 'bc' in env_id:
        import ENV.Ocean2D_BC as oceanEnv
          
    env = oceanEnv.gym.make(env_id, args, rank)

    return env
