from __future__ import division


def create_env(env_id, args, rank=100):
    if 'v0' in env_id:
        import ENV.FireCommander2D_Base as firecommanderEnv
    elif 'v1' in env_id and 'het' in env_id:  
        import ENV.FireCommander2D_Het as firecommanderEnv 
    elif 'bc' in env_id:
        import ENV.FireCommander2D_BC as firecommanderEnv
          
    env = firecommanderEnv.gym.make(env_id, args, rank)

    return env
