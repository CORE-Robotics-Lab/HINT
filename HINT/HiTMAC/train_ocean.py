from __future__ import division
import os
import time
import torch
import numpy as np
import torch.optim as optim
from tensorboardX import SummaryWriter
from setproctitle import setproctitle as ptitle

from HiTMAC.model import build_model
from HiTMAC.player_util import Agent
from ENV.environment_ocean import create_env

def train(rank, args, shared_model, optimizer, train_modes, n_iters, shared_data, reward_mean, reward_std, env=None, bc_env=None):
    n_iter = 0
    writer = SummaryWriter(os.path.join(args.log_dir, 'Agent:{}'.format(rank)))
    ptitle('Training Agent: {}'.format(rank))
    gpu_id = args.gpu_ids[rank % len(args.gpu_ids)]
    torch.manual_seed(args.seed + rank)
    training_mode = args.train_mode
    env_name = args.env

    train_modes.append(training_mode)
    n_iters.append(n_iter)

    if gpu_id >= 0:
        torch.cuda.manual_seed(args.seed + rank)
        device = torch.device('cuda:' + str(gpu_id))
        if len(args.gpu_ids) > 1:
            device_share = torch.device('cpu')
        else:
            device_share = torch.device('cuda:' + str(args.gpu_ids[-1]))

    else:
        device = device_share = torch.device('cpu')
    
    # Env for Centralized Model
    if env == None:
        wave_info = shared_data['wave_info']
        env = create_env(env_name, args, rank=1000)
        env.whole_intensity_data = wave_info
        env.rank = rank

    # Centralized Model
    params = shared_model.parameters()
    if optimizer is None: # why this part exist?
        if args.optimizer == 'RMSprop':
            optimizer = optim.RMSprop(params, lr=args.lr)
        if args.optimizer == 'Adam':
            optimizer = optim.Adam(params, lr=args.lr)

    env.seed(rank, args.seed_on_train_env)
    
    player = Agent(None, env, args, None, device)
    player.rank = rank
    player.gpu_id = gpu_id

    # prepare model, Centralized Setting
    player.model = build_model(player.env.observation_space, player.env.action_space, args, device)
    player.model = player.model.to(device)
    player.model.train()

    player.reset()
    
    reward_sum = torch.zeros(1).to(device)
    reward_sum_org = np.zeros(1)
   
    count_eps = 0

    # player.set_grads_debugger()
    while True:
        # sys to the shared model
        player.model.load_state_dict(shared_model.state_dict())
        # sys to the shared BC model

        if player.done:
            player.reset()
            reward_sum = torch.zeros(1).to(device)
            reward_sum_org = np.zeros(1)
            count_eps += 1

        # player.update_rnn_hidden()
        t0 = time.time()
        for s_i in range(args.num_steps):
            player.action_train()
            reward_sum += player.reward
            reward_sum_org += player.reward_org
            writer.add_scalar('train/reward_high_level', player.reward, player.n_steps)
            if args.norm_reward:
                writer.add_scalar('train/reward_high_level_unclipped_norm_reward', player.unclipped_norm_reward, player.n_steps)

            if player.done:
                empty_fuel_flag = player.info['Empty_fuel_flag']
                if empty_fuel_flag:
                    writer.add_scalar('train/empty_fuel', 1, player.n_steps)
                else:
                    writer.add_scalar('train/empty_fuel', 0, player.n_steps)    

                n_iter += 1  # s_i # one episode finish
                for i, r_i in enumerate(reward_sum):
                    writer.add_scalar('train/reward_' + str(i), r_i, player.n_steps)
                    if args.norm_reward:
                        writer.add_scalar('train/reward_org_' + str(i), reward_sum_org[i].sum(), player.n_steps)
                break
        fps = s_i / (time.time() - t0) 

        policy_loss, value_loss, entropies = player.optimize(params, optimizer, shared_model, training_mode,
                                                             device_share)

        # writer.add_scalar('train/policy_loss_sum', policy_loss.sum(), player.n_steps)
        writer.add_scalar('train/policy_loss_sum', policy_loss.mean(), player.n_steps)
        writer.add_scalar('train/value_loss_sum', value_loss.sum(), player.n_steps)
        writer.add_scalar('train/entropies_sum', entropies.sum(), player.n_steps)
        writer.add_scalar('train/eps_len(coordination steps)', player.eps_len, player.n_steps)
        writer.add_scalar('train/eps_len(execution steps)', player.low_level_steps, player.n_steps)
        writer.add_scalar('train/mode', training_mode, player.n_steps)
        writer.add_scalar('train/fps', fps, player.n_steps)

        # if args.norm_reward:
        #     writer.add_scalar('train/reward_mean', player.reward_mean, player.n_steps)
        #     writer.add_scalar('train/reward_std', player.reward_std, player.n_steps)

        #     reward_mean[rank] = (player.n_steps, player.reward_mean)
        #     reward_std[rank] = (player.n_steps, player.reward_std)

        # writer.add_scalar('train/lr', lr[0], n_iter)
        # n_iter += 1  # s_i # one episode finish
        n_iters[rank] = n_iter

        if train_modes[rank] == -100:
            env.close()
            break
