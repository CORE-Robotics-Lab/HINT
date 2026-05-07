from __future__ import division
from setproctitle import setproctitle as ptitle

import os
import time
import torch
import logging
import numpy as np
import pickle
from tensorboardX import SummaryWriter

from HiTMAC.model import build_model
from HiTMAC.utils import setup_logger
from HiTMAC.player_util import Agent
from ENV.environment_ocean import create_env


def test(args, shared_model, optimizer, train_modes, n_iters, shared_data, reward_mean, reward_std):
    ptitle('Test Agent')
    n_iter = 0
    writer = SummaryWriter(os.path.join(args.log_dir, 'Test'))
    gpu_id = args.gpu_ids[-1]
    log = {}
    setup_logger('{}_log'.format(args.env),
                 r'{0}/logger'.format(args.log_dir))
    log['{}_log'.format(args.env)] = logging.getLogger(
        '{}_log'.format(args.env))
    d_args = vars(args)
    for k in d_args.keys():
        log['{}_log'.format(args.env)].info('{0}: {1}'.format(k, d_args[k]))

    torch.manual_seed(args.seed)
    if gpu_id >= 0:
        torch.cuda.manual_seed(args.seed)
        device = torch.device('cuda:' + str(gpu_id))
    else:
        device = torch.device('cpu')

    wave_info = shared_data['wave_info'] 
    env = create_env(args.env, args, rank=1000)
    env.seed(args.seed, args.seed_on_test_env)
    env.whole_intensity_data = wave_info
    env.rank = 100

    start_time = time.time()
    count_eps = 0

    player = Agent(None, env, args, None, device)
    player.gpu_id = gpu_id
    player.model = build_model(player.env.observation_space, player.env.action_space, args, device).to(device)
    player.model.eval()
    max_score = -100

    while True:
        # AG = 0
        reward_sum = np.zeros(1)
        reward_sum_list = []
        empty_fuel_list = []
        low_level_step_list = []
        len_sum = 0
        success_count = 0
        for i_episode in range(args.test_eps):
            player.model.load_state_dict(shared_model.state_dict())
            player.reset()
            # reward_sum_ep = np.zeros(player.num_agents)
            reward_sum_ep = np.zeros(1)


            fps_counter = 0
            t0 = time.time()
            count_eps += 1
            fps_all = []
            while True:
                player.action_test()
                fps_counter += 1
                reward_sum_ep += player.reward
                # rotation_sum_ep += player.rotation
                if player.done:
                    # AG += reward_sum_ep[0]/rotation_sum_ep*player.num_agents
                    reward_sum += reward_sum_ep
                    reward_sum_list.append(reward_sum_ep[0])
                    len_sum += player.eps_len
                    fps = fps_counter / (time.time()-t0)

                    n_iter = 0
                    for n in n_iters:
                        n_iter += n
                    
                    # empty fuel
                    empty_fuel_flag = player.info['Empty_fuel_flag']
                    if empty_fuel_flag:
                        empty_fuel_list.append(1)
                        writer.add_scalar('test/empty_fuel', 1, n_iter)
                    else:
                        empty_fuel_list.append(0)
                        writer.add_scalar('test/empty_fuel', 0, n_iter) 

                    # reward
                    writer.add_scalar('test/reward', reward_sum_ep[0], n_iter)

                    # success rate
                    if player.success == True:
                        success_count +=1

                    # low level steps
                    low_level_step_list.append(player.low_level_steps)
                    writer.add_scalar('test/execution_steps', player.low_level_steps, n_iter) # low level
                    writer.add_scalar('test/minimum_makespan', player.minimum_makespan, n_iter) # low level
                    deviation_ratio = round(100*(player.low_level_steps - player.minimum_makespan)/player.minimum_makespan,2)
                    writer.add_scalar('test/deviation_ratio', deviation_ratio, n_iter) # low level


                    fps_all.append(fps)
                    # writer.add_scalar('test/fps', fps, n_iter)
                    # writer.add_scalar('test/eps_len(coordination steps)', player.eps_len, n_iter) # high level (n_iter = episode number)
                    # writer.add_scalar('test/eps_len(execution steps)', player.low_level_steps, n_iter) # low level
                    break

        # player.max_length:
        # ave_AG = AG/args.test_eps
        ave_reward_sum = reward_sum/args.test_eps
        len_mean = len_sum/args.test_eps
        reward_step = reward_sum / len_sum
        mean_reward = np.mean(reward_sum_list)
        std_reward = np.std(reward_sum_list)
        mean_low_steps = np.mean(low_level_step_list)
        mean_empty_fuel = np.mean(empty_fuel_list)
        success_rate = success_count/args.test_eps

        writer.add_scalar('test/reward_mean', mean_reward, n_iter)
        writer.add_scalar('test/execution_steps_mean', mean_low_steps, n_iter)
        writer.add_scalar('test/empty_fuel_mean', mean_empty_fuel, n_iter)
        writer.add_scalar('test/success_rate', success_rate, n_iter)

        # if args.norm_reward:
        #     total_reward_mean, total_reward_std = calculate_total_mean_variance_rewards(reward_mean, reward_std)
        #     writer.add_scalar('test/total_reward_mean', total_reward_mean, n_iter)
        #     writer.add_scalar('test/total_reward_std', total_reward_std, n_iter)

        #     store_data_as_binary('total_reward_mean.pkl', total_reward_mean ,args)
        #     store_data_as_binary('total_reward_std.pkl', total_reward_std ,args)
        # else:
        #     total_reward_mean, total_reward_std = 0,0


        log['{}_log'.format(args.env)].info(
            "Time {0}, ave eps reward {1}, ave eps length {2}, reward step {3}, FPS {4}, "
            "mean reward {5}, std reward {6}, success rate {7}".
            format(
                time.strftime("%Hh %Mm %Ss", time.gmtime(time.time() - start_time)),
                np.around(ave_reward_sum, decimals=2), np.around(len_mean, decimals=2),
                np.around(reward_step, decimals=2), np.around(np.mean(fps_all), decimals=2),
                mean_reward, std_reward, success_rate
            ))

        

        # save model
        if success_rate >= max_score:
            print('save best!')
            max_score = success_rate
            model_dir = os.path.join(args.log_dir, 'best.pth')
        else:
            model_dir = os.path.join(args.log_dir, 'new.pth'.format(args.env))
        # if ave_reward_sum[0] >= max_score:
        #     print('save best!')
        #     max_score = ave_reward_sum[0]
        #     model_dir = os.path.join(args.log_dir, 'best.pth')
        # else:
        #     model_dir = os.path.join(args.log_dir, 'new.pth'.format(args.env))
        state_to_save = {"model": player.model.state_dict(),
                         "optimizer": optimizer.state_dict()}
        torch.save(state_to_save, model_dir)


        time.sleep(args.sleep_time)
        if n_iter > args.max_step:
            env.close()
            for id in range(0, args.workers):
                train_modes[id] = -100
            break

# def calculate_total_mean_variance_rewards(reward_mean, reward_std):

#     total_reward = 0
#     total_num_samples = 0
#     for key in reward_mean.keys():
#         total_num_samples += reward_mean[key][0]
#         total_reward += reward_mean[key][1] * reward_mean[key][0]
#     total_mean = total_reward / total_num_samples

#     total_variance = 0
#     for key in reward_mean.keys():
#         n_i = reward_mean[key][0]
#         mu_i = reward_mean[key][1]
#         sigma_i = reward_std[key][1]
#         sigma_i_squared = np.square(sigma_i)

#         total_variance += n_i * sigma_i_squared
#         mean_diff = mu_i - total_mean
#         total_variance += n_i * (mean_diff ** 2)

#     total_variance /= total_num_samples
#     total_std = np.sqrt(total_variance)    

#     return total_mean, total_std

# def store_data_as_binary(file_path, data, args):
#     file_path = os.path.join(args.log_dir, file_path)
#     with open(file_path, 'wb') as file:
#         pickle.dump(data, file)
