from __future__ import division
from setproctitle import setproctitle as ptitle

import os
import time
import torch
import logging
import numpy as np
from tensorboardX import SummaryWriter

from HiTMAC.model import build_model
from HiTMAC.utils import setup_logger, saveObject
from HiTMAC.player_util import Agent
from ENV.environment_fire_commander import create_env


def test(args, shared_model, optimizer, train_modes, n_iters, reward_mean, reward_std):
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

    os.makedirs(args.demo_directory, exist_ok=True)

    torch.manual_seed(args.seed)
    if gpu_id >= 0:
        torch.cuda.manual_seed(args.seed)
        device = torch.device('cuda:' + str(gpu_id))
    else:
        device = torch.device('cpu')

    env = create_env(args.env, args, rank=1000)
    env.seed(args.seed, args.seed_on_test_env)
    env.rank = 100

    start_time = time.time()
    count_eps = 0

    player = Agent(None, env, args, None, device)
    player.gpu_id = gpu_id
    player.model = build_model(player.env.observation_space, player.env.action_space, args, device).to(device)
    player.model.eval()
    max_score = -100
    ##
    test_episode_num = None
    if args.test_best_model:
        test_episode_num = args.test_episode_num
    ##

    success_count = 0

    while True:
        reward_sum = np.zeros(1)
        reward_sum_list = []
        low_level_step_list = []
        len_sum = 0
        for i_episode in range(args.test_eps):
            player.model.load_state_dict(shared_model.state_dict())
            player.reset()
            reward_sum_ep = np.zeros(1)

            fps_counter = 0
            t0 = time.time()
            # count_eps += 1
            fps_all = []
            act_list = []
            dones_list = []

            perception_locs = []
            action_locs = []
            fire_locs = []

            current_step = []
            while True:
                player.action_test()
                demo_info = player.bc_info
                act_list.extend(demo_info["Dec_Act_List"])
                dones_list.extend(demo_info["Dec_Dones_List"])

                perception_locs.extend(demo_info["Perception_Locs"])
                action_locs.extend(demo_info["Action_Locs"])
                current_step.extend(demo_info["Current_Step"])
                fire_locs.extend(demo_info["Fire_Locs_List"])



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
                    
                    # reward
                    writer.add_scalar('test/reward', reward_sum_ep[0], n_iter)

                    # success rate
                    if player.success == True:
                        success_count +=1

                    # low level steps
                    low_level_step_list.append(player.low_level_steps)
                    writer.add_scalar('test/execution_steps', player.low_level_steps, n_iter) # low level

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

        print("episode num:"+str(count_eps))

        log['{}_log'.format(args.env)].info(
            "Time {0}, ave eps reward {1}, ave eps length {2}, reward step {3}, FPS {4}, "
            "mean reward {5}, std reward {6}".
            format(
                time.strftime("%Hh %Mm %Ss", time.gmtime(time.time() - start_time)),
                np.around(ave_reward_sum, decimals=2), np.around(len_mean, decimals=2),
                np.around(reward_step, decimals=2), np.around(np.mean(fps_all), decimals=2),
                mean_reward, std_reward)
            )
        if player.success == True:
            tau_real = dict(
                Perception_Locs = perception_locs,
                Action_Locs = action_locs,
                Act_List = act_list,
                Dones_List = dones_list,
                Current_Step = current_step,
                Fire_Locs = fire_locs,
            )
            fname = f'{args.demo_directory}/trajectory_{count_eps}.pkl'
            
            saveObject(tau_real, fname)
            print('Saved', fname)

            count_eps += 1

            
            if test_episode_num is None:
                continue
            if count_eps == test_episode_num:
                print('Evaluation Finish ....')
                # time.sleep(140)
                print('Sucees Rate:' + str(success_count/test_episode_num))
                print('Evaluation Finish')
                break
