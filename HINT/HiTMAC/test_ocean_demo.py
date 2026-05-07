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

    os.makedirs(args.demo_directory, exist_ok=True)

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
    ##
    test_episode_num = None
    if args.test_best_model:
        test_episode_num = args.test_episode_num
    ##

    success_count = 0

    while True:
        reward_sum = np.zeros(1)
        reward_sum_list = []
        len_sum = 0
        for i_episode in range(args.test_eps):
            player.model.load_state_dict(shared_model.state_dict())
            player.reset()
            reward_sum_ep = np.zeros(1)

            fps_counter = 0
            t0 = time.time()

            # count_step = 0
            # count_eps += 1
            fps_all = []

            act_list = []
            dones_list = []
            reward_list = []
            goal_list = []

            routing_locs = []
            logistic_locs = []
            fuel_left = []
            current_step = []

            exp_rewards = []
            # exp_action_queue = []
            # exp_n_step_next_state_info = []
            exp_state_info = []
            exp_state_info.append(player.init_info)

            exp_states = []
            exp_n_step_next_states = []
            exp_n_step_rewards = []
            
            wave_init_info = player.wave_init_info
            dest_pos = player.dest_pos
            agentwise_dest_id = player.agentwise_dest_id
            
            while True:
                player.action_test()
                demo_info = player.bc_info
                act_list.extend(demo_info["Dec_Act_List"])
                dones_list.extend(demo_info["Dec_Dones_List"])
                goal_list.extend(demo_info["Dec_Goal_List"])

                routing_locs.extend(demo_info["Routing_Locs"])
                logistic_locs.extend(demo_info["Logistic_Locs"])
                fuel_left.extend(demo_info["Fuel_Left"])
                current_step.extend(demo_info["Current_Step"])

                
                exp_rewards.append(player.reward)
                # exp_action_queue.append(count_step)
                exp_state_info.append(player.info)
                # exp_n_step_next_state_info.append(player.info)
                # count_step += args.keep

                fps_counter += 1
                reward_sum_ep += player.reward
                
                # rotation_sum_ep += player.rotation
                if player.done:
                    empty_fuel_flag = player.info['Empty_fuel_flag']
                    if empty_fuel_flag:
                        writer.add_scalar('test/empty_fuel', 1, count_eps)
                    else:
                        writer.add_scalar('test/empty_fuel', 0, count_eps)
                    # AG += reward_sum_ep[0]/rotation_sum_ep*player.num_agents
                    reward_sum += reward_sum_ep
                    reward_sum_list.append(reward_sum_ep[0])
                    len_sum += player.eps_len
                    fps = fps_counter / (time.time()-t0)
                    n_iter = 0
                    for n in n_iters:
                        n_iter += n

                    for i, r_i in enumerate(reward_sum_ep):
                        writer.add_scalar('test/reward'+str(i), r_i, count_eps)

                    if player.success == True:
                        success_count +=1            

                    fps_all.append(fps)
                    writer.add_scalar('test/fps', fps, count_eps)
                    writer.add_scalar('test/coordination steps', player.eps_len, count_eps) # high level (n_iter = episode number)
                    writer.add_scalar('test/execution steps', player.low_level_steps, count_eps) # low level
                    writer.add_scalar('test/minimum_makespan', player.minimum_makespan, count_eps) # low level

                    deviation_ratio = round(100*(player.low_level_steps - player.minimum_makespan)/player.minimum_makespan,2)
                    writer.add_scalar('test/deviation_ratio', deviation_ratio, count_eps) # low level

                    # postprocess data
                    for step in range(len(current_step)):
                        if step % args.keep == 0:
                            temp_exp_rewards = []
                            start = step // args.keep
                            end = min(start + args.num_steps, len(exp_rewards))
                            for h_step in range(start, end):
                                temp_exp_rewards.append(exp_rewards[h_step])
                            exp_states.append(exp_state_info[start])
                            exp_n_step_rewards.append(temp_exp_rewards)

                            if start + args.num_steps < len(exp_rewards):
                                exp_n_step_next_states.append(exp_state_info[end])
                            else:
                                exp_n_step_next_states.append(None)

                        else:
                            exp_n_step_rewards.append(None)
                            exp_n_step_next_states.append(None)
                            exp_states.append(None)
                    break   
                    
        # player.max_length:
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
                Wave_Init_Info = wave_init_info,
                Dest_Pos = dest_pos,
                Agentwise_Dest_Id = agentwise_dest_id,
                Routing_Locs = routing_locs,
                Logistic_Locs = logistic_locs,
                Fuel_Left = fuel_left,
                Act_List = act_list,
                Goal_List = goal_list,
                Dones_List = dones_list,
                Current_Step = current_step,
                Exp_State = exp_states,
                Exp_N_Step_Rewards = exp_n_step_rewards,
                Exp_N_Step_Next_State = exp_n_step_next_states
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

