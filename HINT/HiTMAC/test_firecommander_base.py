from __future__ import division
from setproctitle import setproctitle as ptitle

import os
import time
import torch
import logging
import numpy as np
from tensorboardX import SummaryWriter

from HiTMAC.model import build_model
from HiTMAC.utils import setup_logger
from HiTMAC.player_util_base import Agent
from ENV.environment_fire_commander import create_env


def test(args, shared_model, optimizer, train_modes, n_iters, curriculum_signal):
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

    if 'het' in args.env:
        while True:
            reward_sum_P = np.zeros(player.num_agents_P)
            reward_sum_A = np.zeros(player.num_agents_A)

            reward_sum_P_list = []
            reward_sum_A_list = []
            len_sum = 0

            num_extingusihed_fire_list = []
            fire_out_list = []

            success_count_P = np.zeros(player.num_agents_P)
            success_count_A = np.zeros(player.num_agents_A)
            total_count_P = 0
            total_count_A = np.zeros(player.num_agents_A)
            
            for i_episode in range(args.test_eps):
                player.model.load_state_dict(shared_model.state_dict())
                player.reset()
                # reward_sum_ep = np.zeros(player.num_agents)
                reward_sum_ep_P = np.zeros(player.num_agents_P)
                reward_sum_ep_A = np.zeros(player.num_agents_A)

                fps_counter = 0
                t0 = time.time()
                count_eps += 1
                fps_all = []

                while True:
                    player.action_test()
                    fps_counter += 1
                    reward_sum_ep_P += player.reward_P
                    reward_sum_ep_A += player.reward_A

                    for i in range(player.num_agents_P):
                        if player.reward_P[i] > 0:
                            success_count_P[i] += 1
                        else:
                            a = 1    

                    for i in range(player.num_agents_A):
                        if player.reward_A[i] > 0:
                            success_count_A[i] += 1
                        if player.reward_A[i] != 0:
                            total_count_A[i] += 1         

                    total_count_P += 1   

                    # rotation_sum_ep += player.rotation
                    if player.done:
                        reward_sum_P += reward_sum_ep_P
                        reward_sum_A += reward_sum_ep_A

                        reward_sum_P_list.append(np.sum(reward_sum_ep_P))
                        reward_sum_A_list.append(np.sum(reward_sum_ep_A))

                        len_sum += player.eps_len
                        fps = fps_counter / (time.time()-t0)

                        num_extingusihed_fire_list.append(player.info['Num_Extinguished_Fire'])
                        fire_out_list.append(int(player.info['Fire_Out']))

                        n_iter = 0
                        for n in n_iters:
                            n_iter += n 

                        for i, r_i in enumerate(reward_sum_ep_P):
                            writer.add_scalar('test/reward_P'+str(i), r_i, n_iter)
                        for i, r_i in enumerate(reward_sum_ep_A):
                            writer.add_scalar('test/reward_A'+str(i), r_i, n_iter)

                        fps_all.append(fps)
                        writer.add_scalar('test/fps', fps, n_iter)
                        writer.add_scalar('test/eps_len', player.eps_len, n_iter)
                        break

            ave_reward_sum_P = reward_sum_P/args.test_eps
            ave_reward_sum_A = reward_sum_A/args.test_eps
            len_mean = len_sum/args.test_eps
            reward_step_P = reward_sum_P / len_sum
            reward_step_A = reward_sum_A / len_sum

            mean_reward_P = np.mean(reward_sum_P_list)
            mean_reward_A = np.mean(reward_sum_A_list)
            std_reward_P = np.std(reward_sum_P_list)
            std_reward_A = np.std(reward_sum_A_list)


            writer.add_scalar('test/reward_mean_P', mean_reward_P, n_iter)
            writer.add_scalar('test/reward_mean_A', mean_reward_A, n_iter)
            writer.add_scalar('test/reward_std_P', std_reward_P, n_iter)
            writer.add_scalar('test/reward_std_A', std_reward_A, n_iter)
            
            success_rate_P = success_count_P / total_count_P
            success_rate_A = np.divide(success_count_A, total_count_A, where=total_count_A!=0)
            
            if curriculum_signal.value == 0:
                log['{}_log'.format(args.env)].info(
                    "Time {0}, ave eps reward P {1}, ave eps reward A {2}, ave eps length {3}, reward step P {4}, reward step A {5}, "
                    "FPS {6}, mean reward P {7}, mean reward A {8}, std reward P {9}, std reward A {10}, Success Rate P {11}, Success Rate A {12}, Extinguished Fire {13}, Fire Out {14}".
                    format(
                        time.strftime("%Hh %Mm %Ss", time.gmtime(time.time() - start_time)),
                        np.around(ave_reward_sum_P, decimals=2), np.around(ave_reward_sum_A, decimals=2),
                        np.around(len_mean, decimals=2),
                        np.around(reward_step_P, decimals=2), np.around(reward_step_A, decimals=2),
                        np.around(np.mean(fps_all), decimals=2),
                        mean_reward_P, mean_reward_A, std_reward_P, std_reward_A,
                        success_rate_P, success_rate_A, np.mean(num_extingusihed_fire_list), np.sum(fire_out_list)
                    ))
            elif curriculum_signal.value == 1:
                log['{}_log'.format(args.env)].info(
                    "Move_to_difficult_tasks, Time {0}, ave eps reward P {1}, ave eps reward A {2}, ave eps length {3}, reward step P {4}, reward step A {5}, "
                    "FPS {6}, mean reward P {7}, mean reward A {8}, std reward P {9}, std reward A {10}, Success Rate P {11}, Success Rate A {12}, Extinguished Fire {13}, Fire Out {14}".
                    format(
                        time.strftime("%Hh %Mm %Ss", time.gmtime(time.time() - start_time)),
                        np.around(ave_reward_sum_P, decimals=2), np.around(ave_reward_sum_A, decimals=2),
                        np.around(len_mean, decimals=2),
                        np.around(reward_step_P, decimals=2), np.around(reward_step_A, decimals=2),
                        np.around(np.mean(fps_all), decimals=2),
                        mean_reward_P, mean_reward_A, std_reward_P, std_reward_A,
                        success_rate_P, success_rate_A, np.mean(num_extingusihed_fire_list), np.sum(fire_out_list)
                    ))
            
            if np.mean(success_rate_A) >= 0.0:
            # if np.mean(success_rate_P) > 0.08 and np.mean(success_rate_A) > 0.08:
                if curriculum_signal.value == 0:
                    curriculum_signal.value = 1
                    print("Success rates exceeded 0.98! Sending signal to train function.")

            # save model
            if np.mean(success_rate_P) + np.mean(success_rate_A) >= max_score:
                print('save best!')
                max_score = np.mean(success_rate_P) + np.mean(success_rate_A)
                model_dir = os.path.join(args.log_dir, 'best.pth')
            else:
                model_dir = os.path.join(args.log_dir, 'new.pth'.format(args.env))
            
            state_to_save = {"model": player.model.state_dict(),
                            "optimizer": optimizer.state_dict()}
            torch.save(state_to_save, model_dir)


            time.sleep(args.sleep_time)
            if n_iter > args.max_step:
                env.close()
                for id in range(0, args.workers):
                    train_modes[id] = -100
                break
    else:
        while True:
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
                rotation_sum_ep = 1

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
                        reward_sum += reward_sum_ep
                        reward_sum_list.append(reward_sum_ep[0])
                        len_sum += player.eps_len
                        fps = fps_counter / (time.time()-t0)

                        n_iter = 0
                        for n in n_iters:
                            n_iter += n 

                        # reward
                        writer.add_scalar('test/reward', reward_sum_ep[0], n_iter)


                        fps_all.append(fps)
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