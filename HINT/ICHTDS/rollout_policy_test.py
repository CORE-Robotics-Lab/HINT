import os
import numpy as np
import torch
from ICHTDS.build_graph import build_graph
from HiTMAC.utils import saveObject, check
from HiTMAC.vae_model import GaussianVAE
import pickle

def _t2n(x):
    return x.detach().cpu().numpy()

@torch.no_grad()
def rollout_expert_policy(args, epoch, env, policy, episodes, id ,device, KDE_dict, PCA_dict, plot):
    episode_limit = env.episode_limit
    env.keep = args.keep_teacher

    rewards_list = []
    success_count = 0
    steps_list = []

    if plot:
        env.log_dir = args.log_dir + f"/Eval/teacher/{id}/"
        if not os.path.exists(env.log_dir):
            os.makedirs(env.log_dir) 
        env.render_save = True
        env.render = True
        # env.render_save = False
        # env.render = False
        
        KDE_dict = KDE_dict
        PCA_dict = PCA_dict

        # if args.use_context_filter:
        #     context_model = GaussianVAE(args.lstm_out, args.context_dim, args.device_cpu)
        #     saved_state = torch.load(
        #                 args.context_model_dir,
        #                 map_location=lambda storage, loc: storage)
        #     context_model.load_state_dict(saved_state, strict=False)
        # else:
        #     context_model = None


        # with open(args.KDE, "rb") as f:
        #     KDE_dict = pickle.load(f)
        # with open(args.PCA, "rb") as f:
        #     PCA_dict = pickle.load(f)
        # with open(args.KDE_raw, "rb") as f:
        #     KDE_raw_dict = pickle.load(f)
        # with open(args.PCA_raw, "rb") as f:
        #     PCA_raw_dict = pickle.load(f) 

    for i in range(episodes):
        
        ####################################
        # env.render_save = False
        # env.render = False
        # if i == 33 or i == 46 or i == 81 or i ==10 or i==40:
        #     env.render_save = True
        #     env.render = True
        
        ####################################

        rewards = 0
        steps = 0
        state, _ = env.reset()
        
        while True:
            policy.eval()

            if isinstance(state, list):
                state = [torch.from_numpy(np.array(state[0])).float().to(device), 
                         torch.from_numpy(np.array(state[1])).float().to(device)]            
            else:
                state = torch.from_numpy(np.array(state)).to(dtype=torch.float32, device=device)
            
            
            values, actions, entropies, log_probs, all_log_probs= policy(state, True)

            #####################################
            # if plot:
            #     log_probs = all_log_probs.gather(1, torch.cat((torch.from_numpy(actions[0].flatten()), torch.from_numpy(actions[1].flatten())), dim=0).view(-1,1))
            #     log_debug(policy, env, log_probs, actions, values, PCA_dict, KDE_dict) 
            #####################################

            state, reward, done, info, _ = env.step(actions)            
            
            rewards += reward
            # steps += env.keep
            
            if done:
                steps = env.current_step
                rewards_list.append(rewards)
                if info['Success'] == True:
                    success_count += 1
                    steps_list.append(steps)
                    print(f"Test_expert_policy/ episode_{i}: {steps} taken, success")
                else:
                    steps_list.append(episode_limit)
                    print(f"Test_expert_policy/ episode_{i}: {steps} taken, fail")
                break

    avg_rewards, std_rewards = np.mean(rewards_list), np.std(rewards_list)
    avg_steps = np.mean(steps_list)   
    
    return avg_rewards, std_rewards, success_count/episodes, avg_steps  

@torch.no_grad()
def rollout_policy(args, epoch, env, policy, episodes, id, device, plot):
    num_agents = args.num_A + args.num_P
    act_space = env.action_space[0]
    graph = build_graph(args, device)
    episode_limit = env.episode_limit

    rewards_list = []
    success_count = 0
    steps_list = []

    env.out_of_fuel_end = True # For ocean

    # debug = True 

    # plot = True

    if plot:
        env.log_dir = args.log_dir + f"/Eval/student/{id}/epoch_{epoch}/"
        if not os.path.exists(env.log_dir):
            os.makedirs(env.log_dir) 
        env.render_save = True
        env.render = True
        # env.render_save = False
        # env.render = False 

    for i in range(episodes):
        

        ####################################
        # env.render_save = False
        # env.render = False
        # if i == 33 or i == 46 or i == 81 or i ==10 or i==40:
        #     env.render_save = True
        #     env.render = True
        
        ####################################

        rewards = 0
        steps = 0
        obs, share_obs, available_actions = env.reset()
        rnn_states = np.zeros((num_agents * 2, args.recurrent_N, 128), dtype=np.float32)
        rnn_obs = np.zeros((num_agents * 2, args.recurrent_N, 16), dtype=np.float32)
        masks = np.ones((num_agents, 1), dtype=np.float32)
        available_actions = np.ones((num_agents, act_space.n), dtype=np.float32)
        
        while True:
            policy.eval()
            g = graph.build_hetgraph(share_obs)
            actions, _, rnn_states, rnn_obs, _, *others = policy(obs, None, rnn_states, 
                                                           rnn_obs, masks, available_actions, 
                                                           deterministic=True, graph=g)

            rnn_states = np.array(_t2n(rnn_states))
            rnn_obs = np.array(_t2n(rnn_obs))
            actions = np.array(_t2n(actions))
            
            obs, share_obs, _, reward, done, success, _ = env.step(actions)
            rewards += reward
            steps += 1

            if done:
                rewards_list.append(rewards)
                if success == True:
                    success_count += 1
                    steps_list.append(steps)
                    print(f"Test_student_policy/ episode_{i}: {steps} taken, success")
                else:
                    steps_list.append(episode_limit)
                    print(f"Test_student_policy/ episode_{i}: {steps} taken, fail")
                break

    avg_rewards, std_rewards = np.mean(rewards_list), np.std(rewards_list)
    avg_steps = np.mean(steps_list)   
    
    return avg_rewards, std_rewards, success_count/episodes, avg_steps        

@torch.no_grad()
def rollout_policy_DAgger(args, epoch, num_query, new_itraj, traj_step_dict, sub_optimal_demo_traj_step, env, exp_env, dummy_env, policy, exp_policy, exp_policy_second, device, plot = False, thread_id = None):
    num_agents = args.num_A + args.num_P
    act_space = env.action_space[0]
    graph = build_graph(args, device)
    query_count = 0
    exp_env.keep = args.keep

    if "Ocean" in args.env_name:
        env.out_of_fuel_end = True # for RAS

    suboptimal_demo_count = 0
    demo_count = 0

    env.render_save = False
    exp_env.render_save = False

    #####
    ####################
    # load_dir = f"evaluation_0115/expert_policy/teacher_model_{epoch}.pth"
    # saved_state = torch.load(
    #     load_dir,
    #     map_location=lambda storage, loc: storage)
    # exp_policy.load_state_dict(saved_state['model'], strict=False)
    #####################
    #####

    ###################
    # idle_count = 0
    # act_count = 0
    ###################

    ###################
    # if thread_id == 2:
    #     plot = True
    # else:
    #     plot = False    
    ###################    

    if plot:
        env.log_dir = args.log_dir + f"/DAgger_target/thread_{thread_id}"
        if not os.path.exists(env.log_dir):
            os.makedirs(env.log_dir) 
        env.render_save = True

        log_entries = []
        logger_path = env.log_dir = args.log_dir + f"/DAgger_target/thread_{thread_id}"

        exp_env.log_dir = args.log_dir + f"/DAgger_exp/thread_{thread_id}"
        if not os.path.exists(exp_env.log_dir):
            os.makedirs(exp_env.log_dir) 
        exp_env.render_save = True

        dummy_env.log_dir = args.log_dir + f"/DAgger_exp_rollout/thread_{thread_id}"
        if not os.path.exists(dummy_env.log_dir):
            os.makedirs(dummy_env.log_dir) 
        # dummy_env.render_save = True

    for i in range(num_query):
        success_flag = False
        rewards = 0
        steps = 0
        query_count += 1
        obs, share_obs, _ = env.reset()

        ######
        # exp_env.episode_num += 1
        # exp_env.cumulative_rewards = 0
        ######
        _, _ = exp_env.reset()
        _, _ = dummy_env.reset()
        assert dummy_env.keep == args.keep_teacher
        assert exp_env.keep == args.keep

        rnn_states = np.zeros((num_agents * 2, args.recurrent_N, 128), dtype=np.float32)
        rnn_obs = np.zeros((num_agents * 2, args.recurrent_N, 16), dtype=np.float32)
        masks = np.ones((num_agents, 1), dtype=np.float32)
        available_actions = np.ones((num_agents, act_space.n), dtype=np.float32)
        log_entries = []
        
        # For Debug #################################################################################################
        # exp_state_debug = exp_env.reset()
        # print(np.array_equal(exp_state_debug, exp_state))
        # exp_state_debug = torch.from_numpy(np.array(exp_state_debug)).float().to(device=torch.device('cpu'))
        # obs_debug = exp_env._get_tensor_obs()

        # recon_flag = False

        # list = []
        # for i in range(10):
        #     for j in range(2):
        #         if not np.array_equal(obs[i,j], obs_debug[i,j]):
        #             recon_flag = True
        #             list.append([i,j])

        # if recon_flag:
        #     raise TypeError("obseravtions are falsely reconstructed")
        
        ##############################################################################################################
        exp_actions_list = []
        dones_list = []
        current_step_list = []
        
        if "Ocean" in args.env_name:
            exp_goals_list = []
            routing_locs_list = []
            logistic_locs_list = []
            fuel_left_list = []
            wave_init_info = env.wave_init_info
            dest_pos = env.dest_pos
            agentwise_dest_id = env.agentwise_dest_id
        elif "Fire" in args.env_name:
            perception_locs_list = []
            action_locs_list = []
            fire_locs_list = []

        traj_step_list = []

        # exp_states = []
        # exp_n_step_next_states = []
        # exp_n_step_rewards = []
        exp_success_list = []
        
        while True:
            exp_policy.eval()
            policy.eval()
            
            exp_state, exp_info, current_step = env.convert_to_expert_env_info()
            exp_env.take_env_info(exp_info)

            # exp_state_debug = exp_env.get_exp_state()
            # print(np.array_equal(exp_state_debug, exp_state))

            # if not np.array_equal(exp_state_debug, exp_state):
            #      raise TypeError("errors")

            if args.query_every_step:
                keep = 1
            else:
                keep = args.keep_teacher

            ####################
            # if current_step == 63 or current_step == 50 or current_step == 10 or current_step == 80:
            #     print(f"see_episode_{i}_step_{current_step}")
            #     dummy_env.log_dir = args.log_dir + f"/DAgger_exp_rollout/thread_{thread_id}/episode_{i}/start_step_{current_step}"
            #     dummy_env.render_save = True
            # else:
            #     dummy_env.render_save = False

            # if plot:
            #     dummy_env.log_dir = args.log_dir + f"/DAgger_exp_rollout/thread_{thread_id}/episode_{i}/start_step_{current_step}"
            #     dummy_env.render_save = True
            
            # if epoch == 1:
            #     dummy_env.log_dir = args.log_dir + f"/DAgger_exp_rollout/thread_{thread_id}/episode_{i}/start_step_{current_step}"
            #     dummy_env.render_save = True
            ####################

            # Need to convert high-level actions from exp_policy to low-level actions
            if current_step % keep == 0:
                if isinstance(exp_state, list):
                    exp_state = [torch.from_numpy(np.array(exp_state[0])).float().to(device), 
                                 torch.from_numpy(np.array(exp_state[1])).float().to(device)]            
                else:
                    exp_state = torch.from_numpy(np.array(exp_state)).to(dtype=torch.float32, device=device)
                
                _, high_level_actions, *others = exp_policy(exp_state, True)
                # _, high_level_actions, *others = exp_policy(exp_state)
                
                #############
                # prev_value_1, high_level_actions_1, *others = exp_policy(exp_state, True)
                # dummy_env.take_env_info(exp_info)
                # exp_state_next, reward_1, *others = dummy_env.step(high_level_actions_1)
                # if isinstance(exp_state_next, list):
                #     exp_state_next = [torch.from_numpy(np.array(exp_state_next[0])).float().to(device), 
                #                     torch.from_numpy(np.array(exp_state_next[1])).float().to(device)]            
                # else:
                #     exp_state_next = torch.from_numpy(np.array(exp_state_next)).to(dtype=torch.float32, device=device)
                # value_1, _, *others = exp_policy(exp_state_next, True)

                # prev_value_2, high_level_actions_2, *others = exp_policy_second(exp_state, True)
                # dummy_env.take_env_info(exp_info)
                # exp_state_next, reward_2, *others = dummy_env.step(high_level_actions_2)
                # if isinstance(exp_state_next, list):
                #     exp_state_next = [torch.from_numpy(np.array(exp_state_next[0])).float().to(device), 
                #                     torch.from_numpy(np.array(exp_state_next[1])).float().to(device)]            
                # else:
                #     exp_state_next = torch.from_numpy(np.array(exp_state_next)).to(dtype=torch.float32, device=device)
                # value_2, _, *others = exp_policy_second(exp_state_next, True)

                # advantage_1 = torch.from_numpy(reward_1) + 0.9* value_1 - prev_value_1
                # advantage_2 = torch.from_numpy(reward_2) + 0.9* value_2 - prev_value_2
                
                # # if advantage_1 > advantage_2:
                # #     high_level_actions = high_level_actions_1
                # # else:
                # #     high_level_actions = high_level_actions_2
                # high_level_actions = high_level_actions_1
                ################3

                # Additional aggregation for MARWIL
                if args.use_MARWIL or args.rollout_additional_steps:

                    # assert not (args.use_MARWIL and args.rollout_additional_steps)

                    exp_high_level_actions = high_level_actions
                    temp_exp_rewards = []
                    # exp_states.append(exp_info)
                    dummy_env.take_env_info(exp_info)

                    # if args.use_MARWIL:
                    #     additional_steps = args.args.num_steps_MARWIL
                    # elif args.rollout_additional_steps:
                    #     additional_steps = args.num_additional_steps

                    if args.rollout_additional_steps:
                        additional_steps = args.num_additional_steps
                    
                    for k in range(additional_steps):
                        exp_state, exp_reward, exp_done, exp_info, _ = dummy_env.step(exp_high_level_actions)
                        temp_exp_rewards.append(exp_reward)

                        if exp_done == True:
                            if exp_info['Success']:
                                success_flag = True
                                exp_success_list.append(True)
                            else:
                                # this variable might not be accurate when using small number of forward steps
                                success_flag = False
                                exp_success_list.append(False)  
                            break

                        if isinstance(exp_state, list):
                            exp_state = [torch.from_numpy(np.array(exp_state[0])).float().to(device), 
                                         torch.from_numpy(np.array(exp_state[1])).float().to(device)]            
                        else:
                            exp_state = torch.from_numpy(np.array(exp_state)).to(dtype=torch.float32, device=device)
                        
                        _, exp_high_level_actions, *others = exp_policy(exp_state, True)

                        ################
                        # prev_value_1, high_level_actions_1, *others = exp_policy(exp_state, True)
                        # dummy_env.take_env_info(exp_info)
                        # exp_state_next, reward_1, *others = dummy_env.step(high_level_actions_1)
                        # if isinstance(exp_state_next, list):
                        #     exp_state_next = [torch.from_numpy(np.array(exp_state_next[0])).float().to(device), 
                        #                     torch.from_numpy(np.array(exp_state_next[1])).float().to(device)]            
                        # else:
                        #     exp_state_next = torch.from_numpy(np.array(exp_state_next)).to(dtype=torch.float32, device=device)
                        # value_1, _, *others = exp_policy(exp_state_next, True)

                        # prev_value_2, high_level_actions_2, *others = exp_policy_second(exp_state, True)
                        # dummy_env.take_env_info(exp_info)
                        # exp_state_next, reward_2, *others = dummy_env.step(high_level_actions_2)
                        # if isinstance(exp_state_next, list):
                        #     exp_state_next = [torch.from_numpy(np.array(exp_state_next[0])).float().to(device), 
                        #                     torch.from_numpy(np.array(exp_state_next[1])).float().to(device)]            
                        # else:
                        #     exp_state_next = torch.from_numpy(np.array(exp_state_next)).to(dtype=torch.float32, device=device)
                        # value_2, _, *others = exp_policy_second(exp_state_next, True)

                        # advantage_1 = torch.from_numpy(reward_1) + 0.9* value_1 - prev_value_1
                        # advantage_2 = torch.from_numpy(reward_2) + 0.9* value_2 - prev_value_2
                        
                        # # if advantage_1 > advantage_2:
                        # #     exp_high_level_actions = high_level_actions_1
                        # # else:
                        # #     exp_high_level_actions = high_level_actions_2
                        # exp_high_level_actions = high_level_actions_1

                        # dummy_env.take_env_info(exp_info)
                        ##############

                    # exp_n_step_rewards.append(temp_exp_rewards)    

                    # if exp_done == True:
                    #     exp_n_step_next_states.append(None)
                    # else:
                    #     exp_n_step_next_states.append(exp_info)
                
                if not exp_info['Success']:
                    suboptimal_demo_count += 1
                    if current_step <= args.off_policy_rollout_mark_limit:
                        if args.use_suboptimal_point:
                            sub_optimal_demo_traj_step.append([new_itraj, current_step])

                        if plot:
                            log_entries.append("id {0}, episode {1}, step {2}, rewards {3}".format(
                                thread_id, i, current_step, np.sum(temp_exp_rewards)
                            ))                    
                demo_count += 1

                        

            else:
                # exp_n_step_rewards.append(None)
                # exp_n_step_next_states.append(None)
                # exp_states.append(None)
                exp_success_list.append(None) 

            _, _, _, _, bc_info = exp_env.step(high_level_actions)
            exp_actions = bc_info["Dec_Act_List"][0]

            if "Ocean" in args.env_name:
                exp_goals = bc_info["Dec_Goal_List"][0]
                routing_locs_list.append(env.routing_loc.copy())
                logistic_locs_list.append(env.logis_loc.copy())
                fuel_left_list.append(env.fuel_left.copy())
            elif "Fire" in args.env_name:
                perception_locs_list.append(env.predator_loc.copy())
                action_locs_list.append(env.predator_capture_loc.copy())
                fire_locs_list.append(env.fire_loc.copy())

            current_step_list.append(env.current_step)
            current_step = env.current_step # pre designated this because it will chage after step
            
            g = graph.build_hetgraph(share_obs)
            actions, _, rnn_states, rnn_obs, _, *others, = policy(obs, None, rnn_states,
                                                           rnn_obs, masks, available_actions,
                                                           deterministic=True, graph=g)

            ##########
            # with torch.profiler.profile() as prof:
            #     actions, _, rnn_states, rnn_obs, _, _ = policy(obs, None, rnn_states,
            #                                                 rnn_obs, masks, available_actions,
            #                                                 deterministic=True, graph=g)
            # print(prof.key_averages().table(sort_by="cpu_time_total"))
            #########

            rnn_states = np.array(_t2n(rnn_states))
            rnn_obs = np.array(_t2n(rnn_obs))
            actions = np.array(_t2n(actions)).squeeze()

            obs, share_obs , _, reward, done, success, _ = env.step(actions)
            rewards += reward
            steps += 1

            if args.filter_exp_query:
                traj_step_list.append([new_itraj, current_step, not np.array_equal(exp_actions, actions), success_flag])
            else:
                traj_step_list.append([new_itraj, current_step, not np.array_equal(exp_actions, actions), True])

            exp_actions_list.append(exp_actions)
            
            if "Ocean" in args.env_name:
                exp_goals_list.append(exp_goals)

                    
            # if not exp_info['Success']:
            #     suboptimal_demo_count += 1
            #     sub_optimal_demo_traj_step.append([new_itraj, current_step])    
            # demo_count += 1

                
                # if np.sum(temp_exp_rewards) < 10:
                #     log_entries.append("id {0}, episode {1}, step {2}, rewards {3}".format(
                #         thread_id, i, current_step, np.sum(temp_exp_rewards)
                #     ))


            ##########################
            # 20x20
            # if 4 in exp_actions[:6]:
            #     idle_count +=1
            # else:
            #     act_count += 1
            # 10x10
            # if 4 in exp_actions[:3]:
            #     idle_count +=1
            # else:
            #     act_count += 1
            ##########################    


            if done:
                dones_list.append(True)

                if "Ocean" in args.env_name:
                    tau = dict(
                        Wave_Init_Info = wave_init_info,
                        Dest_Pos = dest_pos,
                        Agentwise_Dest_Id = agentwise_dest_id,
                        Routing_Locs = routing_locs_list,
                        Logistic_Locs = logistic_locs_list,
                        Fuel_Left = fuel_left_list,
                        Act_List = exp_actions_list,
                        Goal_List = exp_goals_list,
                        Dones_List = dones_list,
                        Current_Step = current_step_list,
                        # Exp_State = exp_states,
                        # Exp_N_Step_Rewards = exp_n_step_rewards,
                        # Exp_N_Step_Next_State = exp_n_step_next_states,
                        Exp_Success_List = exp_success_list,
                        traj_step_list = traj_step_list
                    )
                elif "Fire" in args.env_name:
                    tau = dict(
                        Perception_Locs = perception_locs_list,
                        Action_Locs = action_locs_list,
                        Fire_Locs = fire_locs_list,
                        Act_List = exp_actions_list,
                        Dones_List = dones_list,
                        Current_Step = current_step_list,
                        # Exp_State = exp_states,
                        # Exp_N_Step_Rewards = exp_n_step_rewards,
                        # Exp_N_Step_Next_State = exp_n_step_next_states,
                        Exp_Success_List = exp_success_list,
                        traj_step_list = traj_step_list
                    )


                traj_step_dict[new_itraj] = traj_step_list

                fname = '{}/trajectory_{}.pkl'.format(args.data_collect_dir, new_itraj)
                saveObject(tau, fname)

                if thread_id>=0:
                    process_info = 'DAgger_Epoch_{}_Thread_{}: {}/{}, Steps:{}, Success:{}, Itraj: {}, suboptimal_demo: {}'.format(epoch, thread_id, query_count, num_query, steps, success, new_itraj, round(suboptimal_demo_count/demo_count,2))
                    # list_a = [i for i in sub_optimal_demo_traj_step]
                    print(process_info)
                new_itraj += 1

                break
            else:
                dones_list.append(False)

        if plot:
            with open(os.path.join(logger_path,'ood_sates.txt'), 'a') as f:
                for entry in log_entries:
                    f.write(entry + '\n')
                     

    ############
    # sum = idle_count + act_count
    # print(f"idle_ratio: {idle_count/sum} and act_ratio:{act_count/sum}")
    # print(f"total sum: {sum}")            
    #############

    return new_itraj -1, round(suboptimal_demo_count / demo_count, 2)

# @torch.no_grad()
def log_debug(exp_policy, exp_env, log_probs, actions, values, PCA_dict, KDE_dict):
    feat_P_1 = PCA_dict["P_1"].transform(exp_policy.exp_features_P_1)
    feat_P_2 = PCA_dict["P_2"].transform(exp_policy.exp_features_P_2)
    feat_A = PCA_dict["A"].transform(exp_policy.exp_features_A)

    prob_P_1 = KDE_dict["P_1"](feat_P_1.T)
    prob_P_2 = KDE_dict["P_2"](feat_P_2.T)
    prob_A = KDE_dict["A"](feat_A.T)


    # feat_raw_P_1 = PCA_raw_dict["P_1"].transform(exp_policy.exp_features_raw_P_1)
    # feat_raw_P_2 = PCA_raw_dict["P_2"].transform(exp_policy.exp_features_raw_P_2)
    # feat_raw_A = PCA_raw_dict["A"].transform(exp_policy.exp_features_raw_A)

    # prob_raw_P_1 = KDE_raw_dict["P_1"](feat_raw_P_1.T)
    # prob_raw_P_2 = KDE_raw_dict["P_2"](feat_raw_P_2.T)
    # prob_raw_A = KDE_raw_dict["A"](feat_raw_A.T)
    
    feat_global = PCA_dict["global"].transform(exp_policy.exp_global_feature)
    prob_global = KDE_dict["global"](feat_global.T)

    feat_P_1 = feat_P_1.reshape(6,4,2)
    feat_P_2 = feat_P_2.reshape(6,1,2)
    feat_A = feat_A.reshape(4,6,2)

    prob_P_1 =  prob_P_1.reshape(6,4,1)
    prob_P_2 = prob_P_2.reshape(6,1,1)
    prob_A = prob_A.reshape(4,6,1)


    # x, z_mu, z_logvar, x_z = context_model(check(exp_policy.exp_global_feature))
    # recon, _ = context_model.loss(x, z_mu, z_logvar, x_z)
    # p_x_z = context_model.p_x_given_z(x, z_mu)

    # recon = recon.item()


    # prob_raw_P_1 =  prob_raw_P_1.reshape(6,4,1)
    # prob_raw_P_2 = prob_raw_P_2.reshape(6,1,1)
    # prob_raw_A = prob_raw_A.reshape(4,6,1)

    # log_probs = check(log_probs).to("cpu")

    probs = torch.exp(log_probs)

    routing_probs = probs[:len(actions[0].flatten())].view(-1,5)
    logis_probs = probs[len(actions[0].flatten()):].view(-1,6)

    combined_file_path = os.path.join(exp_env.log_dir, 'videos/thread1000', f'episode{exp_env.episode_num - 1}', 'probs_log.txt')
    os.makedirs(os.path.dirname(combined_file_path), exist_ok=True)

    def save_tensor_with_step(tensor, step, label, file_path):
        with open(file_path, 'a') as f:
            for row in tensor:
                row_str = ' '.join(f'{val.item():.3f}' for val in row)
                # row_str = '\n'.join(' '.join(f'{val.item():.3f}' for val in sub_row) for sub_row in row)
                f.write(f"Step {step} [{label}]: {row_str}\n")

    def save_tensor_with_step_multi(tensor, step, label, file_path):
        with open(file_path, 'a') as f:
            for row in tensor:
                # row_str = ' '.join(f'{val.item():.3f}' for val in row)
                row_str = '\n'.join(' '.join(f'{val.item():.3f}' for val in sub_row) for sub_row in row)
                f.write(f"Step {step} [{label}]: {row_str}\n")
    
    save_tensor_with_step(routing_probs, exp_env.current_step +1, 'Routing', combined_file_path)
    save_tensor_with_step(logis_probs, exp_env.current_step +1, 'Logis', combined_file_path)
    save_tensor_with_step(values.view(-1,1), exp_env.current_step +1, 'Value', combined_file_path)
    with open(combined_file_path, 'a') as f:
        f.write(f"Step {exp_env.current_step +1} [{'global Feat'}]: {feat_global}\n")
    with open(combined_file_path, 'a') as f:
        f.write(f"Step {exp_env.current_step +1} [{'global prob'}]: {prob_global}\n")

    # with open(combined_file_path, 'a') as f:
    #     f.write(f"Step {exp_env.current_step +1} [{'reconstruction error'}]: {recon}\n")
    # with open(combined_file_path, 'a') as f:
    #     f.write(f"Step {exp_env.current_step +1} [{'p_x_z'}]: {p_x_z}\n")
    # with open(combined_file_path, 'a') as f:
    #     f.write(f"Step {exp_env.current_step +1} [{'z_mu'}]: {z_mu}\n")

    save_tensor_with_step_multi(feat_P_1, exp_env.current_step +1, 'Routing Feat 1', combined_file_path)
    save_tensor_with_step_multi(feat_P_2, exp_env.current_step +1, 'Routing Feat 2', combined_file_path)
    save_tensor_with_step_multi(feat_A, exp_env.current_step +1, 'Logistic Feat', combined_file_path)
    save_tensor_with_step_multi(prob_P_1, exp_env.current_step +1, 'Routing Feat 1 Prob', combined_file_path)
    save_tensor_with_step_multi(prob_P_2, exp_env.current_step +1, 'Routing Feat 2 Prob', combined_file_path)
    save_tensor_with_step_multi(prob_A, exp_env.current_step +1, 'Logistic Feat Prob', combined_file_path)

    # save_tensor_with_step(feat_raw_P_1, exp_env.current_step +1, 'Routing Feat raw_1', combined_file_path)
    # save_tensor_with_step(feat_raw_P_2, exp_env.current_step +1, 'Routing Feat raw_2', combined_file_path)
    # save_tensor_with_step(feat_raw_A, exp_env.current_step +1, 'Logistic Feat raw', combined_file_path)
    # save_tensor_with_step(prob_raw_P_1, exp_env.current_step +1, 'Routing Feat raw_1 Prob', combined_file_path)
    # save_tensor_with_step(prob_raw_P_2, exp_env.current_step +1, 'Routing Feat raw_2 Prob', combined_file_path)
    # save_tensor_with_step(prob_raw_A, exp_env.current_step +1, 'Logistic Feat raw Prob', combined_file_path)      
        