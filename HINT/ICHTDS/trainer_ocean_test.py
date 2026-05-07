from collections import deque
from ENV.environment_ocean import create_env

import numpy as np
import torch
import torch.nn as nn
import time
import dgl

from ICHTDS.model import build_teacher_model
from ICHTDS.off_policy_training_util import Off_Policy_Player
from ICHTDS.off_policy_direct_training_util import Off_Policy_Direct_Player
from ICHTDS.replaybuffer import TotalReplayBuffer, ReplayBuffer
from ICHTDS.build_graph import build_graph
from ICHTDS.share_array import get_shared_array
from ICHTDS.rollout_policy_test import rollout_policy_DAgger, rollout_policy, rollout_expert_policy
from tensorboardX import SummaryWriter
import os

from HiTMAC.utils import _t2n, loadObject, check

class Trainer(object):
    # def __init__(self, args, policy, exp_policy, env, traj_step_dict, traj_step_keys):
    def __init__(self, args, policy, exp_policy, exp_policy_MARWIL, exp_optimizer, exp_low_level_policy, 
                 traj_step_dict, traj_step_keys, teacher_training_iters, sub_optimal_demo_traj_step, exp_feats, expert_data, KDE_dict, PCA_dict):        
        self.args = args
        self.policy = policy
        self.training_policy = None
        self.exp_policy = exp_policy
        self.exp_policy_MARWIL = exp_policy_MARWIL
        self.exp_optimizer = exp_optimizer
        self.exp_low_level_policy = exp_low_level_policy

        self.id = None
        # self.wave_info = None
        self.n_rollout_threads = args.n_rollout_threads

        self.wave_info = get_shared_array('wave_info')

        self.env = create_env(args.student_env, args, rank=1000)
        self.env.whole_intensity_data = self.wave_info

        self.traj_step_dict = traj_step_dict
        self.traj_step_keys = traj_step_keys
        self.sub_optimal_demo_traj_step= sub_optimal_demo_traj_step

        self.num_agents = args.num_A + args.num_P
        self.batch_size = self.args.batch_size_per_thread
        
        self.total_batch_size = self.args.batch_size_per_thread * self.args.num_threads
        
        self.dummy_env = create_env(args.teacher_env, args, rank=1000)
        self.dummy_env.whole_intensity_data = self.wave_info
        self.dummy_env.keep = self.args.keep_teacher
        # self.dummy_env.whole_intensity_data = get_shared_array('wave_info')

        # self.dummy_env = create_env(args.env, args)

        self.exp_env = create_env(self.args.teacher_env, self.args, rank=1000)
        self.exp_env.whole_intensity_data = self.wave_info
        
        self.exp_base_env = create_env('Ocean-het-v1', self.args, rank=1000)
        self.exp_base_env.whole_intensity_data = self.wave_info

        # evluation env
        self.eval_exp_env = create_env(self.args.teacher_env, self.args, rank = 1000)
        self.eval_exp_env.whole_intensity_data = self.wave_info
        

        self.eval_env = create_env(self.args.student_env, self.args, rank = 1000) # todo
        self.eval_env.whole_intensity_data = self.wave_info

        # self.params = [p for p in self.policy.actor.parameters()]
        if self.args.use_Async_Training:
            self.exp_indi_policy = build_teacher_model(self.exp_env.observation_space, self.exp_env.action_space, self.args, device=self.args.device_cpu)
            self.exp_params = [p for p in self.exp_indi_policy.parameters()]
        else:
            self.exp_indi_policy = None
            self.exp_params = [p for p in self.exp_policy.parameters()]
            
        self.buffer = ReplayBuffer(self.args,
                                   self.batch_size,
                                   self.num_agents, 
                                   self.env.observation_space[0], 
                                   self.env.share_observation_space[0], 
                                   self.env.action_space[0],
                                   self.exp_env.observation_space,
                                   store_graph = False)
        
        # data queue for expert data distribution
        self.exp_feats = exp_feats
        self.expert_data = expert_data
        self.KDE_dict = KDE_dict
        self.PCA_dict = PCA_dict
        
        self.off_player = Off_Policy_Direct_Player(self.args, self.exp_policy,
                                                    self.exp_low_level_policy, self.exp_optimizer, self.exp_params,
                                                    self.policy, self.exp_env, self.env, self.exp_indi_policy, self.KDE_dict, self.PCA_dict)


        self.ce_loss = nn.CrossEntropyLoss(size_average=True)
        self.bce_loss = nn.BCELoss(reduction='mean')
        self.mse_loss = nn.BCELoss(reduction='mean')
        # self.bce_loss_1 = nn.BCELoss(reduction='sum')
         
        self.graphs = [None for _ in range(self.args.batch_size_per_thread)]

        if self.args.use_MARWIL:
            self.moving_average_sqd_adv_norm = torch.tensor(self.args.moving_average_sqd_adv_norm_start).to(dtype=torch.float32, device=self.args.device_gpu)
    
        self.teacher_train_episode_count = 0
        self.sub_optimal_point_index = 0

        # self.writer= SummaryWriter(os.path.join(self.args.log_dir, 'individual')) # this line makes directory if it does not exist

        # teacher training iters
        self.teacher_training_iters = teacher_training_iters
        

    def set_up_seed(self):
        self.exp_env.seed(self.args.exp_seed + 1000* self.id, self.args.seed_on_exp_env)
        self.env.seed(self.args.exp_seed + 1000* self.id, self.args.seed_on_exp_env)
        self.dummy_env.seed(self.args.exp_seed + 1000* self.id, self.args.seed_on_exp_env)

        self.eval_exp_env.seed(self.args.test_seed + self.args.seed + self.id*1000, self.args.seed_on_test_env)
        self.eval_env.seed(self.args.test_seed + self.args.seed + self.id*1000, self.args.seed_on_test_env)


    def initiation(self):
        self.traj_step_queue = [] 
        traj_keys = self.traj_step_keys[f'thread_{self.id}']
        for key in traj_keys:
            self.traj_step_queue.extend(self.traj_step_dict[key])
        
        self.demo_sublists = self.divide_samples(self.batch_size)
        self.prev_itraj = -1
        
        if self.id == 0:
            self.total_buffer = TotalReplayBuffer(self.args,
                                             self.total_batch_size,
                                             self.num_agents, 
                                             self.env.observation_space[0], 
                                             self.env.share_observation_space[0], 
                                             self.env.action_space[0],
                                             self.exp_env.observation_space,
                                             self.args.num_threads)

    def initiation_teacher(self):
        self.off_player.id = self.id
        self.teacher_train_episode_count = 0
        self.sub_optimal_point_index = 0    
    
    
    def divide_samples(self, batch_size):
        count_flags = (np.array(self.traj_step_queue)[:, 2] == True) & (np.array(self.traj_step_queue)[:, 3] == True)
        num_flag_true = np.count_nonzero(count_flags == True)
        # num_flag_false = np.count_nonzero(count_flags == False)
        sample_count = num_flag_true

        iters, remainder = divmod(sample_count, batch_size)
        count = 0

        demo_sublists = deque()

        for iter in range(iters):
            demo_sublist = deque()
            batch_count = 0

            while True:
                demo_sublist.append(self.traj_step_queue[count])

                if count_flags[count]:
                    batch_count += 1
                else:
                    batch_count += 0

                count += 1
                if batch_count  == batch_size:
                    demo_sublists.append(demo_sublist)
                    break
        return demo_sublists    


    def run_batch(self, iter_epoch):
        iter, epoch = iter_epoch
        # t0 = time.time()
        self.demo_sublist = self.demo_sublists[iter]
        temp_batch_size = len(self.demo_sublist)
        self.temp_buffer = ReplayBuffer(self.args,
                                        temp_batch_size,
                                        self.num_agents, 
                                        self.env.observation_space[0], 
                                        self.env.share_observation_space[0], 
                                        self.env.action_space[0],
                                        self.exp_env.observation_space,
                                        store_graph = True)
        
        if iter > 0:
            self.buffer.after_update()
            self.transfer_before_update()

        for step in range(temp_batch_size):
            # load trajectory info
            itraj, traj_step, _, _ = self.demo_sublist[step]
            if itraj != self.prev_itraj:
                self.load_trajectory(itraj, epoch)
            # warm up
            self.warm_up(step, traj_step, itraj)
            # collect data
            data = self.collect(step)
            # Insert data
            self.insert(data, traj_step)

            self.prev_itraj = itraj 

        # if temp_batch_size == self.batch_size:
        #     self.buffer = self.temp_buffer
        #     # self.transfer_buffer(temp_batch_size, self.batch_size)
        # else:
        #     self.transfer_buffer(temp_batch_size, self.batch_size)
        self.transfer_buffer(temp_batch_size, self.batch_size)
        
        return self.buffer
    
    def run_train_teacher_async(self, total_episode, use_suboptimal_point):
        first_run = True

        while self.teacher_train_episode_count < total_episode:
            if not use_suboptimal_point:
                if first_run or self.off_player.done:
                    self.off_player.reset()
                    t0 = time.time()
                first_run = False

                self.off_player.run()
                loss_dict = self.off_player.train()

                if self.off_player.done:
                    self.teacher_train_episode_count += 1
                    self.teacher_training_iters[self.id] = self.teacher_train_episode_count
                    print(f"""Teacher_Training_Thread_{self.id}_{self.teacher_train_episode_count}/{total_episode}, 
                    Time: {time.time()-t0}s
                    exp_policy_training_loss: {loss_dict.get("exp_policy_loss", "N/A")}, 
                    exp_value_training_loss: {loss_dict.get("exp_value_loss", "N/A")}, 
                    exp_avg_entropies: {loss_dict.get("exp_entropies", "N/A")}""")
            else:
                num_sub_optimal_points_per_thread = len(self.sub_optimal_demo_traj_step) // self.args.num_threads_interactive_training
                num_episode_per_thread = self.args.num_episode_interactive_training// self.args.num_threads_interactive_training

                if num_sub_optimal_points_per_thread < num_episode_per_thread:
                    num_episode_per_thread = num_sub_optimal_points_per_thread
                    
                if first_run or self.off_player.done:
                    sub_optimal_traj, sub_optimal_step = self.sub_optimal_demo_traj_step[self.id * num_episode_per_thread + self.teacher_train_episode_count]
                    self.off_player.reset_direct(sub_optimal_traj, sub_optimal_step)
                    t0 = time.time()
                first_run = False

                self.off_player.run()
                loss_dict = self.off_player.train()

                if self.off_player.done:
                    self.teacher_train_episode_count += 1
                    self.teacher_training_iters[self.id] = self.teacher_train_episode_count
                    print(f"""Teacher_Training_Thread_{self.id}_{self.teacher_train_episode_count}/{total_episode}, 
                    Time: {time.time()-t0}s
                    exp_policy_training_loss: {loss_dict.get("exp_policy_loss", "N/A")}, 
                    exp_value_training_loss: {loss_dict.get("exp_value_loss", "N/A")}, 
                    exp_avg_entropies: {loss_dict.get("exp_entropies", "N/A")}""")

        return loss_dict, True, self.teacher_train_episode_count


    def run_train_teacher(self, first_run, use_suboptimal_point):
        # self.sub_optimal_demo_traj_step = [[122, 70], [120, 60], [120, 120], [122, 110], [121, 180], [122, 100], [120, 190], 
        #                                    [120, 180], [120, 70], [122, 60], [120, 130], [122, 80], [121, 40], [122, 50], 
        #                                    [120, 40], [120, 150], [122, 120], [122, 0], [121, 140], [122, 90], [121, 160], 
        #                                    [121, 90], [120, 50], [121, 130], [121, 70], [120, 140], [121, 60], [120, 20], 
        #                                    [120, 80], [121, 80], [120, 160], [121, 50], [120, 170], [120, 110], [120, 100], 
        #                                    [121, 190],[122, 130], [120, 30], [120, 90], [120, 10], [121, 150], [121, 170], [121, 30]]

        # self.sub_optimal_demo_traj_step = [[230, 0], [220, 10], [220, 20], [220, 30], [230, 50], [220, 40], [230, 60], [230, 70], 
        #                                    [220, 50], [230, 80], [220, 60], [230, 90], [220, 70], [230, 100], [220, 80], [230, 110], 
        #                                    [220, 90], [230, 120], [220, 100], [230, 130], [220, 110], [220, 120], [220, 130], [220, 140], 
        #                                    [220, 150], [220, 160], [220, 170], [220, 180], [220, 190], [221, 30], [221, 40], [221, 50], [221, 60], 
        #                                    [221, 70], [221, 80], [221, 90], [221, 130], [221, 140], [221, 150], [221, 160], [221, 170], [221, 180], 
        #                                    [221, 190], [234, 20], [234, 50], [223, 50], [224, 10], [224, 20], [224, 30], [224, 40], [225, 40], [235, 50], 
        #                                    [235, 60], [225, 50], [235, 70], [225, 60], [225, 70], [225, 80], [225, 90], [225, 100], [236, 30], [225, 110], 
        #                                    [225, 120], [225, 130], [225, 140], [225, 150], [225, 160], [225, 170], [225, 180], [225, 190], [226, 20], [237, 70], 
        #                                    [237, 80], [237, 90], [237, 110], [237, 120], [237, 130], [237, 140], [237, 150], [228, 20], [237, 160], [228, 30], 
        #                                    [237, 170], [237, 180], [228, 40], [237, 190], [238, 180], [238, 190], [239, 0]]

        # self.sub_optimal_demo_traj_step = [[225, 20], [225, 30], [225, 40], [225, 50], [225, 60], [225, 70], [225, 80], [225, 90], [225, 100], [225, 110], [225, 120], [225, 130], 
        #                                    [225, 140], [225, 150], [225, 160], [225, 170], [225, 180], [225, 190]]
        
    

        if not use_suboptimal_point:
            if first_run or self.off_player.done:
                self.off_player.reset()

            self.off_player.run()
            loss_dict = self.off_player.train()

            if self.off_player.done:
                self.sub_optimal_point_index += 1

            return loss_dict, self.off_player.done, self.sub_optimal_point_index
        
        else:
            num_sub_optimal_points_per_thread = len(self.sub_optimal_demo_traj_step) // self.args.num_threads_interactive_training
            num_episode_per_thread = self.args.num_episode_interactive_training// self.args.num_threads_interactive_training

            if num_sub_optimal_points_per_thread < num_episode_per_thread:
                num_episode_per_thread = num_sub_optimal_points_per_thread
                
            if first_run or self.off_player.done:
                # num_query_per_thread = self.args.num_expert_query // self.args.num_threads
                # new_itraj = self.args.trajs_Buffer + (self.id * num_query_per_thread) + (epoch * self.args.num_expert_query)
                sub_optimal_traj, sub_optimal_step = self.sub_optimal_demo_traj_step[self.id * num_episode_per_thread + self.sub_optimal_point_index]
                self.off_player.reset_direct(sub_optimal_traj, sub_optimal_step)
                # self.sub_optimal_point_index += 1

            self.off_player.run()
            loss_dict = self.off_player.train()

            if self.off_player.done:
                self.sub_optimal_point_index += 1

            return loss_dict, self.off_player.done, self.sub_optimal_point_index

                
    def dataset_aggregation(self, epoch):

        num_query_per_thread = self.args.num_expert_query // self.args.num_threads
        new_itraj = self.args.trajs_Buffer + (self.id * num_query_per_thread) + (epoch * self.args.num_expert_query)

        new_itraj, suboptimal_demo_rate = rollout_policy_DAgger(self.args, epoch, num_query_per_thread, new_itraj, self.traj_step_dict, self.sub_optimal_demo_traj_step,
                                                                self.env, self.exp_env, self.dummy_env, self.policy.actor, self.exp_policy, self.exp_policy_MARWIL,
                                                                self.args.device_cpu, plot=self.args.DAgger_plot, thread_id = self.id)
        return new_itraj, suboptimal_demo_rate


    def transfer_before_update(self):
        """Copy last timestep data to first index. Called after update to model."""
        self.temp_buffer.rnn_states[0] = self.buffer.rnn_states[-1].copy()
        self.temp_buffer.rnn_obs[0] = self.buffer.rnn_obs[-1].copy()
        self.temp_buffer.masks[0] = self.buffer.masks[-1].copy()
        self.temp_buffer.bad_masks[0] = self.buffer.bad_masks[-1].copy()
        self.temp_buffer.active_masks[0] = self.buffer.active_masks[-1].copy()
        self.temp_buffer.available_actions[0] = self.buffer.available_actions[-1].copy()

    def load_trajectory(self, itraj, epoch):
        fname = '{}/trajectory_{}.pkl'.format(self.args.data_collect_dir, itraj)
        tau = loadObject(fname)

        self.act_sublist, self.dones_sublist, self.routing_locs_sublist,\
            self.logistic_locs_sublist, self.fuel_left_sublist = \
                tau["Act_List"], tau["Dones_List"], tau["Routing_Locs"],\
                    tau["Logistic_Locs"], tau["Fuel_Left"]
        
        if self.args.use_MARWIL:
            self.exp_n_step_reward_sublist = tau["Exp_N_Step_Rewards"]
            self.exp_n_step_next_state_sublist = tau["Exp_N_Step_Next_State"]
            self.exp_state_sublist = tau["Exp_State"]


        #################################################
        # temporary code until we recollect demo dataset
        if self.args.filter_exp_query:
            assert self.args.num_steps_MARWIL > 5 # it could be changed, it is just a commonly used forward steps in my experiments
            if itraj < self.args.trajs_Buffer:
                if self.args.query_every_step:
                    self.exp_success_sublist = [True for _ in range(len(self.act_sublist))]
                else:
                    self.exp_success_sublist = [True if k % self.args.keep_teacher == 0 else None for k in range(len(self.act_sublist))]
            else:    
                self.exp_success_sublist = tau["Exp_Success_List"]
                if self.args.query_every_step:
                    assert None not in self.exp_success_sublist

        #################################################       

        self.agentwise_dest_id, self.dest_pos, self.wave_init_info = tau["Agentwise_Dest_Id"], tau["Dest_Pos"], tau["Wave_Init_Info"]

        self.dones_sublist = np.array(self.dones_sublist)
            


    def warm_up(self, step, traj_step, itraj):
        routing_locs, logistic_locs, fuel_left, act = self.routing_locs_sublist[traj_step], self.logistic_locs_sublist[traj_step], self.fuel_left_sublist[traj_step], self.act_sublist[traj_step]
    
        wave_info, dest_pos, agentwise_dest_id = self.wave_init_info, self.dest_pos, self.agentwise_dest_id
        # t0 = time.time()
        
        share_obs, obs = self.dummy_env.reconstruct_timesteps(routing_locs, logistic_locs, fuel_left, wave_info, dest_pos, agentwise_dest_id, traj_step)
        # print(f"time for reconstruction:{time.time() - t0}")            
        flag = self.demo_sublist[step][2] and self.demo_sublist[step][3]

        self.temp_buffer.share_obs[step] = np.expand_dims(share_obs.copy(), axis = 0)
        self.temp_buffer.obs[step] = np.expand_dims(obs.copy(), axis = 0)
        self.temp_buffer.actions[step] = act.copy().reshape(1, -1, 1)
        self.temp_buffer.flags[step] = flag

        if self.args.use_MARWIL:
            if self.args.query_every_step and (itraj >= self.args.trajs_Buffer):
                exp_traj_step = traj_step
            else:
                exp_traj_step = (traj_step // self.args.keep_teacher) * self.args.keep_teacher    

            self.temp_buffer.exp_n_step_rewards[step] = self.exp_n_step_reward_sublist[exp_traj_step]
            self.temp_buffer.exp_state[step] = self.get_exp_state(self.exp_state_sublist[exp_traj_step])

            if self.exp_n_step_next_state_sublist[exp_traj_step] is not None:
                self.temp_buffer.exp_n_step_next_state[step] = self.get_exp_state(self.exp_n_step_next_state_sublist[exp_traj_step])

            assert self.exp_n_step_reward_sublist[exp_traj_step] is not None
            # assert self.exp_n_step_next_state_sublist[exp_traj_step] is not None

        if self.args.filter_exp_query:
            if self.args.query_every_step and (itraj >= self.args.trajs_Buffer):
                exp_traj_step = traj_step
            else:
                exp_traj_step = (traj_step // self.args.keep_teacher) * self.args.keep_teacher

            self.temp_buffer.exp_success[step] = self.exp_success_sublist[exp_traj_step]    
            
    def get_exp_state(self, info):
        state = self.dummy_env.get_state_from_expert_info(info)
        return state

    def collect_exp_state(self, data_size):
        allocated_data = self.expert_data[self.id*data_size:(self.id+1)*data_size]
        for i in range(len(allocated_data)):
            state = allocated_data[i]

            if isinstance(state, list):
                state = [torch.from_numpy(np.array(state[0])).float().to(self.args.device_cpu), 
                         torch.from_numpy(np.array(state[1])).float().to(self.args.device_cpu)]            
            else:
                state = torch.from_numpy(np.array(state)).to(dtype=torch.float32, device=self.args.device_cpu)
            
            _, _, _, _, _ = self.exp_policy(state)

            exp_features_P_1 = self.exp_policy.exp_features_P_1
            exp_features_P_2 = self.exp_policy.exp_features_P_2
            exp_features_A = self.exp_policy.exp_features_A
            exp_global_feats = self.exp_policy.exp_global_feature


            self.exp_feats['gt_P_1'].put(exp_features_P_1)
            self.exp_feats['gt_P_2'].put(exp_features_P_2)
            self.exp_feats['gt_A'].put(exp_features_A)
            self.exp_feats['gt_global'].put(exp_global_feats) 
            
            progress = (i+1)/len(allocated_data)*100
            # if progress % 10 == 0:
            if not self.args.off_policy_debug:
                print(f"Process {self.id}: {int(progress)}% of data processed.")

        return True

    @torch.no_grad()
    def collect(self, step):
        # for roll-out
        self.policy.actor.eval()
        
        _, _, rnn_state, rnn_obs, all_action_log_probs, graph \
            = self.policy.get_actions_bc(np.concatenate(self.temp_buffer.share_obs[step]),
                                         np.concatenate(self.temp_buffer.obs[step]),
                                         np.concatenate(self.temp_buffer.rnn_states[step]),
                                         np.concatenate(self.temp_buffer.rnn_obs[step]),
                                         np.concatenate(self.temp_buffer.masks[step]),
                                         np.concatenate(self.temp_buffer.available_actions[step]))

       
        rnn_states = np.array(np.split(_t2n(rnn_state), self.n_rollout_threads))
        rnn_obs = np.array(np.split(_t2n(rnn_obs), self.n_rollout_threads))
        all_action_log_probs = np.array(np.split(_t2n(all_action_log_probs), self.n_rollout_threads))
        
        # graph = copy.deepcopy(graph).to(torch.device('cpu'))
        data = rnn_states, rnn_obs, all_action_log_probs, graph
        return data

    def insert(self, data, traj_step):
        rnn_states, rnn_obs, all_action_log_probs, graph = data
        dones = self.dones_sublist[traj_step].copy().reshape(1, -1)
        # dones = self.dones_sublist[step]
        
        dones_env = np.all(dones, axis=1)
        
        if self.args.tensor_obs:
            rnn_states = np.expand_dims(rnn_states, axis=2)
            rnn_obs = np.expand_dims(rnn_obs, axis=2)
            # print('rnn_states, rnn_obs', rnn_states.shape, rnn_obs.shape) # (1, 14, 1, 128), (1, 14, 1, 16)
            rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents * 2,
                                                        self.args.recurrent_N, 128), dtype=np.float32)      
            ### TODOs: Must change this
            rnn_obs[dones_env == True] = np.zeros(((dones_env == True).sum(), (self.args.num_P + self.args.num_A) * 2,
                                                        self.args.recurrent_N, 16), dtype=np.float32)
            ###
        else:
            rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents * 2,
                                                        self.args.recurrent_N, self.args.hidden_size),  dtype=np.float32)
            ### TODOs: Must change this
            rnn_obs[dones_env == True] = np.zeros(((dones_env == True).sum(), (self.args.num_P + self.args.num_A) * 2,
                                                    self.args.recurrent_N, 16), dtype=np.float32)
            ###
    
            

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        # active_masks[dones == True] = np.zeros(((dones == True).sum(), self.num_agents, 1), dtype=np.float32)
        active_masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        
        self.temp_buffer.insert(rnn_states, rnn_obs, masks, active_masks, graph)

    def transfer_buffer(self, temp_batch_size, batch_size):
        count = 0
        for step in range(temp_batch_size):
            if self.temp_buffer.flags[step]:
                self.buffer.share_obs[count] = self.temp_buffer.share_obs[step].copy()
                self.buffer.obs[count] = self.temp_buffer.obs[step].copy()
                self.buffer.actions[count] = self.temp_buffer.actions[step].copy()
                self.buffer.rnn_states[count] = self.temp_buffer.rnn_states[step].copy()
                self.buffer.rnn_obs[count] = self.temp_buffer.rnn_obs[step].copy()
                self.buffer.masks[count] = self.temp_buffer.masks[step].copy()
                self.buffer.active_masks[count] = self.temp_buffer.active_masks[step].copy()
                
                # self.graphs[count] = self.temp_buffer.graphs[step]
                if not self.args.pre_stored_graphs:
                    self.temp_buffer.graphs[step] = self.temp_buffer.graphs[step].shared_memory(f"{self.args.seed}_g_{count + self.id * self.args.batch_size_per_thread}")
                    self.buffer.graphs[count] = count + self.id * self.args.batch_size_per_thread

                if self.args.use_MARWIL:
                    self.buffer.exp_n_step_rewards[count] = self.temp_buffer.exp_n_step_rewards[step].copy()
                    self.buffer.exp_n_step_next_state[count] = self.temp_buffer.exp_n_step_next_state[step].copy()
                    self.buffer.exp_state[count] = self.temp_buffer.exp_state[step].copy()

                if self.args.filter_exp_query:
                    self.buffer.exp_success[count] = self.temp_buffer.exp_success[step].copy() 
            
                count += 1

        self.buffer.rnn_states[batch_size] = self.temp_buffer.rnn_states[temp_batch_size].copy()
        self.buffer.rnn_obs[batch_size] = self.temp_buffer.rnn_obs[temp_batch_size].copy()
        self.buffer.masks[batch_size] = self.temp_buffer.masks[temp_batch_size].copy()
        self.buffer.active_masks[batch_size] = self.temp_buffer.active_masks[temp_batch_size].copy()
        
    def mix_buffer(self):
        self.generator = self.total_buffer.random_sample_generator(num_mini_batch = self.args.num_mini_batch)

    def train_sample(self):
        # temporary
        # self.policy.actor.to(self.args.training_device)
        
        self.training_policy.actor.train()
        
        if self.args.use_MARWIL:
            # Copy the parameters from GPU model to CPU model
            self.exp_policy_MARWIL.load_state_dict(self.exp_policy.state_dict()) 
            self.exp_policy_MARWIL.eval()
        
        sample = next(self.generator)
        loss = self.update(sample)
        
        return loss
    
    def get_MARWIL_loss(self, exp_n_step_rewards_batch, exp_n_step_next_state_batch, exp_state_batch, log_probs, training_device, exp_success_batch = None):

        # advantages_ = torch.zeros(len(exp_n_step_rewards_batch), 1).to(dtype=torch.float32, device=self.args.device)
        # device = training_device
        
        if exp_success_batch is not None:
            adv_mask = (exp_success_batch == True)
            advantages = torch.zeros(adv_mask.sum(), 1).to(dtype=torch.float32, device=training_device)
        else:
            advantages = torch.zeros(len(exp_n_step_rewards_batch), 1).to(dtype=torch.float32, device=training_device)    
        mark = torch.zeros(len(exp_n_step_rewards_batch), 1).to(dtype=torch.float32, device=training_device)
        advantages_squared_mean = torch.zeros(1, 1).to(dtype=torch.float32, device=training_device)
        policy_loss = torch.zeros(1, 1).to(dtype=torch.float32, device=training_device)

        count = 0
        for i, exp_n_step_rewards in enumerate(exp_n_step_rewards_batch):
            # episode is finished
            if np.all(exp_n_step_next_state_batch[i] == 0):
                R = torch.zeros(1, 1).to(dtype=torch.float32, device=training_device)
            # episode is not finished
            else:
                # double check 
                # assert len(exp_n_step_rewards) == self.args.num_steps_MARWIL
                with torch.no_grad():
                    exp_n_step_next_state = check(exp_n_step_next_state_batch[i]).to(dtype=torch.float32, device=training_device)
                    n_step_next_value, *others = self.exp_policy(exp_n_step_next_state)
                R = n_step_next_value

            for j in reversed(range(len(exp_n_step_rewards))):
                R = self.args.gamma_MARWIL * R + exp_n_step_rewards[j].item()

            exp_state = check(exp_state_batch[i]).to(dtype=torch.float32, device=training_device)
            
            with torch.no_grad():
                exp_value, *others = self.exp_policy(exp_state)    

            adv = R - exp_value
            # advantages[i] = adv
            
            if self.args.filter_exp_query:
                if exp_success_batch[i]:
                    mark[i] = 1
                    advantages[count] = adv
                    count += 1
            else:    
                mark[i] = 1
                advantages[count] = adv
                count += 1  

        advantages_squared_mean = torch.mean(torch.pow(advantages, 2.0))
        
        self.moving_average_sqd_adv_norm = (
                self.args.moving_average_sqd_adv_norm_update_rate * (advantages_squared_mean.detach() - self.moving_average_sqd_adv_norm)
                + self.moving_average_sqd_adv_norm
                )
        
        extended_advantages = advantages.repeat_interleave(self.num_agents, dim=0)
        extended_mark = mark.repeat_interleave(self.num_agents, dim=0)
        exp_advs = torch.exp(self.args.beta_MARWIL * (extended_advantages / (1e-8 + torch.pow(self.moving_average_sqd_adv_norm, 0.5)))).detach()
        
        policy_loss = -torch.mean(exp_advs * (log_probs[extended_mark == 1])) 

        return policy_loss, advantages_squared_mean.detach()
    

    def update(self, sample):
        loss_dict = dict()
        
        if self.args.use_MARWIL:

            if self.args.filter_exp_query:
                share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                masks_batch, active_masks_batch, available_actions_batch,\
                exp_n_step_rewards_batch, exp_n_step_next_state_batch, \
                exp_state_batch, exp_success_batch, graph_batch = sample
            else:    
                share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                masks_batch, active_masks_batch, available_actions_batch,\
                exp_n_step_rewards_batch, exp_n_step_next_state_batch, \
                exp_state_batch, graph_batch = sample

            # temporary
            actions_batch = check(actions_batch).to(dtype=torch.long, device=self.args.device_gpu)
            # actions_batch = check(actions_batch).to(dtype=torch.long, device=self.args.device)
            # actions_batch = actions_batch.squeeze(1)
            actions_batch = actions_batch.view(-1,1)
            
            # Reshape to do in a single forward pass for all steps
        
            all_action_log_probs, dist_entropy = self.training_policy.evaluate_actions(share_obs_batch,
                                                                                       obs_batch, 
                                                                                       rnn_states_batch,
                                                                                       rnn_obs_batch,  
                                                                                       masks_batch, 
                                                                                       available_actions_batch,
                                                                                       active_masks_batch,
                                                                                       graph_batch = graph_batch)
            
            ################
            # all_action_probs = np.exp(all_action_log_probs)
            # all_action_std_dev = np.std(all_action_probs, axis=0)
            # log_stds = np.log(all_action_std_dev)

            ################
            
            log_probs = all_action_log_probs.gather(1, actions_batch)
            
            # get exp_advs
            # exp_advs = self.get_MARWIL_loss(exp_n_step_rewards_batch, exp_n_step_next_state_batch, exp_state_batch, log_probs, log_stds)
            
            # temporary
            if self.args.filter_exp_query:
                policy_loss, advantages_squared_mean = \
                    self.get_MARWIL_loss(exp_n_step_rewards_batch, exp_n_step_next_state_batch, exp_state_batch, log_probs, self.args.device_gpu, exp_success_batch)
            else:
                policy_loss, advantages_squared_mean = \
                    self.get_MARWIL_loss(exp_n_step_rewards_batch, exp_n_step_next_state_batch, exp_state_batch, log_probs, self.args.device_gpu)    
            
            
            self.training_policy.actor_optimizer.zero_grad()
            self.exp_optimizer.zero_grad()
            # self.exp_policy.zero_grad()
            # self.policy.actor.zero_grad()

            policy_loss -= self.args.student_entropy * dist_entropy

            
            if policy_loss.requires_grad:
                policy_loss.backward()
            
            # torch.nn.utils.clip_grad_norm_(self.exp_params, 50)

            loss_dict = {
                "policy_loss": policy_loss.detach().item(),
                "advantages_squared_mean": advantages_squared_mean,
                "moving_average_sqd_adv_norm": self.moving_average_sqd_adv_norm.detach().item()
            }


            return loss_dict

        else:
            if self.args.filter_exp_query:
                share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                masks_batch, active_masks_batch, available_actions_batch, exp_success_batch, graph_batch = sample
            else:        
                share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                masks_batch, active_masks_batch, available_actions_batch, graph_batch = sample

            actions_batch = check(actions_batch).to(dtype=torch.long, device=self.args.device_gpu)
            actions_batch = actions_batch.squeeze(1)

            # if not np.all(exp_success_batch):
            #     raise RuntimeError("exp_success_batch contains False values!")
            
            # Reshape to do in a single forward pass for all steps
        
            all_action_log_probs, dist_entropy = self.training_policy.evaluate_actions(share_obs_batch,
                                                                                                obs_batch, 
                                                                                                rnn_states_batch,
                                                                                                rnn_obs_batch,  
                                                                                                masks_batch, 
                                                                                                available_actions_batch,
                                                                                                active_masks_batch,
                                                                                                graph_batch = graph_batch)
            
            
            # filter unsuccessful exp queries
            # if self.args.filter_exp_query:
            #     exp_success_batch = torch.tensor(exp_success_batch, dtype=torch.int, device=self.args.device_gpu)
            #     exp_success_batch_extended = exp_success_batch.repeat_interleave(self.num_agents, dim=0)
            #     indices = torch.nonzero(exp_success_batch_extended).squeeze()

            #     all_action_log_probs = all_action_log_probs[indices]
            #     actions_batch = actions_batch[indices]

            #     # calculate cross entropy loss
            #     if indices.dim() > 0 and len(indices) != 0:
            #         loss = self.ce_loss(all_action_log_probs, actions_batch) - self.args.student_entropy * dist_entropy
            #     else:
            #         loss = torch.zeros(1, 1).to(dtype=torch.float32, device=self.args.device_gpu)
            # else:
            #     loss = self.ce_loss(all_action_log_probs, actions_batch) - self.args.student_entropy * dist_entropy
            loss = self.ce_loss(all_action_log_probs, actions_batch) - self.args.student_entropy * dist_entropy

            self.training_policy.actor_optimizer.zero_grad()
            # self.policy.actor.zero_grad()

            if loss.requires_grad:
                loss.backward()

            loss_dict["policy_loss"] = loss.detach().item() 

            return loss_dict
        
    def teacher_policy_evaluation(self):
        # eval_exp_env = create_env(self.args.teacher_env, self.args, rank = 1000)
        # eval_exp_env.whole_intensity_data = self.wave_info
        # eval_exp_env.seed(self.args.test_seed + self.id*1000, self.args.seed_on_test_env)
        exp_avg_reward, exp_std_reward, exp_success_ratio, exp_avg_steps =\
              rollout_expert_policy(self.args, 0, self.eval_exp_env, self.exp_policy, 50, self.id, self.args.device_cpu, self.KDE_dict, self.PCA_dict, plot=self.args.eval_plot)

        results = {
                "exp_avg_reward": exp_avg_reward,
                "exp_std_reward": exp_std_reward,
                "exp_success_ratio": exp_success_ratio,
                "exp_avg_steps": exp_avg_steps
            }
        
        # del eval_exp_env
        return results 

    def student_policy_evaluation(self):
        # eval_env = create_env(self.args.student_env, self.args, rank = 1000) # todo
        # eval_env.whole_intensity_data = self.wave_info
        # eval_env.seed(self.args.test_seed + self.id*1000, self.args.seed_on_test_env)
        avg_reward, std_reward, success_ratio, avg_steps =\
              rollout_policy(self.args, 0, self.eval_env, self.policy.actor, 50, self.id, self.args.device_cpu, plot=self.args.eval_plot)
                  
        results = {
                "avg_reward": avg_reward,
                "std_reward": std_reward,
                "success_ratio": success_ratio,
                "avg_steps": avg_steps
            }
        
        # del eval_env
        return results    