import time
from collections import deque
from ICHTDS.replaybuffer import ReplayBuffer
from ICHTDS.build_graph import build_graph
from ENV.environment_ocean import create_env

from ICHTDS.share_array import get_shared_array
from ICHTDS.rollout_policy import rollout_policy_DAgger
import logging
import logging.handlers 

import numpy as np
import torch
import torch.nn as nn
from torch import optim
import os

from HiTMAC.utils import _t2n, loadObject, saveObject, check, setup_logger

class Trainer(object):
    # def __init__(self, args, policy, exp_policy, env, traj_step_dict, traj_step_keys):
    def __init__(self, args, policy, exp_policy, traj_step_dict, traj_step_keys):        
        self.args = args
        self.policy = policy
        self.exp_policy = exp_policy

        self.id = None
        # self.wave_info = None
        self.n_rollout_threads = args.n_rollout_threads

        self.wave_info = get_shared_array('wave_info')

        self.env = create_env(args.student_env, args, rank=1000)
        self.env.whole_intensity_data = self.wave_info

        self.params = [p for p in self.policy.actor.parameters()]

        self.traj_step_dict = traj_step_dict
        self.traj_step_keys = traj_step_keys

        self.num_agents = args.num_A + args.num_P
        self.batch_size = self.args.batch_size_per_thread

        self.exp_env = create_env(self.args.teacher_env, self.args, rank=1000)
        self.exp_env.whole_intensity_data = self.wave_info

        self.buffer = ReplayBuffer(self.args,
                                   self.batch_size,
                                   self.num_agents, 
                                   self.env.observation_space[0], 
                                   self.env.share_observation_space[0], 
                                   self.env.action_space[0],
                                   self.exp_env.observation_space)
        
        self.dummy_env = create_env(args.teacher_env, args, rank=1000)
        self.dummy_env.whole_intensity_data = self.wave_info
        self.dummy_env.keep = self.args.keep_teacher
        # self.dummy_env.whole_intensity_data = get_shared_array('wave_info')

        # self.dummy_env = create_env(args.env, args)

        

        self.ce_loss = nn.CrossEntropyLoss(size_average=True)
        self.graph = build_graph(self.args, self.args.device_cpu)

        # self.gt_state_list = []
        # self.cp_state_list = []
        # self.gt_adv_list = []
        # self.cp_adv_list = []
        # self.gt_value_list = []
        # self.cp_value_list = []
        # self.gt_cr_list = []
        # self.cp_cr_list = []
        # self.gt_ep_step = []
        # self.cp_ep_step = []

        self.log_entries = []

        # setup_logger('{}_log'.format(self.id), r'{0}/logger'.format(self.args.log_dir))
        # self.logger = logging.getLogger('{}_log'.format(self.id))

        # self.logger = logging.getLogger('{}_log'.format(args.env))

        # handler = logging.handlers.QueueHandler(self.id)
        # self.logger.addHandler(handler)
        # self.logger.setLevel(logging.INFO)

        # a = 1
        # self.log['{}_log'.format(args.env)]
        # self.log = {}
        # setup_logger('{}_log'.format(args.env),
        #             r'{0}/logger'.format(args.log_dir))
        # self.log['{}_log'.format(args.env)] = logging.getLogger('{}_log'.format(args.env))
        # d_args = vars(args)
        # for k in d_args.keys():
        #     self.log['{}_log'.format(args.env)].info('{0}: {1}'.format(k, d_args[k]))
        
        # self.log = log


    def set_up_seed(self):
        self.exp_env.seed(self.args.exp_seed + 1000* self.id, self.args.seed_on_exp_env)
        self.env.seed(self.args.exp_seed + 1000* self.id, self.args.seed_on_exp_env)
        self.dummy_env.seed(self.args.exp_seed + 1000* self.id, self.args.seed_on_exp_env)
        self.dummy_env.rank = self.id

        # if not os.path.exists(os.path.join(self.args.log_dir, f"videos/thread{self.id}")):
        #     os.makedirs(os.path.join(self.args.log_dir, f"videos/thread{self.id}"))

        # setup_logger('{}_log'.format(self.id), r'{0}/logger'.format(os.path.join(self.args.log_dir, f"videos/thread{self.id}")))
        # self.logger = logging.getLogger('{}_log'.format(self.id))
        # self.logger_path = os.path.join(self.args.log_dir, f"videos/thread{self.id}")


    def initiation(self):
        self.traj_step_queue = [] 
        traj_keys = self.traj_step_keys[f'thread_{self.id}']
        for key in traj_keys:
            self.traj_step_queue.extend(self.traj_step_dict[key])
        
        self.demo_sublists = self.divide_samples(self.batch_size)
        self.prev_itraj = -1

    def divide_samples(self, batch_size):
        count_flags = np.array(self.traj_step_queue)[:,2]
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


    def run_batch(self, iter):
        self.log_entries = []
        # t0 = time.time()
        self.demo_sublist = self.demo_sublists[iter]
        temp_batch_size = len(self.demo_sublist)
        self.temp_buffer = ReplayBuffer(self.args,
                                        temp_batch_size,
                                        self.num_agents, 
                                        self.env.observation_space[0], 
                                        self.env.share_observation_space[0], 
                                        self.env.action_space[0],
                                        self.exp_env.observation_space)
        
        self.gt_state_list = []
        self.cp_state_list = []
        self.gt_adv_list = []
        self.cp_adv_list = []
        self.gt_value_list = []
        self.cp_value_list = []
        self.gt_cr_list = []
        self.cp_cr_list = []
        self.gt_ep_step = []
        self.cp_ep_step = []
        
        if iter > 0:
            self.transfer_before_update()

        for step in range(temp_batch_size):
            # load trajectory info
            itraj, traj_step, _ = self.demo_sublist[step]
            if itraj != self.prev_itraj:
                self.load_trajectory(itraj)
            # warm up
            state, flag, n_step_rewards, n_step_next_state = self.warm_up(step, traj_step, itraj)

            
            if n_step_rewards[-1] < 0:
                self.log_entries.append("id {0}, episode {1}, step {2}, rewards {3}".format(
                    self.id, itraj, traj_step, np.sum(n_step_rewards)
                ))

            if isinstance(state, list):
                state = [torch.from_numpy(np.array(state[0])).float().to('cpu'), 
                         torch.from_numpy(np.array(state[1])).float().to('cpu')]            
            else:
                state = torch.from_numpy(np.array(state)).to(dtype=torch.float32, device='cpu')
            value, _, _, _, _ = self.exp_policy(state, True)
            global_feature = self.exp_policy.global_feature.detach().numpy()

            # episode is finished
            if n_step_next_state is None:
                R = torch.zeros(1, 1).to(dtype=torch.float32, device=self.args.device_cpu)
            # episode is not finished
            else:
                # double check 
                # assert len(exp_n_step_rewards) == self.args.num_steps_MARWIL
                n_step_next_state = check(n_step_next_state).to(dtype=torch.float32, device=self.args.device_cpu)
                n_step_next_value, _, _, _, _ = self.exp_policy(n_step_next_state)
                R = n_step_next_value

            if n_step_rewards is None:
                a = 1
            else:
                for j in reversed(range(len(n_step_rewards))):
                    R = self.args.gamma_MARWIL * R + n_step_rewards[j].item()

            adv = R - value

            if flag and (traj_step % self.args.keep_teacher == 0):    
            # if flag and (traj_step % 1 == 0): 
                if itraj < self.args.boundary_trajs:
                    if traj_step % self.args.keep_teacher == 0:
                        self.gt_state_list.append(global_feature)
                        self.gt_adv_list.append(_t2n(adv))
                        self.gt_value_list.append(_t2n(value))
                        self.gt_cr_list.append(_t2n(R))
                        self.gt_ep_step.append([itraj, traj_step])
                    else:
                        continue
                else:
                    self.cp_state_list.append(global_feature)
                    self.cp_adv_list.append(_t2n(adv))
                    self.cp_value_list.append(_t2n(value))
                    self.cp_cr_list.append(_t2n(R))
                    self.cp_ep_step.append([itraj, traj_step])
                    
        with open(os.path.join(self.args.log_dir,'ood_sates.txt'), 'a') as f:
            for entry in self.log_entries:
                f.write(entry + '\n')            

        return [[self.gt_state_list, self.cp_state_list], [self.gt_adv_list, self.cp_adv_list], [self.gt_value_list, self.cp_value_list], [self.gt_cr_list, self.cp_cr_list], [self.gt_ep_step, self.cp_ep_step]]    
        

    def dataset_aggregation(self, epoch):

        num_query_per_thread = self.args.num_expert_query // self.args.num_threads
        new_itraj = self.args.trajs_Buffer + (self.id * num_query_per_thread) + (epoch * self.args.num_expert_query)

        new_itraj = rollout_policy_DAgger(self.args, epoch, num_query_per_thread, new_itraj, self.traj_step_dict,
                                          self.env, self.exp_env, self.policy.actor, self.exp_policy, 
                                          self.args.device_cpu, plot=self.args.DAgger_plot, thread_id = self.id)
        return new_itraj


    def transfer_before_update(self):
        """Copy last timestep data to first index. Called after update to model."""
        self.temp_buffer.rnn_states[0] = self.buffer.rnn_states[-1].copy()
        self.temp_buffer.rnn_obs[0] = self.buffer.rnn_obs[-1].copy()
        self.temp_buffer.masks[0] = self.buffer.masks[-1].copy()
        self.temp_buffer.bad_masks[0] = self.buffer.bad_masks[-1].copy()
        self.temp_buffer.active_masks[0] = self.buffer.active_masks[-1].copy()
        self.temp_buffer.available_actions[0] = self.buffer.available_actions[-1].copy()

    def load_trajectory(self, itraj):
        fname = '{}/trajectory_{}.pkl'.format(self.args.data_collect_dir, itraj)
        tau = loadObject(fname)

        # self.act_sublist, self.dones_sublist, self.routing_locs_sublist,\
        #     self.logistic_locs_sublist, self.fuel_left_sublist, self.goal_sublist = \
        #         tau["Act_List"], tau["Dones_List"], tau["Routing_Locs"],\
        #             tau["Logistic_Locs"], tau["Fuel_Left"], tau["Goal_List"]
        
        self.act_sublist, self.dones_sublist, self.routing_locs_sublist,\
            self.logistic_locs_sublist, self.fuel_left_sublist = \
                tau["Act_List"], tau["Dones_List"], tau["Routing_Locs"],\
                    tau["Logistic_Locs"], tau["Fuel_Left"]
        
        # if itraj>self.args.start_trajs:
        #     a = 1
        
        if self.args.use_MARWIL:
            self.exp_n_step_reward_sublist = tau["Exp_N_Step_Rewards"]
            self.exp_n_step_next_state_sublist = tau["Exp_N_Step_Next_State"]
            self.exp_state_sublist = tau["Exp_State"]

        self.agentwise_dest_id, self.dest_pos, self.wave_init_info = tau["Agentwise_Dest_Id"], tau["Dest_Pos"], tau["Wave_Init_Info"]
        self.dones_sublist = np.array(self.dones_sublist)

    def warm_up(self, step, traj_step, itraj):
        _, _ = self.dummy_env.reset()
        routing_locs, logistic_locs, fuel_left, act = self.routing_locs_sublist[traj_step], self.logistic_locs_sublist[traj_step], self.fuel_left_sublist[traj_step], self.act_sublist[traj_step]

        # goal = self.goal_sublist[traj_step]

        wave_info, dest_pos, agentwise_dest_id = self.wave_init_info, self.dest_pos, self.agentwise_dest_id
        # exp_state = self.dummy_env.get_exp_state_dagger_analysis(itraj, routing_locs, logistic_locs, fuel_left, wave_info, dest_pos, agentwise_dest_id, traj_step, plot = True)
        
        flag = self.demo_sublist[step][2]

        if self.args.use_MARWIL:
            if self.args.query_every_step and (itraj >= self.args.boundary_trajs):
                exp_traj_step = traj_step
            else:
                exp_traj_step = (traj_step // self.args.keep_teacher) * self.args.keep_teacher    

            n_step_rewards = self.exp_n_step_reward_sublist[exp_traj_step]
            
            # exp_state_1 = self.get_exp_state(self.exp_state_sublist[exp_traj_step])


            if self.exp_n_step_next_state_sublist[exp_traj_step] is not None:
                n_step_next_state = self.get_exp_state(self.exp_n_step_next_state_sublist[exp_traj_step])
            else:
                n_step_next_state = None

            # if np.array_equal(exp_state, exp_state_1) is False:
            
            # if traj_step % self.args.keep_teacher == 0:
            #     assert np.array_equal(exp_state, exp_state_1) is True

        if self.args.traj_plot and itraj >= self.args.start_trajs:
            plot = True
        else:
            plot = False

        exp_state = self.dummy_env.get_exp_state_dagger_analysis(itraj, n_step_rewards, routing_locs, logistic_locs, fuel_left, wave_info, dest_pos, agentwise_dest_id, traj_step, plot)

        ##########################################
        # if itraj == 20062 and traj_step > 25:
        #     self.dummy_env.render_save = True
        #     self.dummy_env.render = True
        #     self.dummy_env.log_dir =  self.args.log_dir + f"/DAgger_exp_rollout/thread_{self.id}/episode_{itraj}/start_step_{traj_step}"

        #     for k in range(self.args.num_steps_MARWIL):
        #         exp_state = torch.from_numpy(np.array(exp_state)).to(dtype=torch.float32, device=self.args.device)
        #         _, exp_high_level_actions, _, _ = self.exp_policy(exp_state, True)
        #         exp_state, exp_reward, exp_done, exp_info, _ = self.dummy_env.step(exp_high_level_actions)
        #         if exp_done == True:
        #             break
        ##########################################        
        
        self.dummy_env.render_save = False
        self.dummy_env.render = False
        self.dummy_env.log_dir = self.args.log_dir
                    

        return exp_state, flag, n_step_rewards, n_step_next_state
    
    def get_exp_state(self, info):
        state = self.dummy_env.get_state_from_expert_info(info)
        return state      
    
    @torch.no_grad()
    def collect(self, step):
        # for roll-out
        self.policy.actor.eval()
        
        _, _, rnn_state, rnn_obs, all_action_log_probs \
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
        data = rnn_states, rnn_obs, all_action_log_probs
        return data

    def insert(self, data, traj_step):
        rnn_states, rnn_obs, all_action_log_probs = data
        dones = self.dones_sublist[traj_step].copy().reshape(1, -1)
        # dones = self.dones_sublist[step]
        
        dones_env = np.all(dones, axis=1)
        if self.args.use_LSTM:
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
        else:
            rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, self.args.recurrent_N, self.args.hidden_size),
                                                     dtype=np.float32)
            

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        # active_masks[dones == True] = np.zeros(((dones == True).sum(), self.num_agents, 1), dtype=np.float32)
        active_masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        
        self.temp_buffer.insert(rnn_states, rnn_obs, masks, active_masks)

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
                count += 1

        self.buffer.rnn_states[batch_size] = self.temp_buffer.rnn_states[temp_batch_size].copy()
        self.buffer.rnn_obs[batch_size] = self.temp_buffer.rnn_obs[temp_batch_size].copy()
        self.buffer.masks[batch_size] = self.temp_buffer.masks[temp_batch_size].copy()
        self.buffer.active_masks[batch_size] = self.temp_buffer.active_masks[temp_batch_size].copy()
    
    def train_sample(self):
        self.policy.actor.train()

        sample = next(self.generator)
        loss = self.update(sample)  

        return loss


    def update(self, sample):
        share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
        masks_batch, active_masks_batch, available_actions_batch = sample

        actions_batch = check(actions_batch).to(dtype=torch.long, device=self.args.device)
        actions_batch = actions_batch.squeeze(1)
        
        # Reshape to do in a single forward pass for all steps
       
        all_action_log_probs = self.policy.evaluate_actions(share_obs_batch,
                                                            obs_batch, 
                                                            rnn_states_batch,
                                                            rnn_obs_batch,  
                                                            masks_batch, 
                                                            available_actions_batch,
                                                            active_masks_batch)
        
        # calculate cross entropy loss
        loss = self.ce_loss(all_action_log_probs, actions_batch)

        self.policy.actor_optimizer.zero_grad()
        # self.policy.actor.zero_grad()
        loss.backward()

        return loss.detach().item()    