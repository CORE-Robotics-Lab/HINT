from __future__ import division

import torch
import numpy as np
from torch.autograd import Variable
import os

from HiTMAC.model import A3C_Single
from HiTMAC.utils import ensure_shared_grads
from tensorboardX import SummaryWriter


class Agent(object):
    def __init__(self, model, env, args, state, device):
        # Centralized
        self.model = model
        self.env = env

        if 'het' in args.env:
            self.num_agents_P = env.nfriendly_P
            self.num_agents_A = env.nfriendly_A
            self.rewards_P = []
            self.rewards_A = []
            self.reward_P = 0
            self.reward_A = 0
            self.support_het = True
        else:
            self.num_agents = env.n_total
            self.rewards = []
            self.reward = 0
            self.support_het = False

        # if there are heterogeneous agent types, list type state would be provided.
        if isinstance(env.observation_space, list):
            self.state_dim = env.observation_space[0][0].shape[0]
        else:    
            self.state_dim = env.observation_space[0].shape[0]

        if 'continuous' in args.model:
            self.continuous = True
            self.action_high = [env.action_space[i].high for i in range(self.num_agents)]
            self.action_low = [env.action_space[i].low for i in range(self.num_agents)]
            self.dim_action = env.action_space[0].shape[0]
        else:
            self.dim_action = 1
            self.continuous = False

        self.eps_len = 0
        self.eps_num = 0
        self.args = args
        self.values = []
        self.log_probs = []
        self.entropies = []
        self.rewards_eps = []
        self.done = True
        self.info = None
        self.device = device
        self.lstm_out = args.lstm_out
        self.reward_mean = None
        self.reward_std = 1
        self.num_steps = 0
        self.n_steps = 0
        self.vk = 0
        self.state = state
        # self.hxs = torch.zeros(self.num_agents, self.lstm_out).to(device)
        # self.cxs = torch.zeros(self.num_agents, self.lstm_out).to(device)
        self.rank = 0

        
        # self.rotation = 0
    def set_grads_debugger(self):
        self.writer = SummaryWriter(os.path.join(self.args.log_dir, 'Agent:{}'.format(self.rank), 'grads'))

    
    def action_train(self):
        self.n_steps += 1
        value_multi, actions, entropy, log_prob, all_log_prob = self.model(self.state)

        if self.device.type == 'cuda':
            actions = actions.cpu().numpy() 

        state_multi, reward_multi, self.done, self.info, self.bc_info = self.env.step(actions)

        if isinstance(self.done, list): self.done = np.sum(self.done)

        if isinstance(state_multi, list):
            self.state = [torch.from_numpy(np.array(state_multi[0])).float().to(self.device), 
                          torch.from_numpy(np.array(state_multi[1])).float().to(self.device)]            
        else:
            self.state = torch.from_numpy(np.array(state_multi)).float().to(self.device)

        if isinstance(reward_multi, list):
            reward_multi_P, reward_multi_A = reward_multi
            self.reward_org_P = reward_multi_P.copy()
            self.reward_org_A = reward_multi_A.copy()

            self.reward_P = torch.tensor(reward_multi_P).float().to(self.device)
            self.reward_A = torch.tensor(reward_multi_A).float().to(self.device)

            self.rewards_P.append(self.reward_P.unsqueeze(1))
            self.rewards_A.append(self.reward_A.unsqueeze(1))

        else:
            self.reward_org = reward_multi.copy()
            self.reward = torch.tensor(reward_multi).float().to(self.device)
            self.rewards.append(self.reward.unsqueeze(1)) 
        
        # if self.args.norm_reward:
        #     reward_multi = self.reward_normalizer(reward_multi)
        self.eps_len += 1 
        self.values.append(value_multi)
        self.entropies.append(entropy)
        self.log_probs.append(log_prob)
        
        ## might be used only for high-level policy
        self.low_level_steps = self.info['Current_steps']

    def action_test(self):
        with torch.no_grad():
            value_multi, actions, entropy, log_prob, all_log_prob = self.model(self.state, test = True)

        state_multi, reward_multi, self.done, self.info, self.bc_info = self.env.step(actions)
        if isinstance(self.done, list): self.done = np.sum(self.done)

        if isinstance(state_multi, list):
            self.state = [torch.from_numpy(np.array(state_multi[0])).float().to(self.device), 
                          torch.from_numpy(np.array(state_multi[1])).float().to(self.device)]            
        else:
            self.state = torch.from_numpy(np.array(state_multi)).float().to(self.device)

        if isinstance(reward_multi, list):
            self.reward_P, self.reward_A = reward_multi
        else:
            self.reward = reward_multi

        # if self.env.reset_type == 1:
            # self.rotation = self.info['cost']
        self.eps_len += 1

        ## might be used only for high-level policy
        self.low_level_steps = self.info['Current_steps']
        self.success = self.info['Success']

    def reset(self):
        state, _ = self.env.reset()

        if isinstance(state, list):
            self.state = [torch.from_numpy(np.array(state[0])).float().to(self.device), torch.from_numpy(np.array(state[1])).float().to(self.device)]            
        else:
            self.state = torch.from_numpy(np.array(state)).float().to(self.device)

        self.eps_len = 0
        self.eps_num += 1
        # self.reset_rnn_hidden()
        self.model.sample_noise()

    def clean_buffer(self, done):
        # outputs
        self.values = []
        self.log_probs = []
        self.entropies = []
        # gt
        if self.support_het:
            self.rewards_P = []
            self.rewards_A = []
        else:
            self.rewards = []

        self.obs_tracker = []
        if done:
            # clean
            self.rewards_eps = []

        return self

    def reward_normalizer(self, reward):
        reward = np.array(reward)
        self.num_steps += 1
        if self.num_steps == 1:
            self.reward_mean = reward
            self.vk = 0
            self.reward_std = 1
        else:
            delt = reward - self.reward_mean
            self.reward_mean = self.reward_mean + delt/self.num_steps
            self.vk = self.vk + delt * (reward-self.reward_mean)
            self.reward_std = np.sqrt(self.vk/(self.num_steps - 1))
        reward = (reward - self.reward_mean) / (self.reward_std + 1e-8)
        return reward

    # def reset_rnn_hidden(self):
    #     self.cxs = Variable(torch.zeros(self.num_agents, self.lstm_out).to(self.device))
    #     self.hxs = Variable(torch.zeros(self.num_agents, self.lstm_out).to(self.device))

    # def update_rnn_hidden(self):
    #     self.cxs = Variable(self.cxs.data)
    #     self.hxs = Variable(self.hxs.data)

    def optimize(self, params, optimizer, shared_model, training_mode, device_share):
        R = torch.zeros(len(self.rewards[0]), 1).to(self.device)
        if not self.done:
            # predict value
            state = self.state
            value_multi, *others = self.model(state)
            for i in range(len(self.rewards[0])):  # num_agent
                R[i][0] = value_multi[i].data

        self.values.append(Variable(R).to(self.device))

        batch_size = len(self.entropies[0][0])
        policy_loss = torch.zeros(batch_size, 1).to(self.device)
        value_loss = torch.zeros(1, 1).to(self.device)
        entropies = torch.zeros(batch_size, self.dim_action).to(self.device)
        w_entropies = float(self.args.entropy)

        R = Variable(R, requires_grad=True).to(self.device)
        gae = torch.zeros(1, 1).to(self.device)

        for i in reversed(range(len(self.rewards))):
            R = self.args.gamma * R + self.rewards[i]
            advantage = R - self.values[i]
            value_loss = value_loss + 0.5 * advantage.pow(2)
            # Generalized Advantage Estimataion
            delta_t = self.rewards[i] + self.args.gamma * self.values[i + 1].data - self.values[i].data
            gae = gae * self.args.gamma * self.args.tau + delta_t
            policy_loss = policy_loss - \
                (self.log_probs[i] * Variable(gae)) - \
                (w_entropies * self.entropies[i])
            entropies += self.entropies[i].mean()

        # a = len(self.rewards) 
        policy_loss = policy_loss / len(self.rewards)    
        value_loss = value_loss / len(self.rewards)


        self.model.zero_grad()
        # loss = policy_loss.sum() + 0.5 * value_loss.sum()
        loss = policy_loss.sum() + 0.5 * value_loss.sum()
        loss.backward(retain_graph=True)
        # self.writer.add_histogram('gradient', params.grad, self.n_steps)
        torch.nn.utils.clip_grad_norm_(params, 50)
        # torch.nn.utils.clip_grad_norm_(params, 100)
        ensure_shared_grads(self.model, shared_model, self.device, device_share)
        optimizer.step()

        self.clean_buffer(self.done)

        return policy_loss, value_loss, entropies

    def optimize_het(self, params, optimizer, shared_model, training_mode, device_share):
        R_P = torch.zeros(len(self.rewards_P[0]), 1).to(self.device)
        R_A = torch.zeros(len(self.rewards_A[0]), 1).to(self.device)

        if not self.done:
            # predict value
            state = self.state
            value_multi, *others = self.model(state)
            value_multi_P, value_multi_A = value_multi

            for i in range(len(self.rewards_P[0])):  
                R_P[i][0] = value_multi_P[i].data

            for i in range(len(self.rewards_A[0])):  
                R_A[i][0] = value_multi_A[i].data    

        self.values.append([R_P, R_A])

        self.values_P, self.values_A = [], []
        for values in self.values:
            self.values_P.append(values[0])
            self.values_A.append(values[1])

        self.entropies_P, self.entropies_A = [], []
        for entropies in self.entropies:
            self.entropies_P.append(entropies[0])
            self.entropies_A.append(entropies[1])

        self.log_probs_P, self.log_probs_A = [], []
        for log_probs in self.log_probs:
            self.log_probs_P.append(log_probs[0])
            self.log_probs_A.append(log_probs[1])          


        batch_size_P = len(self.entropies_P[0][0])
        policy_loss_P = torch.zeros(batch_size_P, 1).to(self.device)
        value_loss_P = torch.zeros(1, 1).to(self.device)
        entropies_P = torch.zeros(batch_size_P, self.dim_action).to(self.device)

        batch_size_A = len(self.entropies_A[0][0])
        policy_loss_A = torch.zeros(batch_size_A, 1).to(self.device)
        value_loss_A = torch.zeros(1, 1).to(self.device)
        entropies_A = torch.zeros(batch_size_A, self.dim_action).to(self.device)

        w_entropies = float(self.args.entropy)

        # R = Variable(R, requires_grad=True).to(self.device)
        gae_P = torch.zeros(1, 1).to(self.device)
        gae_A = torch.zeros(1, 1).to(self.device)

        for i in reversed(range(len(self.rewards_P))):
            R_P = self.args.gamma * R_P + self.rewards_P[i]
            advantage = R_P - self.values_P[i]
            value_loss_P = value_loss_P + 0.5 * advantage.pow(2)
            # Generalized Advantage Estimataion
            delta_t = self.rewards_P[i] + self.args.gamma * self.values_P[i + 1].data - self.values_P[i].data
            gae_P = gae_P * self.args.gamma * self.args.tau + delta_t
            policy_loss_P = policy_loss_P - \
                (self.log_probs_P[i] * Variable(gae_P)) - \
                (w_entropies * self.entropies_P[i])
            entropies_P += self.entropies_P[i].mean()

        policy_loss_P = policy_loss_P / len(self.rewards_P)    
        value_loss_P = value_loss_P / len(self.rewards_P)

        for i in reversed(range(len(self.rewards_A))):
            R_A = self.args.gamma * R_A + self.rewards_A[i]
            advantage = R_A - self.values_A[i]
            value_loss_A = value_loss_A + 0.5 * advantage.pow(2)
            # Generalized Advantage Estimation
            delta_t = self.rewards_A[i] + self.args.gamma * self.values_A[i + 1].data - self.values_A[i].data
            gae_A = gae_A * self.args.gamma * self.args.tau + delta_t
            policy_loss_A = policy_loss_A - \
                (self.log_probs_A[i] * Variable(gae_A)) - \
                (w_entropies * self.entropies_A[i])
            entropies_A += self.entropies_A[i].mean()

        policy_loss_A = policy_loss_A / len(self.rewards_A)    
        value_loss_A = value_loss_A / len(self.rewards_A)


        self.model.zero_grad()
        # loss = policy_loss.sum() + 0.5 * value_loss.sum()
        loss = policy_loss_P.sum() + 0.5 * value_loss_P.sum() + policy_loss_A.sum() + 0.5 * value_loss_A.sum()
        loss.backward(retain_graph=True)
        # self.writer.add_histogram('gradient', params.grad, self.n_steps)
        torch.nn.utils.clip_grad_norm_(params, 50)
        # torch.nn.utils.clip_grad_norm_(params, 100)
        ensure_shared_grads(self.model, shared_model, self.device, device_share)
        optimizer.step()

        self.clean_buffer(self.done)

        return [policy_loss_P, policy_loss_A], [value_loss_P, value_loss_A], [entropies_P, entropies_A]

