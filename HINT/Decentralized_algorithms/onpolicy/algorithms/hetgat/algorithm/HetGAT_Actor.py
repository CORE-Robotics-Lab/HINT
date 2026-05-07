from ast import arg
from tkinter.messagebox import NO
from turtle import forward
import torch
import torch.nn as nn

import numpy as np

from Decentralized_algorithms.onpolicy.algorithms.utils.util import init, check
from Decentralized_algorithms.onpolicy.algorithms.utils.cnn import CNNBase
from Decentralized_algorithms.onpolicy.algorithms.utils.mlp import MLPBase
from Decentralized_algorithms.onpolicy.algorithms.utils.rnn import RNNLayer
from Decentralized_algorithms.onpolicy.algorithms.utils.act import ACTLayer
from Decentralized_algorithms.onpolicy.algorithms.utils.popart import PopArt
from Decentralized_algorithms.onpolicy.algorithms.utils.hetgat import HetGATLayer
from Decentralized_algorithms.onpolicy.algorithms.utils.rnn import LSTMLayer

from Decentralized_algorithms.onpolicy.utils.util import get_shape_from_obs_space

class GAT_Actor(nn.Module):
    """
    Actor network class for MAPPO with graph attention. 
    Outputs actions given observations.
    
    Args:
        # TODO: write better argument description
        nn (_type_): _description_
    """
    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(GAT_Actor, self).__init__()
        self.args = args
        self.hidden_size = args.hidden_size
        self.hetnet_hidden_size = args.hetnet_hidden_dim
        self.hetnet_num_heads = args.hetnet_num_heads
        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.n_types = self.args.n_types

        assert not (args.use_LSTM and args.use_RNN), "RNN and LSTM could not be True at the same time"

        if self.args.tensor_obs:
            if self.args.vision == 0 or self.args.vision == 1 or self.args.vision == 2:
                # for oceanrealmulti env, 4 channels for tensorized observation
                # for oceanrealmultischeduling env, 5 channels for tensorized observation

                if 'Ocean' in self.args.env_name:
                    num_in_channels = 4
                else:
                    num_in_channels = 3

                self.prepro_obs = nn.Sequential(
                    nn.Conv2d(in_channels=num_in_channels, out_channels=16, kernel_size=(2, 2)),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d((1, 1)),
                )

            else:
                self.prepro_obs = nn.Sequential(
                    nn.Flatten(1, -1),
                    nn.Linear(3, 6),
                    nn.Linear(6, 16)
                )

            self.prepro_stat = nn.Sequential(
                nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(3, 3)),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(2, 2)),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )

            ### TODOs: Hard-coded to debug dimension mismatch
            if args.use_LSTM:
                self.f_module_initial_obs = nn.LSTMCell(128, 16)
                self.f_module_obs = nn.LSTMCell(16, 16)
                self.f_module_stat = nn.LSTMCell(128, 128)
        else:
            obs_shape = get_shape_from_obs_space(obs_space)
            base = CNNBase if len(obs_shape) == 3 else MLPBase
            self.base = base(args, obs_shape)

            if args.use_LSTM:
                self.rnn = LSTMLayer(args, self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
            elif args.use_RNN:
                self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        # TODO: add hetgat layer 
        # self.gat = HetGATLayer(args, action_space.n, device=device)
        self.gat = HetGATLayer(args, self.hidden_size, device=device)
        # self.act = ACTLayer(action_space, action_space.n, self._use_orthogonal, self._gain)
        if self.n_types == 1:
            self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain)
        elif self.n_types == 2:
            self.act = nn.ModuleDict({
                'P': ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain),
                'A': ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain)})
            # self.act = nn.ModuleDict({
            #     'P': ACTLayer(action_space[0], self.hidden_size, self._use_orthogonal, self._gain),
            #     'A': ACTLayer(action_space[1], self.hidden_size, self._use_orthogonal, self._gain)})
        # self.critic = nn.Linear(9, 1)
        self.relu = nn.ReLU()
        self.to(device)

        # self.action_have_vision = ('Ocean' in self.args.env_name)
        self.action_have_vision = ('Ocean' in self.args.env_name or 'Fire' in self.args.env_name)
        print('gat_actor, action_have_vision', self.action_have_vision)
        
    def forward(self, obs, cent_obs, rnn_states, rnn_obs, masks,
                available_actions=None, deterministic=False, graph=None, batch_size=1):
        """
        Compute actions from the given inputs.
        :param obs: (np.ndarray / torch.Tensor) observation inputs into network.
        :param cent_obs: global state input for SSN, shoudl be disconnected during execution
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros.
        :param available_actions: (np.ndarray / torch.Tensor) denotes which actions are available to agent
                                                              (if None, all actions available)
        :param deterministic: (bool) whether to sample from action distribution or return the mode.
        :return actions: (torch.Tensor) actions to take.
        :return action_log_probs: (torch.Tensor) log probabilities of taken actions.
        :return rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        # print('graph in gat_actor_critic forward', graph)
        # num_nodes: {A:2, P:5, state:3} why ??
        # print('cent_obs in gat_actor_critic forward', cent_obs.shape) # (7, 15) (num_P+num_A, 2*num_P+2*num_A+1)
        if cent_obs is not None:
            cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        rnn_obs = check(rnn_obs).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        # if available_actions is not None:
        #     available_actions = check(available_actions).to(**self.tpdv)


        if self.args.tensor_obs:
            x_per_stat, x_act_stat, x_per_obs, x_act_obs = self.get_states_obs_from_tensor(obs)
            x_per_stat, x_act_stat, x_per_obs, x_act_obs = check(x_per_stat).to(**self.tpdv), check(x_act_stat).to(**self.tpdv), \
                                                check(x_per_obs).to(**self.tpdv), check(x_act_obs).to(**self.tpdv)
            
            state_per_stat = self.prepro_stat(torch.unsqueeze(x_per_stat, dim=1))

            if self.args.num_A != 0:
                state_act_stat = self.prepro_stat(torch.unsqueeze(x_act_stat, dim=1))

            if self.args.vision == 0 or self.args.vision == 1 or self.args.vision == 2:
                x_per_obs = self.prepro_obs(x_per_obs)
            else:
                x_per_obs = self.prepro_obs(x_per_obs.squeeze())

            if self.action_have_vision:
                ### we assume action agents has vision, A_vision==1 so action agents have obs
                x_act_obs = self.prepro_obs(x_act_obs)

        else:
            obs = check(obs).to(**self.tpdv)
            actor_features = self.base(obs)


        # to LSTM
        if self.args.use_LSTM:

            if self.args.tensor_obs:
                rnn_states = rnn_states.squeeze()
                rnn_obs = rnn_obs.squeeze()
                # print('rnn_states.shape', rnn_states.shape) # [14, 128]
                # print('rnn_obs.shape', rnn_obs.shape) # [7, 128]
                # Forward pass LSTM features associated with the state of the perception agents
                hidden_state, cell_state = torch.split(rnn_states, [self.args.num_P + self.args.num_A] * 2)
                hidden_state_per_stat, cell_state_per_stat = hidden_state[:self.args.num_P], \
                                                             cell_state[:self.args.num_P]
                hidden_state_per_stat, cell_state_per_stat = self.f_module_stat(state_per_stat.squeeze(),
                                                                                (hidden_state_per_stat,
                                                                                 cell_state_per_stat))

                if self.args.num_A != 0:

                    # Forward pass LSTM features associated with the state of the action agents
                    hidden_state_act_stat, cell_state_act_stat = hidden_state[self.args.num_P:],\
                                                                 cell_state[self.args.num_P:]
                    hidden_state_act_stat, cell_state_act_stat = self.f_module_stat(
                        state_act_stat.squeeze().reshape(self.args.num_A, -1), # in case only one action agent
                        (hidden_state_act_stat,
                         cell_state_act_stat))

                # forward pass the LSTM features associated with the observations of the perception agents
                # hidden_state_per_obs, cell_state_per_obs = torch.split(rnn_obs, [self.args.num_P] * 2)
                ### action agents also have vision
                # print('rnn_obs shape', rnn_obs.shape) # [7, 128]
                if self.action_have_vision and self.args.num_A != 0:
                    hidden_state_obs, cell_state_obs = torch.split(rnn_obs, [self.args.num_P + self.args.num_A] * 2)
                    hidden_state_per_obs, cell_state_per_obs = hidden_state_obs[:self.args.num_P], \
                                                                 cell_state_obs[:self.args.num_P]
                    hidden_state_per_obs, cell_state_per_obs = self.f_module_obs(x_per_obs.squeeze(),
                                                                                 (hidden_state_per_obs.reshape(-1, 16),
                                                                                  cell_state_per_obs.reshape(-1, 16)))

                    ### action agent also has observation
                    # Forward pass LSTM features associated with the state of the action agents
                    hidden_state_act_obs, cell_state_act_obs = hidden_state_obs[self.args.num_P:], \
                                                                 cell_state_obs[self.args.num_P:]
                    hidden_state_act_obs, cell_state_act_obs = self.f_module_obs(
                        x_act_obs.squeeze().reshape(self.args.num_A, -1),  # in case only one action agent
                        (hidden_state_act_obs,
                         cell_state_act_obs))


                else:
                    hidden_state_per_obs, cell_state_per_obs = torch.split(rnn_obs, [self.args.num_P] * 2)
                    hidden_state_per_obs, cell_state_per_obs = self.f_module_obs(x_per_obs.squeeze(),
                                                                                 (hidden_state_per_obs.reshape(-1, 16),
                                                                                  cell_state_per_obs.reshape(-1, 16)))
                # print('x_per_obs.squeeze().shape', x_per_obs.squeeze().shape)
                # if x_per_obs.squeeze().shape[1] == 128:
                #     hidden_state_per_obs, cell_state_per_obs = self.f_module_init_obs(x_per_obs.squeeze(), (hidden_state_per_obs, cell_state_per_obs))
                # else:
                #     hidden_state_per_obs, cell_state_per_obs = self.f_module_obs(x_per_obs.squeeze(), (hidden_state_per_obs, cell_state_per_obs))

                if self.args.num_A != 0:
                    rnn_states = torch.cat((hidden_state_per_stat, hidden_state_act_stat,
                                            cell_state_per_stat, cell_state_act_stat))
                else:
                    rnn_states = torch.cat((hidden_state_per_stat, cell_state_per_stat))


                # rnn_obs = torch.cat((hidden_state_per_obs, cell_state_per_obs))
                # action agents also have vision
                if self.action_have_vision and (self.args.num_A != 0):
                    rnn_obs = torch.cat((hidden_state_per_obs, hidden_state_act_obs,
                                         cell_state_per_obs, cell_state_act_obs))
                else:
                    rnn_obs = torch.cat((hidden_state_per_obs, cell_state_per_obs))

                feat_dict = {}

                feat_dict['P'] = torch.cat([hidden_state_per_stat, hidden_state_per_obs], dim=1)
                if self.action_have_vision and self.args.num_A != 0:
                    # feat_dict['A'] = hidden_state_act_stat
                    # action agents also have vision
                    feat_dict['A'] = torch.cat([hidden_state_act_stat, hidden_state_act_obs], dim=1)
                elif self.args.num_A != 0:
                    feat_dict['A'] = hidden_state_act_stat

            else:
                actor_features, rnn_states = self.rnn(actor_features, rnn_states)

        elif self.args.use_RNN:
            # it seems this item does not consider communictaion (not supported features)
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        else:
            feat_dict = {}
            feat_dict['P'] = torch.cat([state_per_stat.squeeze(), x_per_obs.squeeze()], dim=1)
            if self.action_have_vision and self.args.num_A != 0:
                # action agents also have vision
                feat_dict['A'] = torch.cat([state_act_stat.squeeze(), x_act_obs.squeeze()], dim=1)
            elif self.args.num_A != 0:
                feat_dict['A'] = state_act_stat.squeeze()

            rnn_states = rnn_states.squeeze()
            rnn_obs = rnn_obs.squeeze()

        actor_features = self.gat(feat_dict, cent_obs, graph, batch_size)
        state_features = None


        # actor_features = actor_features.squeeze()
        # action
        # print('gat_actor_critic.py line250, actor_features, available_actions, deterministic', actor_features, available_actions, deterministic)
        if self.n_types == 1:
            actor_features = actor_features.squeeze()
            actions, action_log_probs = self.act(actor_features, available_actions=None, deterministic=deterministic)
            all_action_log_probs = self.act.get_logits(actor_features, available_actions=None)
        elif self.n_types == 2:
            actions_P, action_log_probs_P = self.act['P'](actor_features['P'].squeeze(), available_actions=None, deterministic=deterministic)
            all_action_log_probs_P = self.act['P'].get_logits(actor_features['P'].squeeze(), available_actions=None)

            actions_A, action_log_probs_A = self.act['A'](actor_features['A'].squeeze(), available_actions=None, deterministic=deterministic)
            all_action_log_probs_A = self.act['A'].get_logits(actor_features['A'].squeeze(), available_actions=None)

            actions = torch.vstack((actions_P, actions_A))
            action_log_probs = torch.vstack((action_log_probs_P, action_log_probs_A))
            all_action_log_probs = torch.vstack((all_action_log_probs_P, all_action_log_probs_A))

        # critic
        # values = self.critic(self.relu(state_features))
        return actions, action_log_probs, rnn_states, rnn_obs, state_features, all_action_log_probs
        # return actions, action_log_probs, rnn_states, rnn_obs, state_features
        # # return actions, action_log_probs, rnn_states, values

    def get_states_obs_from_tensor(self, x):
        # print(len(x.shape)) # 2
        if len(x.shape) == 2: # if this is for a sample
            # action agents have vision as well
            x_per_stat = []
            x_act_stat = []
            x_per_obs = []
            x_act_obs = []

            for i in range(self.args.num_P):
                x_per_stat.append(x[i][1])
                x_per_obs.append(x[i][0])
            for i in range(self.args.num_P, self.args.num_P + self.args.num_A):
                x_act_stat.append(x[i][1])
                ## this part is added
                if self.action_have_vision:
                    x_act_obs.append(x[i][0])


            return torch.tensor(np.array(x_per_stat)), torch.tensor(np.array(x_act_stat)),\
                   torch.tensor(np.array(x_per_obs)), torch.tensor(np.array(x_act_obs))

        else: # if this is for a batch of samples
            x = list(x)
            get_x_per_stat = lambda x_in: [x_in[i][1]for i in range(self.args.num_P)]
            get_x_act_stat = lambda x_in: [x_in[i][1]for i in range(self.args.num_P, self.args.num_P + self.args.num_A)]
            get_x_per_obs = lambda x_in: [x_in[i][0] for i in range(self.args.num_P)]
            x_per_stat = np.stack(list(map(get_x_per_stat, x)))
            x_act_stat = np.stack(list(map(get_x_act_stat, x)))
            x_per_obs = np.stack(list(map(get_x_per_obs, x)))

            if self.action_have_vision:
            # in our setting, self.A_vision = 1 so we have observation for action agents
                get_x_act_obs = lambda x_in: [x_in[i][0] for i in range(self.args.num_P, self.args.num_P + self.args.num_A)]
                x_act_obs = np.stack(list(map(get_x_act_obs, x)))

                return torch.unsqueeze(torch.tensor(np.array(x_per_stat)), dim=2), \
                       torch.unsqueeze(torch.tensor(np.array(x_act_stat)), dim=2), \
                       torch.unsqueeze(torch.tensor(np.array(x_per_obs)), dim=2), \
                       torch.unsqueeze(torch.tensor(np.array(x_act_obs)), dim=2)
            else:
                x_act_obs = []
                return torch.unsqueeze(torch.tensor(np.array(x_per_stat)), dim=2), \
                       torch.unsqueeze(torch.tensor(np.array(x_act_stat)), dim=2), \
                       torch.unsqueeze(torch.tensor(np.array(x_per_obs)), dim=2), \
                       torch.Tensor(x_act_obs)

    
    def evaluate_actions(self, obs, cent_obs, rnn_states, rnn_obs, action, masks, available_actions=None,
                         active_masks=None,graph_batch=None,batch_size=1):
        """
        Compute log probability and entropy of given actions.
        :param obs: (torch.Tensor) observation inputs into network.
        :param cent_obs: global state input for SSN, shoudl be disconnected during execution 
        :param action: (torch.Tensor) actions whose entropy and log probability to evaluate.
        :param rnn_states: (torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros.
        :param available_actions: (torch.Tensor) denotes which actions are available to agent
                                                              (if None, all actions available)
        :param active_masks: (torch.Tensor) denotes whether an agent is active or dead.
        :return action_log_probs: (torch.Tensor) log probabilities of the input actions.
        :return dist_entropy: (torch.Tensor) action distribution entropy for the given inputs.
        """


        if cent_obs is not None:
            cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        rnn_obs = check(rnn_obs).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        # if available_actions is not None:
        #     available_actions = check(available_actions).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)


        # note:
        # shapes:
        # action: 1500, 1
        # active_masks : 1500, 1
        # available_actions, 1500, 6
        # batch_size: 500
        # graph_batch: A node: 500, P nodes: 1000
        # masks: 1500
        # rnn_obs: (250, 1, 128) # need to figure if these are right/how to process these
        # rnn_states: (3000, 1, 128) 6x500 -> need to figure how these are batched to split them correctly
        # obs: (1500, 2)


        # takes about 6 min for debugger to get here


        # obs needs to be (batch_size, 3, 2)
        # rnn_states needs to be (batch_size, *, 6, 128)
        # rnn_obs needs to be (batch_size, *,4, 16)




        if self.args.tensor_obs:
            x_per_stat, x_act_stat, x_per_obs, x_act_obs = self.get_states_obs_from_tensor(obs) # needs to output (batch_size, *, ..)
            x_per_stat, x_act_stat, x_per_obs, x_act_obs = check(x_per_stat).to(**self.tpdv), check(x_act_stat).to(**self.tpdv), \
                                                check(x_per_obs).to(**self.tpdv), check(x_act_obs).to(**self.tpdv)


            # x_per_stat: (batch_size, num_P, 1,  5, 5) after squeeze
            # after reshape: (batch_size*num_P, 1,  5, 5)
            # print(x_per_stat.shape)
            # print(x_per_stat.reshape(-1, *x_per_stat.shape[2:]).shape)
            state_per_stat = self.prepro_stat(x_per_stat.reshape(-1, *x_per_stat.shape[2:]))
            if self.args.num_A != 0:
                state_act_stat = self.prepro_stat(x_act_stat.reshape(-1, *x_act_stat.shape[2:]))

            # x_per_obs: (batch_size, num_P, 3, 3, 3) after squeeze
            # x_per_obs reshape: (batch_size*num_P, 3,  3, 3)

            x_per_obs = self.prepro_obs(x_per_obs.reshape(-1, *x_per_obs.shape[3:]))
            if self.action_have_vision:
                x_act_obs = self.prepro_obs(x_act_obs.reshape(-1, *x_act_obs.shape[3:]))

        else:
            obs = check(obs).to(**self.tpdv)
            actor_features = self.base(obs)

        # to LSTM
        if self.args.use_LSTM:

            if self.args.tensor_obs:
                rnn_states = rnn_states.squeeze()
                rnn_obs = rnn_obs.squeeze()

                # rnn_states shape: (batch_size, 6, 128)
                # -> (batch_size, 3, 128)  (split hidden and cell)
                # -> (batch_size, 2, 128) (get perception)
                # -> (batch_size*2, 128)
                # repeat for cell
                # repear for action



                # Forward pass LSTM features associated with the state of the perception agents
                hidden_state, cell_state = torch.split(rnn_states, [self.args.num_P + self.args.num_A] * 2, dim=1)


                hidden_state_per_stat, cell_state_per_stat = hidden_state[:, :self.args.num_P, :].reshape(-1, 128), \
                                                             cell_state[:, :self.args.num_P, :].reshape(-1, 128)


                hidden_state_per_stat, cell_state_per_stat = self.f_module_stat(state_per_stat.squeeze(),
                                                                                (hidden_state_per_stat,
                                                                                 cell_state_per_stat))


                if self.args.num_A != 0:
                    # Forward pass LSTM features associated with the state of the action agents
                    hidden_state_act_stat, cell_state_act_stat = hidden_state[:, self.args.num_P:, :].reshape(-1, 128), \
                                                                 cell_state[:, self.args.num_P:, :].reshape(-1, 128)

                    hidden_state_act_stat, cell_state_act_stat = self.f_module_stat(state_act_stat.squeeze(),
                                                                                    (hidden_state_act_stat,
                                                                                     cell_state_act_stat))

                # rnn_states shape: (batch_size, 4, 128)
                # -> (batch_size, 2, 128)  (split hidden and cell)
                # -> (batch_size*2, 128)
                # repeat for cell
                # repear for action

                # forward pass the LSTM features associated with the observations of the perception agents
                # hidden_state_per_obs, cell_state_per_obs = torch.split(rnn_obs, [self.args.num_P] * 2, dim=1)
                if self.action_have_vision and self.args.num_A != 0:
                    hidden_state_obs, cell_state_obs = torch.split(rnn_obs, [self.args.num_P + self.args.num_A] * 2, dim=1)
                    hidden_state_per_obs, cell_state_per_obs = hidden_state_obs[:, :self.args.num_P, :].reshape(-1, 16), \
                                                                 cell_state_obs[:, :self.args.num_P, :].reshape(-1, 16)

                    hidden_state_per_obs, cell_state_per_obs = self.f_module_obs(x_per_obs.squeeze(),
                                                                                 (hidden_state_per_obs,
                                                                                  cell_state_per_obs))

                    # action agent also has observation
                    # forward pass the LSTM features associated with the observations of the action agents
                    hidden_state_act_obs, cell_state_act_obs = hidden_state_obs[:, self.args.num_P:, :].reshape(-1, 16), \
                                                               cell_state_obs[:, self.args.num_P:, :].reshape(-1, 16)

                    hidden_state_act_obs, cell_state_act_obs = self.f_module_obs(x_act_obs.squeeze(),
                                                                                 (hidden_state_act_obs,
                                                                                  cell_state_act_obs))
                else:
                    hidden_state_per_obs, cell_state_per_obs = torch.split(rnn_obs, [self.args.num_P] * 2, dim=1)
                    hidden_state_per_obs, cell_state_per_obs = hidden_state_per_obs.reshape(-1, 16), cell_state_per_obs.reshape(-1, 16)
                    hidden_state_per_obs, cell_state_per_obs = self.f_module_obs(x_per_obs.squeeze(),
                                                                                 (hidden_state_per_obs,
                                                                                  cell_state_per_obs))

                # hidden_state_per_stat: (batch_size*num_P, 128)
                # hidden_state_per_stat.reshape(-1, num_P, 128)

                # these not needed to be returned here
                # rnn_states = torch.cat((hidden_state_per_stat, hidden_state_act_stat,
                #                         cell_state_per_stat, cell_state_act_stat))
                #
                # rnn_obs = torch.cat((hidden_state_per_obs, cell_state_per_obs))

                feat_dict = {}

                # hidden_state_per_stat: (batch_size*num_P, 128)
                # hidden_state_per_stat.reshape(-1, num_P, 128)

                feat_dict['P'] = torch.cat([hidden_state_per_stat, hidden_state_per_obs], dim=1) # concat to 128 + 16 -> 144
                # the dimension of feat_dict is (batch_size*num_agents, 144); the order in the graph should be maintained with the batch right?


                if self.action_have_vision and self.args.num_A != 0:
                    # action agents also have vision
                    # feat_dict['A'] = hidden_state_act_stat
                    feat_dict['A'] = torch.cat([hidden_state_act_stat, hidden_state_act_obs], dim=1)
                elif self.args.num_A != 0:
                    feat_dict['A'] = hidden_state_act_stat
            else:
                actor_features, rnn_states = self.rnn(actor_features, rnn_states)

        else:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)


        # need to figure what cent_obs/shared_obs should be?
        actor_features = self.gat(feat_dict, cent_obs, graph_batch, batch_size)
        state_features = None

        # actor_features needs to be

        # actor_features = actor_features.squeeze()
        # # action
        # actions, action_log_probs = self.act(actor_features, available_actions, deterministic)


        actor_features = actor_features.reshape(actor_features.shape[0]*actor_features.shape[1], -1)
        


        action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features,
                                                                   action, available_actions,
                                                                   active_masks=
                                                                   active_masks if self._use_policy_active_masks
                                                                   else None)
        all_action_log_probs = self.act.get_logits(actor_features, available_actions)

        # critic
        # values = self.critic(self.relu(state_features))
        # print('gat_actor_critic line503')
        return action_log_probs, dist_entropy, state_features, all_action_log_probs
        # return action_log_probs, dist_entropy, values
    
    
    def evaluate_actions_bc(self, obs, cent_obs, rnn_states, rnn_obs, masks, available_actions=None,
                            active_masks=None,graph_batch=None,batch_size=1):
        """
        Compute log probability and entropy of given actions.
        :param obs: (torch.Tensor) observation inputs into network.
        :param cent_obs: global state input for SSN, shoudl be disconnected during execution 
        :param action: (torch.Tensor) actions whose entropy and log probability to evaluate.
        :param rnn_states: (torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros.
        :param available_actions: (torch.Tensor) denotes which actions are available to agent
                                                              (if None, all actions available)
        :param active_masks: (torch.Tensor) denotes whether an agent is active or dead.
        :return action_log_probs: (torch.Tensor) log probabilities of the input actions.
        :return dist_entropy: (torch.Tensor) action distribution entropy for the given inputs.
        """


        if cent_obs is not None:
            cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        rnn_obs = check(rnn_obs).to(**self.tpdv)
        # action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        # if available_actions is not None:
        #     available_actions = check(available_actions).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)


        # note:
        # shapes:
        # action: 1500, 1
        # active_masks : 1500, 1
        # available_actions, 1500, 6
        # batch_size: 500
        # graph_batch: A node: 500, P nodes: 1000
        # masks: 1500
        # rnn_obs: (250, 1, 128) # need to figure if these are right/how to process these
        # rnn_states: (3000, 1, 128) 6x500 -> need to figure how these are batched to split them correctly
        # obs: (1500, 2)


        # takes about 6 min for debugger to get here


        # obs needs to be (batch_size, 3, 2)
        # rnn_states needs to be (batch_size, *, 6, 128)
        # rnn_obs needs to be (batch_size, *,4, 16)


        if self.args.tensor_obs:
            x_per_stat, x_act_stat, x_per_obs, x_act_obs = self.get_states_obs_from_tensor(obs) # needs to output (batch_size, *, ..)
            x_per_stat, x_act_stat, x_per_obs, x_act_obs = check(x_per_stat).to(**self.tpdv), check(x_act_stat).to(**self.tpdv), \
                                                check(x_per_obs).to(**self.tpdv), check(x_act_obs).to(**self.tpdv)


            # x_per_stat: (batch_size, num_P, 1,  5, 5) after squeeze
            # after reshape: (batch_size*num_P, 1,  5, 5)
            # print(x_per_stat.shape)
            # print(x_per_stat.reshape(-1, *x_per_stat.shape[2:]).shape)
            state_per_stat = self.prepro_stat(x_per_stat.reshape(-1, *x_per_stat.shape[2:]))
            if self.args.num_A != 0:
                state_act_stat = self.prepro_stat(x_act_stat.reshape(-1, *x_act_stat.shape[2:]))

            # x_per_obs: (batch_size, num_P, 3, 3, 3) after squeeze
            # x_per_obs reshape: (batch_size*num_P, 3,  3, 3)

            x_per_obs = self.prepro_obs(x_per_obs.reshape(-1, *x_per_obs.shape[3:]))
            if self.action_have_vision:
                x_act_obs = self.prepro_obs(x_act_obs.reshape(-1, *x_act_obs.shape[3:]))

        else:
            obs = check(obs).to(**self.tpdv)
            actor_features = self.base(obs)

        # to LSTM
        if self.args.use_LSTM:

            if self.args.tensor_obs:
                rnn_states = rnn_states.squeeze()
                rnn_obs = rnn_obs.squeeze()

                # rnn_states shape: (batch_size, 6, 128)
                # -> (batch_size, 3, 128)  (split hidden and cell)
                # -> (batch_size, 2, 128) (get perception)
                # -> (batch_size*2, 128)
                # repeat for cell
                # repear for action

                # Forward pass LSTM features associated with the state of the perception agents
                hidden_state, cell_state = torch.split(rnn_states, [self.args.num_P + self.args.num_A] * 2, dim=1)


                hidden_state_per_stat, cell_state_per_stat = hidden_state[:, :self.args.num_P, :].reshape(-1, 128), \
                                                             cell_state[:, :self.args.num_P, :].reshape(-1, 128)


                hidden_state_per_stat, cell_state_per_stat = self.f_module_stat(state_per_stat.squeeze(),
                                                                                (hidden_state_per_stat,
                                                                                 cell_state_per_stat))


                if self.args.num_A != 0:
                    # Forward pass LSTM features associated with the state of the action agents
                    hidden_state_act_stat, cell_state_act_stat = hidden_state[:, self.args.num_P:, :].reshape(-1, 128), \
                                                                 cell_state[:, self.args.num_P:, :].reshape(-1, 128)

                    hidden_state_act_stat, cell_state_act_stat = self.f_module_stat(state_act_stat.squeeze(),
                                                                                    (hidden_state_act_stat,
                                                                                     cell_state_act_stat))

                # rnn_states shape: (batch_size, 4, 128)
                # -> (batch_size, 2, 128)  (split hidden and cell)
                # -> (batch_size*2, 128)
                # repeat for cell
                # repear for action

                # forward pass the LSTM features associated with the observations of the perception agents
                # hidden_state_per_obs, cell_state_per_obs = torch.split(rnn_obs, [self.args.num_P] * 2, dim=1)
                if self.action_have_vision and self.args.num_A != 0:
                    hidden_state_obs, cell_state_obs = torch.split(rnn_obs, [self.args.num_P + self.args.num_A] * 2, dim=1)
                    hidden_state_per_obs, cell_state_per_obs = hidden_state_obs[:, :self.args.num_P, :].reshape(-1, 16), \
                                                                 cell_state_obs[:, :self.args.num_P, :].reshape(-1, 16)

                    hidden_state_per_obs, cell_state_per_obs = self.f_module_obs(x_per_obs.squeeze(),
                                                                                 (hidden_state_per_obs,
                                                                                  cell_state_per_obs))

                    # action agent also has observation
                    # forward pass the LSTM features associated with the observations of the action agents
                    hidden_state_act_obs, cell_state_act_obs = hidden_state_obs[:, self.args.num_P:, :].reshape(-1, 16), \
                                                               cell_state_obs[:, self.args.num_P:, :].reshape(-1, 16)

                    hidden_state_act_obs, cell_state_act_obs = self.f_module_obs(x_act_obs.squeeze(),
                                                                                 (hidden_state_act_obs,
                                                                                  cell_state_act_obs))
                else:
                    hidden_state_per_obs, cell_state_per_obs = torch.split(rnn_obs, [self.args.num_P] * 2, dim=1)
                    hidden_state_per_obs, cell_state_per_obs = hidden_state_per_obs.reshape(-1, 16), cell_state_per_obs.reshape(-1, 16)
                    hidden_state_per_obs, cell_state_per_obs = self.f_module_obs(x_per_obs.squeeze(),
                                                                                 (hidden_state_per_obs,
                                                                                  cell_state_per_obs))

                # hidden_state_per_stat: (batch_size*num_P, 128)
                # hidden_state_per_stat.reshape(-1, num_P, 128)

                # these not needed to be returned here
                # rnn_states = torch.cat((hidden_state_per_stat, hidden_state_act_stat,
                #                         cell_state_per_stat, cell_state_act_stat))
                #
                # rnn_obs = torch.cat((hidden_state_per_obs, cell_state_per_obs))

                feat_dict = {}

                # hidden_state_per_stat: (batch_size*num_P, 128)
                # hidden_state_per_stat.reshape(-1, num_P, 128)

                feat_dict['P'] = torch.cat([hidden_state_per_stat, hidden_state_per_obs], dim=1) # concat to 128 + 16 -> 144
                # the dimension of feat_dict is (batch_size*num_agents, 144); the order in the graph should be maintained with the batch right?


                if self.action_have_vision and self.args.num_A != 0:
                    # action agents also have vision
                    # feat_dict['A'] = hidden_state_act_stat
                    feat_dict['A'] = torch.cat([hidden_state_act_stat, hidden_state_act_obs], dim=1)
                elif self.args.num_A != 0:
                    feat_dict['A'] = hidden_state_act_stat
            else:
                actor_features, rnn_states = self.rnn(actor_features, rnn_states)

        elif self.args.use_RNN:
            # it seems this item does not consider communictaion (not supported features)
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        else:
            feat_dict = {}
            feat_dict['P'] = torch.cat([state_per_stat.squeeze(), x_per_obs.squeeze()], dim=1)
            if self.action_have_vision and self.args.num_A != 0:
                # action agents also have vision
                feat_dict['A'] = torch.cat([state_act_stat.squeeze(), x_act_obs.squeeze()], dim=1)
            elif self.args.num_A != 0:
                feat_dict['A'] = state_act_stat.squeeze()


        # need to figure what cent_obs/shared_obs should be?
        actor_features = self.gat(feat_dict, cent_obs, graph_batch, batch_size)
        # state_features.detach()
    

        # actor_features needs to be

        # actor_features = actor_features.squeeze()
        # # action
        # actions, action_log_probs = self.act(actor_features, available_actions, deterministic)

        if self.n_types == 1:
            actor_features = actor_features.reshape(actor_features.shape[0]*actor_features.shape[1], -1)
            all_action_log_probs, dist_entropy_w_o_mean = self.act.get_logits_and_entropy(actor_features, available_actions=None)
            dist_entropy = dist_entropy_w_o_mean.mean()
        elif self.n_types == 2:
            actor_features['P'] = actor_features['P'].reshape(actor_features['P'].shape[0]*actor_features['P'].shape[1], -1)
            actor_features['A'] = actor_features['A'].reshape(actor_features['A'].shape[0]*actor_features['A'].shape[1], -1)

            all_action_log_probs_P, dist_entropy_P = self.act['P'].get_logits_and_entropy(actor_features['P'], available_actions=None)
            all_action_log_probs_A, dist_entropy_A = self.act['A'].get_logits_and_entropy(actor_features['A'], available_actions=None)

            all_action_log_probs_P = all_action_log_probs_P.reshape(batch_size, self.args.num_P, -1)
            all_action_log_probs_A = all_action_log_probs_A.reshape(batch_size, self.args.num_A, -1)
            all_action_log_probs = torch.cat([all_action_log_probs_P, all_action_log_probs_A], dim=1)

            
            dist_entropy_w_o_mean = torch.cat([dist_entropy_P, dist_entropy_A], dim=0)

            all_action_log_probs = all_action_log_probs.reshape(all_action_log_probs.shape[0]*all_action_log_probs.shape[1], -1)
            dist_entropy = dist_entropy_w_o_mean.mean()
        # critic
        # values = self.critic(self.relu(state_features))
        # print('gat_actor_critic line503')
        return all_action_log_probs, dist_entropy
        # return action_log_probs, dist_entropy, values