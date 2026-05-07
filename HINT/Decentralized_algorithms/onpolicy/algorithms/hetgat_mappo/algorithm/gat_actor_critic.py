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
        ### TODO: Hardcoded
        self.args.upsample_x2 = False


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
            self.f_module_initial_obs = nn.LSTMCell(128, 16)
            self.f_module_obs = nn.LSTMCell(16, 16)
            self.f_module_stat = nn.LSTMCell(128, 128)


        else:
            obs_shape = get_shape_from_obs_space(obs_space)
            # print('obs shape ', obs_shape)
            base = CNNBase if len(obs_shape) == 3 else MLPBase
            self.base = base(args, obs_shape)

            if args.use_LSTM:
                self.rnn = LSTMLayer(args, self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
            else:
                self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        # TODO: add hetgat layer 
        # self.gat = HetGATLayer(args, action_space.n, device=device)
        self.gat = HetGATLayer(args, self.hidden_size, device=device)
        # self.act = ACTLayer(action_space, action_space.n, self._use_orthogonal, self._gain)
        self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain)
        self.critic = nn.Linear(9, 1)
        self.relu = nn.ReLU()
        self.to(device)

        # self.action_have_vision = ('Ocean' in self.args.env_name)
        self.action_have_vision = ('Ocean' in self.args.env_name or 'Fire' in self.args.env_name) # FC action agent does not have vision, but place holder data would be informed
        print('gat_actor_critic, action_have_vision', self.action_have_vision)
        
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
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)


        if self.args.tensor_obs:
            x_per_stat, x_act_stat, x_per_obs, x_act_obs = self.get_states_obs_from_tensor(obs)
            x_per_stat, x_act_stat, x_per_obs, x_act_obs = check(x_per_stat).to(**self.tpdv), check(x_act_stat).to(**self.tpdv), \
                                                check(x_per_obs).to(**self.tpdv), check(x_act_obs).to(**self.tpdv)

            if self.args.upsample_x2:
                x_per_stat = self.upsample_stat(x_per_stat[None, :])  # Send to upsample layer with extra batch dimension
                x_per_stat = torch.squeeze(x_per_stat, 0)  # Remove extra batch dimension

                if self.args.num_A != 0:
                    x_act_stat = self.upsample_stat(x_act_stat[None, :])
                    x_act_stat = torch.squeeze(x_act_stat, 0)
            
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
                rnn_obs = check(rnn_obs).to(**self.tpdv)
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


        else:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        actor_features = self.gat(feat_dict, cent_obs, graph, batch_size)
        state_features = None


        actor_features = actor_features.squeeze()
        # action
        # print('gat_actor_critic.py line250, actor_features, available_actions, deterministic', actor_features, available_actions, deterministic)
        actions, action_log_probs = self.act(actor_features, available_actions, deterministic)
        all_action_log_probs = self.act.get_logits(actor_features, available_actions)
        # print('gat_actor_critic.py line253 actions, action_log_probs, all_action_log_probs', actions, action_log_probs, all_action_log_probs)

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
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)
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
                rnn_obs = check(rnn_obs).to(**self.tpdv)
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
        # action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)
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
                rnn_obs = check(rnn_obs).to(**self.tpdv)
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
        # state_features.detach()
    

        # actor_features needs to be

        # actor_features = actor_features.squeeze()
        # # action
        # actions, action_log_probs = self.act(actor_features, available_actions, deterministic)


        actor_features = actor_features.reshape(actor_features.shape[0]*actor_features.shape[1], -1)
        
        all_action_log_probs, dist_entropy = self.act.get_logits_and_entropy(actor_features, available_actions)
        
    
        # critic
        # values = self.critic(self.relu(state_features))
        # print('gat_actor_critic line503')
        return all_action_log_probs, dist_entropy
        # return action_log_probs, dist_entropy, values    
    
# class GAT_Actor(nn.Module):
#     def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
#         super(GAT_Actor, self).__init__()
#         self.args = args
#         self.hidden_size = args.hidden_size
#         self.hetnet_hidden_size = args.hetnet_hidden_dim
#         self.hetnet_num_heads = args.hetnet_num_heads
#         self._gain = args.gain
#         self._use_orthogonal = args.use_orthogonal
#         self._use_policy_active_masks = args.use_policy_active_masks
#         self.input_shape = obs_space[0]
#         self.device = device
#         self.tpdv = dict(dtype=torch.float32, device=device)
#         # TODO: initialize nn params with orthogonal
#         self.fc1 = nn.Linear(self.input_shape, self.hidden_size, device=self.device)
#         self.rnn = nn.GRUCell(self.hidden_size, self.hidden_size, device=self.device)
#         self.relu = nn.ReLU()
#         in_dim = {'P':self.hidden_size, 'A':self.hidden_size, 'X':self.hidden_size, 'state':9}
#         hid_dim = {'P':self.hetnet_hidden_size, 'A':self.hetnet_hidden_size,
#                 'X': self.hetnet_hidden_size, 'state':self.hetnet_hidden_size}
#         hid_dim_input = {'P':self.hetnet_hidden_size*self.hetnet_num_heads, 
#                         'A':self.hetnet_hidden_size*self.hetnet_num_heads,
#                         'X': self.hetnet_hidden_size*self.hetnet_num_heads,
#                         'state':self.hetnet_hidden_size*self.hetnet_num_heads}
#         out_dim = {'P': self.hidden_size, 'A':self.hidden_size, 'X':self.hidden_size, 'state':9}
#         self.hetgat_layer1 = MultiHeteroGATLayerReal(in_dim, hid_dim,
#                                                       args.hetnet_num_heads, action_have_vision=True)
#         self.hetgat_layer2 = MultiHeteroGATLayerReal(hid_dim_input, out_dim,
#                                                       args.hetnet_num_heads, merge='avg')
#         self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain)
#         self.n_agents = 3
#         self.to(self.device)
        
#     def forward(self, obs, cent_obs, rnn_states, masks, 
#                 available_actions=None, deterministic=False, graph=None,batch_size=1):
#         obs = check(obs).to(**self.tpdv)
#         if cent_obs is not None:
#             cent_obs = check(cent_obs).to(**self.tpdv)
#         rnn_states = check(rnn_states).to(**self.tpdv)
#         masks = check(masks).to(**self.tpdv)
#         if available_actions is not None:
#             available_actions = check(available_actions).to(**self.tpdv)
#         obs = obs.view(batch_size, self.n_agents, -1)
#         rnn_states = rnn_states.view(batch_size, self.n_agents, -1)
        
#         per_obs = self.relu(self.fc1(obs))
        
#         rnn_states = self.rnn(per_obs.reshape(-1, self.hidden_size), rnn_states.reshape(-1, self.hidden_size))
#         feat_dict = {}
#         feat_dict['P'] = per_obs
#         feat_dict['state'] = cent_obs
        
#         h1 = self.hetgat_layer1(graph.to(self.device), feat_dict)
#         q_out = self.hetgat_layer2(graph, h1, last_layer = True)
#         x = q_out['P'].view(batch_size,self.args.num_P,-1)
#         state = q_out['state']
        
#         # action
#         actions, action_log_probs = self.act(x.squeeze(), available_actions, deterministic)
#         return actions, action_log_probs, rnn_states.unsqueeze(1), state
    
#     def evaluate_actions(self, obs, cent_obs, rnn_states, action, masks, available_actions=None,
#                          active_masks=None,graph_batch=None,batch_size=1):
#         obs = check(obs).to(**self.tpdv)
#         cent_obs = check(cent_obs).to(**self.tpdv)
#         rnn_states = check(rnn_states).to(**self.tpdv)
#         action = check(action).to(**self.tpdv)
#         masks = check(masks).to(**self.tpdv)
#         if available_actions is not None:
#             available_actions = check(available_actions).to(**self.tpdv)

#         if active_masks is not None:
#             active_masks = check(active_masks).to(**self.tpdv)

#         obs = obs.view(batch_size, self.n_agents, -1)
#         rnn_states = rnn_states.view(batch_size, self.n_agents, -1)
        
#         per_obs = self.relu(self.fc1(obs))
        
#         rnn_states = self.rnn(per_obs.reshape(-1, self.hidden_size), rnn_states.reshape(-1, self.hidden_size))
#         feat_dict = {}
#         feat_dict['P'] = per_obs
#         feat_dict['state'] = cent_obs
        
#         h1 = self.hetgat_layer1(graph_batch, feat_dict)
#         q_out = self.hetgat_layer2(graph_batch, h1, last_layer = True)
#         x = q_out['P'].view(batch_size*self.args.num_P, -1)
#         state = q_out['state']
        
#         action_log_probs, dist_entropy = self.act.evaluate_actions(x.squeeze(),
#                                                                    action, available_actions,
#                                                                    active_masks=
#                                                                    active_masks if self._use_policy_active_masks
#                                                                    else None)

#         return action_log_probs, dist_entropy, state
    
class GAT_Critic(nn.Module):
    """
    Critic network class for MAPPO. Outputs value function predictions given centralized input (MAPPO) or
                            local observations (IPPO).
    :param args: (argparse.Namespace) arguments containing relevant model information.
    :param cent_obs_space: (gym.Space) (centralized) observation space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self, args, cent_obs_space, device=torch.device("cpu")):
        super(GAT_Critic, self).__init__()
        self.args = args
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._use_popart = args.use_popart

        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        # print('cent_obs_space', cent_obs_space)
        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        # self.cent_obs_shape = cent_obs_shape
        base = CNNBase if len(cent_obs_shape) == 3 else MLPBase
        self.base = base(args, cent_obs_shape)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            if args.use_LSTM:
                # self.rnn = LSTMLayer(args, self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
                self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
            else:
                self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_popart:
            self.v_out = init_(PopArt(self.hidden_size, 1, device=device))
        else:
            self.v_out = init_(nn.Linear(self.hidden_size, 1))

        self.to(device)

    def forward(self, cent_obs, rnn_states, masks):
        """
        Compute actions from the given inputs.
        :param cent_obs: (np.ndarray / torch.Tensor) observation inputs into network.
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if RNN states should be reinitialized to zeros.
        :return values: (torch.Tensor) value function predictions.
        :return rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        # print('cent_obs_shape: ', cent_obs.shape) # [n_agents, 8] why??
        cent_obs = check(cent_obs).to(**self.tpdv)
        ### TODOs: Must change this
        # if cent_obs.shape[-1] != 15: # [3, 8]
        #     cent_obs = torch.concat([cent_obs, cent_obs], dim=-1)
        #     cent_obs = cent_obs[:,:-1]
        ###
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        critic_features = self.base(cent_obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            if self.args.use_LSTM:
                # critic_features, rnn_states = self.rnn(critic_features, rnn_states) # not currently working
                ### TODOs: Must change this
                # print('rnn, critic_features, rnn_states, masks', critic_features.shape, rnn_states.shape, masks.shape) # [3, 128], [7, 1, 128], [7, 1]
                # rnn_states = rnn_states[:3]
                # masks = masks[:3]
                ###
                critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks)
            else:
                critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks) #


        values = self.v_out(critic_features)

        return values, rnn_states
