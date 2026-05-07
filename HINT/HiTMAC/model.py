from __future__ import division
import torch
import numpy as np
import torch.nn as nn
from gym import spaces
import torch.nn.functional as F
from torch.autograd import Variable

from HiTMAC.utils import norm_col_init, weights_init
from HiTMAC.perception import NoisyLinear, BiRNN, AttentionLayer

# HetNet
from ICHTDS.student_model.HetGAT_Policy import HetGAT_Policy

def build_model(obs_space, action_space, args, device):
    name = args.model

    if 'single' in name and not 'het' in name:
        model = A3C_Single(obs_space, action_space, args, device)
    elif 'single' in name and 'het' in name:
        model = A3C_Single_Het(obs_space, action_space, args, device)
    elif 'multi' in name and not 'het' in name:
        model = A3C_Multi(obs_space, action_space, args, device)
    elif 'multi' in name and 'het' in name:
        model = A3C_Multi_Het(obs_space, action_space, args, device)    

    model.train()
    return model

def build_policy_bc(args, obs_space, action_space, device):
    
    if 'bc' in args.bc_env:
        policy = HetGAT_Policy(args, obs_space[0], action_space[0], device)

    else:
        ValueError("Invalid env_id format. Must contain '-bc'.")

    policy.actor.train()
    return policy

def build_policy_bc(args, obs_space, action_space, device):
    
    if 'bc' in args.bc_env:
        policy = HetGAT_Policy(args, obs_space[0], action_space[0], device)

    else:
        ValueError("Invalid env_id format. Must contain '-bc'.")

    policy.actor.train()
    return policy.actor


def wrap_action(self, action):
    action = np.squeeze(action)
    out = action * (self.action_high - self.action_low) / 2 + (self.action_high + self.action_low) / 2.0
    return out


def sample_action(mu_multi, sigma_multi, device, test=False):
    # discrete
    logit = mu_multi
    prob = F.softmax(logit, dim=-1)
    all_log_prob = F.log_softmax(logit, dim=-1)
    entropy = -(all_log_prob * prob).sum(-1, keepdim=True)
    if test:
        action = prob.max(-1)[1].data
        action_env = action.cpu().numpy()  # np.squeeze(action.cpu().numpy(), axis=0)
        log_prob = None 
    else:
        action = prob.multinomial(1).data
        log_prob = all_log_prob.gather(1, Variable(action))  # [num_agent, 1] # comment for sl slave
        action_env = action.squeeze(0)

    return action_env, entropy, log_prob, all_log_prob


class ValueNet(nn.Module):
    def __init__(self, input_dim, head_name, num=1):
        super(ValueNet, self).__init__()
        if 'ns' in head_name:
            self.noise = True
            self.critic_linear = NoisyLinear(input_dim, num, sigma_init=0.017)
        else:
            self.noise = False
            self.critic_linear = nn.Linear(input_dim, num)
            self.critic_linear.weight.data = norm_col_init(self.critic_linear.weight.data, 0.1)
            self.critic_linear.bias.data.fill_(0)

    def forward(self, x):
        value = self.critic_linear(x)
        return value

    def sample_noise(self):
        if self.noise:
            self.critic_linear.sample_noise()

    def remove_noise(self):
        if self.noise:
            self.critic_linear.sample_noise()


class AMCValueNet(nn.Module):
    def __init__(self, input_dim, head_name, num=1, device=torch.device('cpu')):
        super(AMCValueNet, self).__init__()
        self.head_name = head_name
        self.device = device

        if 'ns' in head_name:
            self.noise = True
            self.critic_linear = NoisyLinear(input_dim, num, sigma_init=0.017)
        if 'onlyJ' in head_name:
            self.noise = False
            self.critic_linear = nn.Linear(input_dim, num)
            self.critic_linear.weight.data = norm_col_init(self.critic_linear.weight.data, 0.1)
            self.critic_linear.bias.data.fill_(0)
        else:
            self.noise = False
            self.critic_linear = nn.Linear(2 * input_dim, num)
            self.critic_linear.weight.data = norm_col_init(self.critic_linear.weight.data, 0.1)
            self.critic_linear.bias.data.fill_(0)

            self.attention = AttentionLayer(input_dim, input_dim, device)
        self.feature_dim = input_dim

    def forward(self, x, goal):
        _, feature_dim = x.shape
        value = []

        coalition = x.view(-1, feature_dim)
        n = coalition.shape[0]

        feature = torch.zeros([self.feature_dim]).to(self.device)
        value.append(self.critic_linear(torch.cat([feature, coalition[0]])))
        for j in range(1, n):
            _, feature = self.attention(coalition[:j].unsqueeze(0))
            value.append(self.critic_linear(torch.cat([feature.squeeze(), coalition[j]])))  # delta f = f[:j]-f[:j-1]

        # mean and sum
        value = torch.cat(value).sum()

        return value.unsqueeze(0)

    def sample_noise(self):
        if self.noise:
            self.critic_linear.sample_noise()

    def remove_noise(self):
        if self.noise:
            self.critic_linear.sample_noise()

class AMCValueDistNet(nn.Module):
    def __init__(self, input_dim, head_name, num, permutation, n_permutation_sample, device=torch.device('cpu')):
        super(AMCValueDistNet, self).__init__()
        self.head_name = head_name
        self.device = device

        if 'ns' in head_name:
            self.noise = True
            self.critic_linear = NoisyLinear(input_dim, num, sigma_init=0.017)
        if 'onlyJ' in head_name:
            self.noise = False
            self.critic_linear = nn.Linear(input_dim, num)
            self.critic_linear.weight.data = norm_col_init(self.critic_linear.weight.data, 0.1)
            self.critic_linear.bias.data.fill_(0)
        else:
            self.noise = False
            self.critic_linear = nn.Linear(2 * input_dim, num)
            self.critic_linear.weight.data = norm_col_init(self.critic_linear.weight.data, 0.1)
            self.critic_linear.bias.data.fill_(0)

            self.attention = AttentionLayer(input_dim, input_dim, device)
        self.feature_dim = input_dim
        self.permutation = permutation
        self.n_permutation_sample = n_permutation_sample

    def forward(self, x, goal):
        _, feature_dim = x.shape

        if self.permutation:
            value_list = torch.zeros((x.size(0), self.n_permutation_sample), device=self.device)

            for i in range(self.n_permutation_sample):
                perm_indices = torch.randperm(x.size(0))
                permuted_x = x[perm_indices]
                value = torch.zeros((x.size(0), 1), device=self.device)

                coalition = permuted_x.view(-1, feature_dim)
                n = coalition.shape[0]

                feature = torch.zeros([self.feature_dim]).to(self.device)
                value[0] = self.critic_linear(torch.cat([feature, coalition[0]]))

                for j in range(1, n):
                    _, feature = self.attention(coalition[:j].unsqueeze(0))
                    value[j] = self.critic_linear(torch.cat([feature.squeeze(), coalition[j]]))  # delta f = f[:j]-f[:j-1]

                # Restore values to their original order
                original_indices = perm_indices.argsort()
                value_list[:,i] = value[original_indices].squeeze(-1)

            # mean across all permutations
            averaged_value = value_list.mean(dim=1)
            value = averaged_value

        else:
            value = []

            coalition = x.view(-1, feature_dim)
            n = coalition.shape[0]

            feature = torch.zeros([self.feature_dim]).to(self.device)
            value.append(self.critic_linear(torch.cat([feature, coalition[0]])))
            for j in range(1, n):
                _, feature = self.attention(coalition[:j].unsqueeze(0))
                value.append(self.critic_linear(torch.cat([feature.squeeze(), coalition[j]])))  # delta f = f[:j]-f[:j-1]

            # mean and sum
            value = torch.cat(value).sum()
            value = value.unsqueeze(0)

        return value.unsqueeze(1)

    def sample_noise(self):
        if self.noise:
            self.critic_linear.sample_noise()

    def remove_noise(self):
        if self.noise:
            self.critic_linear.sample_noise()            


class PolicyNet(nn.Module):
    def __init__(self, input_dim, action_space, head_name, device):
        super(PolicyNet, self).__init__()
        self.head_name = head_name
        self.device = device
        num_outputs = action_space.n

        if 'ns' in head_name:
            self.noise = True
            self.actor_linear = NoisyLinear(input_dim, num_outputs, sigma_init=0.017)
        else:
            self.noise = False
            # self.hidden_linear = nn.Linear(input_dim, input_dim // 2)
            # self.actor_linear = nn.Linear(input_dim // 2, num_outputs)
            self.actor_linear = nn.Linear(input_dim, num_outputs)
            
            # init layers
            # self.hidden_linear.weight.data = norm_col_init(self.hidden_linear.weight.data, 0.1)
            # self.hidden_linear.bias.data.fill_(0)
            self.actor_linear.weight.data = norm_col_init(self.actor_linear.weight.data, 0.1)
            self.actor_linear.bias.data.fill_(0)
            

    def forward(self, x, test=False):
        # x = F.relu(self.hidden_linear(x))
        embedding = self.actor_linear(x)
        mu = F.relu(embedding)
        sigma = torch.ones_like(mu)
        action, entropy, log_prob, all_log_prob = sample_action(mu, sigma, self.device, test)

        ####
        self.embedding = embedding.detach().cpu().numpy()
        ####
        return action, entropy, log_prob, all_log_prob

    def sample_noise(self):
        if self.noise:
            self.actor_linear.sample_noise()
            self.actor_linear2.sample_noise()
    
    def remove_noise(self):
        if self.noise:
            self.actor_linear.sample_noise()
            self.actor_linear2.sample_noise()


class EncodeBiRNN(torch.nn.Module):
    def __init__(self, dim_in, lstm_out=128, head_name='birnn_lstm', device=None):
        super(EncodeBiRNN, self).__init__()
        self.head_name = head_name

        self.encoder = BiRNN(dim_in, int(lstm_out / 2), 1, device, 'gru')

        self.feature_dim = self.encoder.feature_dim
        self.global_feature_dim = self.encoder.feature_dim
        self.apply(weights_init)
        self.train()

    def forward(self, inputs):
        x = inputs
        cn, hn = self.encoder(x)

        feature = cn  # shape: [bs, num_camera, lstm_dim]

        global_feature = hn.permute(1, 0, 2).reshape(-1)

        return feature, global_feature


class EncodeLinear(torch.nn.Module):
    def __init__(self, dim_in, dim_out=32, head_name='lstm', device=None):
        super(EncodeLinear, self).__init__()

        self.features = nn.Sequential(
            nn.Linear(dim_in, dim_out),
            nn.ReLU(inplace=True),
            nn.Linear(dim_out, dim_out),
            nn.ReLU(inplace=True)
        )

        self.head_name = head_name
        self.feature_dim = dim_out
        self.train()

    def forward(self, inputs):
        x = inputs
        feature = self.features(x)
        return feature

class A3C_Single(torch.nn.Module):  # single vision Tracking
    def __init__(self, obs_space, action_spaces, args, device=torch.device('cpu')):
        super(A3C_Single, self).__init__()
        self.n = len(obs_space)
        obs_dim = obs_space[0].shape[1]

        lstm_out = args.lstm_out
        head_name = args.model

        self.head_name = head_name

        self.encoder = AttentionLayer(obs_dim, lstm_out, device)
        self.critic = ValueNet(lstm_out, head_name, 1)
        self.actor = PolicyNet(lstm_out, action_spaces[0], head_name, device)

        self.train()
        self.device = device

    def forward(self, inputs, test=False):
        data = Variable(inputs, requires_grad=True)
        _, feature = self.encoder(data)

        actions, entropies, log_probs, all_log_probs = self.actor(feature, test)
        values = self.critic(feature)

        return values, actions, entropies, log_probs, all_log_probs

    def sample_noise(self):
        self.actor.sample_noise()
        self.actor.sample_noise()

    def remove_noise(self):
        self.actor.remove_noise()
        self.actor.remove_noise()


class A3C_Single_Het(torch.nn.Module):  # single vision Tracking
    def __init__(self, obs_space, action_spaces, args, device=torch.device('cpu')):
        super(A3C_Single_Het, self).__init__()

        obs_space_P = obs_space[0]
        obs_space_A = obs_space[1]

        act_space_P = action_spaces[0]
        act_space_A = action_spaces[1]

        self.num_agents_P, self.num_targets_P, self.obs_dim_P = obs_space_P.shape
        self.num_agents_A, self.num_targets_A, self.obs_dim_A = obs_space_A.shape

        lstm_out = args.lstm_out
        head_name = args.model
        self.head_name = head_name

        self.encoder_P = AttentionLayer(self.obs_dim_P, lstm_out, device)
        self.encoder_A = AttentionLayer(self.obs_dim_A, lstm_out, device)

        self.critic_P = ValueNet(lstm_out, head_name, 1)
        self.actor_P = PolicyNet(lstm_out, act_space_P[0], head_name, device)

        self.critic_A = ValueNet(lstm_out, head_name, 1)
        self.actor_A = PolicyNet(lstm_out, act_space_A[0], head_name, device)

        self.train()
        self.device = device

    def forward(self, inputs, test=False):
        state_P, state_A = inputs

        _, feature_P = self.encoder_P(state_P)
        _, feature_A = self.encoder_A(state_A)  

        actions_P, entropies_P, log_probs_P, all_log_probs_P  = self.actor_P(feature_P, test)
        actions_A, entropies_A, log_probs_A, all_log_probs_A = self.actor_A(feature_A, test)

        values_P = self.critic_P(feature_P)
        values_A = self.critic_A(feature_A)

        values = [values_P, values_A]
        actions = [actions_P, actions_A]
        entropies = [entropies_P, entropies_A]
        log_probs = [log_probs_P, log_probs_A]
        all_log_probs = [all_log_probs_P, all_log_probs_A]

        return values, actions, entropies, log_probs, all_log_probs

    def sample_noise(self):
        self.actor_P.sample_noise()
        self.actor_P.sample_noise()

        self.actor_A.sample_noise()
        self.actor_A.sample_noise()

    def remove_noise(self):
        self.actor_P.remove_noise()
        self.actor_P.remove_noise()

        self.actor_A.sample_noise()
        self.actor_A.sample_noise()



class A3C_Multi(torch.nn.Module):
    def __init__(self, obs_space, action_spaces, args, device=torch.device('cpu')):
        super(A3C_Multi, self).__init__()
        self.num_agents, self.num_targets, self.obs_dim = obs_space.shape

        lstm_out = args.lstm_out
        head_name = args.model
        self.head_name = head_name

        self.encoder = EncodeLinear(self.obs_dim, lstm_out, head_name, device)
        feature_dim = self.encoder.feature_dim

        self.attention = AttentionLayer(feature_dim, lstm_out, device)
        feature_dim = self.attention.feature_dim

        # create actor & critic
        self.actor = PolicyNet(feature_dim, spaces.Discrete(2), head_name, device)

        if 'shap' in head_name:
            self.ShapleyVcritic = AMCValueNet(feature_dim, head_name, 1, device)
        else:
            self.critic = ValueNet(feature_dim, head_name, 1)

        self.train()
        self.device = device

    def forward(self, inputs, test=False):
        pos_obs = inputs

        feature_target = Variable(pos_obs, requires_grad=True)
        feature_target = self.encoder(feature_target)  # num_agent, num_target, feature_dim
        
        feature_target = feature_target.reshape(-1, self.encoder.feature_dim).unsqueeze(0)  # [1, agent*target, feature_dim]
        feature, global_feature = self.attention(feature_target)  # num_agents, feature_dim
        feature = feature.squeeze()

        self.global_feature = global_feature

        actions, entropies, log_probs, all_log_probs = self.actor(feature, test)
        actions = actions.reshape(self.num_agents, self.num_targets, -1)

        if 'shap' not in self.head_name:
            values = self.critic(global_feature)
        else:
            values = self.ShapleyVcritic(feature, actions)  # shape [1,1]

        return values, actions, entropies, log_probs, all_log_probs

    def sample_noise(self):
        self.actor.sample_noise()
        self.actor.sample_noise()

    def remove_noise(self):
        self.actor.remove_noise()
        self.actor.remove_noise()

class A3C_Multi_Het(torch.nn.Module):
    def __init__(self, obs_space, action_spaces, args, device=torch.device('cpu')):
        super(A3C_Multi_Het, self).__init__()

        obs_space_P = obs_space[0]
        obs_space_A = obs_space[1]

        self.num_agents_P, self.num_targets_P, self.obs_dim_P = obs_space_P.shape
        self.num_agents_A, self.num_targets_A, self.obs_dim_A = obs_space_A.shape

        lstm_out = args.lstm_out
        head_name = args.model
        self.head_name = head_name

        self.env_name = args.env_name

        # permutation = args.permutation
        # n_permutation_sample = args.permutation_sample

        self.encoder_P = EncodeLinear(self.obs_dim_P, lstm_out, head_name, device)
        self.encoder_A = EncodeLinear(self.obs_dim_A, lstm_out, head_name, device)
        feature_dim = self.encoder_P.feature_dim

        self.attention = AttentionLayer(feature_dim, lstm_out, device)
        feature_dim = self.attention.feature_dim

        # create actor & critic
        self.actor = PolicyNet(feature_dim, spaces.Discrete(2), head_name, device)

        if 'shap' in head_name and not 'dist' in head_name:
            self.ShapleyVcritic = AMCValueNet(feature_dim, head_name, 1, device)
        elif 'shap' in head_name and 'dist' in head_name:
            self.ShapleyVcritic = AMCValueDistNet(feature_dim, head_name, 1, permutation, n_permutation_sample, device)    
        else:
            self.critic = ValueNet(feature_dim, head_name, 1)

        self.train()
        self.device = device

    def forward(self, inputs, test=False):
        state_P, state_A = inputs

        num_elements_P = state_P.shape[0] * state_P.shape[1]
        num_elements_A = state_A.shape[0] * state_A.shape[1]

        feature_target_P = self.encoder_P(state_P)  # num_agent, num_target, feature_dim
        feature_target_A = self.encoder_A(state_A)  # num_agent, num_target, feature_dim
        feature_target = torch.cat((feature_target_P.view(-1, self.encoder_P.feature_dim), 
                                    feature_target_A.view(-1, self.encoder_A.feature_dim))).unsqueeze(0) # [1, agent*target, feature_dim]

        feature, global_feature = self.attention(feature_target)  # num_agents, feature_dim
        feature = feature.squeeze()

        actions, entropies, log_probs, all_log_probs = self.actor(feature, test = test)
        
        #################
        if "Ocean" in self.env_name:
            exp_featurs_P = feature[:num_elements_P].view(state_P.shape[0], state_P.shape[1], feature.shape[-1])
            action_embedding_p = self.actor.embedding[:num_elements_P].reshape(state_P.shape[0], state_P.shape[1], 2)

            # self.exp_features_P_1 = exp_featurs_P[:, :state_A.shape[0], :]
            # self.exp_features_P_2 = exp_featurs_P[:, state_A.shape[0]:, :]
            # self.exp_features_P = feature[:num_elements_P].detach().cpu().numpy()
            # self.exp_features_action_P = self.actor.embedding[:num_elements_P]

            self.exp_features_P_1 = exp_featurs_P[:, :state_A.shape[0], :].reshape(-1, feature.shape[-1]).detach().cpu().numpy()
            self.exp_features_P_2 = exp_featurs_P[:, state_A.shape[0]:, :].reshape(-1, feature.shape[-1]).detach().cpu().numpy()
            self.exp_features_A = feature[num_elements_P:num_elements_P + num_elements_A].detach().cpu().numpy()

            # self.exp_features_raw_P_1 = state_P[:, :state_A.shape[0], :].reshape(-1, state_P.shape[2]).detach().cpu().numpy()
            # self.exp_features_raw_P_2 = state_P[:, state_A.shape[0]:, :].reshape(-1, state_P.shape[2]).detach().cpu().numpy()
            # self.exp_features_raw_A = state_A.reshape(-1, state_A.shape[2]).detach().cpu().numpy()

            # self.exp_features_P_1 = state_P[:, :state_A.shape[0], :].reshape(-1, state_P.shape[2]).detach().cpu().numpy()
            # self.exp_features_P_2 = state_P[:, state_A.shape[0]:, :].reshape(-1, state_P.shape[2]).detach().cpu().numpy()
            # self.exp_features_A = state_A.reshape(-1, state_A.shape[2]).detach().cpu().numpy()


            self.exp_features_action_P_1 = action_embedding_p[:, :state_A.shape[0], :].reshape(-1, 2)
            self.exp_features_action_P_2 = action_embedding_p[:, state_A.shape[0]:, :].reshape(-1, 2)
            self.exp_features_action_A = self.actor.embedding[num_elements_P:num_elements_P + num_elements_A]

            # self.exp_input = inputs
            self.exp_global_feature = global_feature.detach().cpu().numpy()
        ##################
        
        action_P, action_A = actions[:num_elements_P], actions[num_elements_P:num_elements_P + num_elements_A]

        action_P = action_P.reshape(state_P.shape[0], state_P.shape[1])
        action_A = action_A.reshape(state_A.shape[0], state_A.shape[1])

        actions = [action_P, action_A]    

        if 'shap' not in self.head_name:
            values = self.critic(global_feature)
        else:
            values = self.ShapleyVcritic(feature, actions)  # shape [1,1]

        return values, actions, entropies, log_probs, all_log_probs

    def sample_noise(self):
        self.actor.sample_noise()
        self.actor.sample_noise()

    def remove_noise(self):
        self.actor.remove_noise()
        self.actor.remove_noise()        