from tkinter.messagebox import NO
from turtle import forward
import torch.nn as nn
import torch
import torch.nn.functional as F
from Decentralized_algorithms.onpolicy.algorithms.hetgat.graphs.fastreal import MultiHeteroGATLayerReal
"""HetGAT module"""

class HetGATLayer(nn.Module):
    def __init__(self, args, outputs_dim, device = torch.device('cpu')):
        super(HetGATLayer, self).__init__()
        self.hidden_size = args.hidden_size
        self.hetnet_hidden_size = args.hetnet_hidden_dim
        self.hetnet_num_heads = args.hetnet_num_heads
        self.device = device
        self.args = args
        self.outputs_dim = outputs_dim
        self.n_types = self.args.n_types # implement a better to deal with different number of agent types
        self.action_have_vision = 'Ocean' in self.args.env_name or 'Fire' in self.args.env_name # FC action agent actually does not have vison, but place holder data would be processed for simplicity
        if self.n_types == 2:
            print('self.args.num_P, self.args.num_A', self.args.num_P, self.args.num_A)
            state_len = 2 * self.args.num_P + 2 * self.args.num_A + 1
            if 'Ocean' in self.args.env_name:
                state_len += 2 * self.args.num_dest
                state_len += self.args.num_P
                if self.args.limited_refuel:
                    state_len += self.args.num_A
            elif 'Predator' in self.args.env_name:
                state_len += 2 * self.args.nenemies
            in_dim = {'P':self.hidden_size, 'A':self.hidden_size, 'X':self.hidden_size, 'state':state_len}
            hid_dim = {'P':self.hetnet_hidden_size, 'A':self.hetnet_hidden_size, 'state':self.hetnet_hidden_size}
            hid_dim_input = {'P':self.hetnet_hidden_size*self.hetnet_num_heads,
                            'A':self.hetnet_hidden_size*self.hetnet_num_heads,
                            'state':self.hetnet_hidden_size*self.hetnet_num_heads}
            out_dim = {'P':self.hidden_size, 'A':self.hidden_size, 'state':state_len}

            if self.args.tensor_obs:
                in_dim['P'] = 128 + 16 # input dimension of perception agents is equal to the sum of state dim and obs dim
                # in_dim['A'] = 128 # dimension
                if self.action_have_vision:  # Ocean Env
                    in_dim['A'] = 128 + 16 # action agents also have vision
                else: # PCP Env, FC Env
                    in_dim['A'] = 128

        elif self.n_types == 3:
            in_dim = {'P':self.hidden_size, 'A':self.hidden_size, 'X':self.hidden_size, 'state':9}
            hid_dim = {'P':self.hetnet_hidden_size, 'A':self.hetnet_hidden_size,
                    'X': self.hetnet_hidden_size, 'state':self.hetnet_hidden_size}
            hid_dim_input = {'P':self.hetnet_hidden_size*self.hetnet_num_heads, 
                            'A':self.hetnet_hidden_size*self.hetnet_num_heads,
                            'X': self.hetnet_hidden_size*self.hetnet_num_heads,
                            'state':self.hetnet_hidden_size*self.hetnet_num_heads}
            out_dim = {'P': self.outputs_dim, 'A':self.outputs_dim, 'X':self.outputs_dim, 'state':9}

        else:
            raise NotImplementedError

        if self.args.num_comm_layers == 2:
            self.hetgat_layer1 = MultiHeteroGATLayerReal(in_dim, hid_dim, self.hetnet_num_heads, device=self.device,
                                                         action_have_vision=self.action_have_vision)
            self.hetgat_layer2 = MultiHeteroGATLayerReal(hid_dim_input, out_dim, self.hetnet_num_heads, device=self.device,
                                                         action_have_vision=self.action_have_vision, merge='avg')
        elif self.args.num_comm_layers == 1:
            self.hetgat_layer2 = MultiHeteroGATLayerReal(in_dim, out_dim, self.hetnet_num_heads, device=self.device,
                                                         action_have_vision=self.action_have_vision, merge='avg')  

        self.norm = nn.LayerNorm(outputs_dim)

    def forward(self, feat_dict, cent_obs, graph_batch, batch_size):
        if self.args.num_comm_layers == 2:
            h1 = self.hetgat_layer1(graph_batch.to(self.device), feat_dict)
            q_out= self.hetgat_layer2(graph_batch.to(self.device), h1, last_layer=True)
            
            if self.args.num_A == 0 and self.args.num_X == 0:
                x = q_out['P'].view(batch_size,self.args.num_P,-1)
            elif self.args.num_X == 0:
                # x = torch.cat((q_out['P'].view(batch_size,self.args.num_P,-1), q_out['A'].view(batch_size,self.args.num_A,-1)), dim=1)
                x = {
                    'P': q_out['P'].view(batch_size, self.args.num_P,-1),
                    'A': q_out['A'].view(batch_size, self.args.num_A,-1)
                }
            
            return x
        elif self.args.num_comm_layers == 1:
            q_out= self.hetgat_layer2(graph_batch.to(self.device), feat_dict, last_layer=True)
            if self.args.num_A == 0 and self.args.num_X == 0:
                x = q_out['P'].view(batch_size,self.args.num_P,-1)
            elif self.args.num_X == 0:
                # x = torch.cat((q_out['P'].view(batch_size,self.args.num_P,-1), q_out['A'].view(batch_size,self.args.num_A,-1)), dim=1)
                x = {
                    'P': self.norm(F.relu(q_out['P'].view(batch_size, self.args.num_P,-1))+feat_dict['P'].view(batch_size, self.args.num_P,-1)),
                    'A': self.norm(F.relu(q_out['A'].view(batch_size, self.args.num_A,-1))+feat_dict['A'].view(batch_size, self.args.num_A,-1))
                }
            return x