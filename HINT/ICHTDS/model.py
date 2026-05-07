from __future__ import division
import torch
import numpy as np
import torch.nn as nn
from gym import spaces
import torch.nn.functional as F
from torch.autograd import Variable

from HiTMAC.utils import norm_col_init, weights_init
from HiTMAC.perception import NoisyLinear, BiRNN, AttentionLayer
from HiTMAC.model import A3C_Single, A3C_Multi, A3C_Multi_Het

# HetNet
from ICHTDS.student_model.HetGAT_Policy import HetGAT_Policy

# this code includes 

def build_teacher_model(obs_space, action_space, args, device):
    name = args.model

    if 'single' in name:
        model = A3C_Single(obs_space, action_space, args, device)
    elif 'multi' in name and not 'het' in name:
        model = A3C_Multi(obs_space, action_space, args, device)
    elif 'multi' in name and 'het' in name:
        model = A3C_Multi_Het(obs_space, action_space, args, device)    

    model.train()
    return model

def build_student_model(args, obs_space, action_space, device):
    
    if 'bc' in args.student_env:
        if args.student_model == "HetGAT":
            policy = HetGAT_Policy(args, obs_space[0], action_space[0], device)
            # if args.n_types == 2:
            #     policy = HetGAT_Policy(args, obs_space[0], [action_space[0], action_space[-1]], device)
            # elif args.n_types == 1:
            #     policy = HetGAT_Policy(args, obs_space[0], action_space[0], device)

    else:
        ValueError("Invalid env_id format. Must contain '-bc'.")

    policy.actor.train()
    return policy
