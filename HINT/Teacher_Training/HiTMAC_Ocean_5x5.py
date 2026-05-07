from __future__ import print_function, division
import os
import time
import torch
import argparse
from datetime import datetime
import torch.multiprocessing as mp

from HiTMAC.test_ocean import test
from HiTMAC.train_ocean import train
from HiTMAC.model import build_model
from ENV.environment_ocean import create_env
from HiTMAC.shared_optim import SharedRMSprop, SharedAdam

os.environ["OMP_NUM_THREADS"] = "1"
# HiT-MAC parameters
parser = argparse.ArgumentParser(description='A3C')
parser.add_argument('--lr', type=float, default=0.0005, metavar='LR', help='learning rate (default: 0.0001)')
parser.add_argument('--gamma', type=float, default=0.9, metavar='G', help='discount factor for rewards (default: 0.99)')
parser.add_argument('--tau', type=float, default=0.9, metavar='T', help='parameter for GAE (default: 1.00)')
parser.add_argument('--entropy', type=float, default=0.01, metavar='T', help='parameter for entropy (default: 0.01)')
parser.add_argument('--grad-entropy', type=float, default=1.0, metavar='T', help='parameter for entropy (default: 0.01)')
parser.add_argument('--seed', type=int, default=39, metavar='S', help='random seed (default: 1)')
parser.add_argument("--seed_on_train_env", default = False)
parser.add_argument("--seed_on_test_env", default = True)
parser.add_argument('--workers', type=int, default=16, metavar='W', help='how many training processes to use (default: 32)')
parser.add_argument('--num-steps', type=int, default=3, metavar='NS', help='number of forward steps in A3C (default: 300)')
parser.add_argument('--test-eps', type=int, default=50, metavar='M', help='testing episode length')
parser.add_argument('--optimizer', default='Adam', metavar='OPT', help='shares optimizer choice of Adam or RMSprop')
parser.add_argument('--amsgrad', default=True, metavar='AM', help='Adam optimizer amsgrad parameter')
parser.add_argument('--load-coordinator-dir', default=None, metavar='LMD', help='folder to load trained models from')
parser.add_argument('--load-executor-dir', default='HiTMAC/trainedModel/ocean_executor_5x5.pth', metavar='LMD', help='folder to load trained models from')
parser.add_argument('--load-coordinator-optimizer', default=False, metavar='LMD', help='load the optimzer from exectutor')

parser.add_argument('--log-dir', default='logs/', metavar='LG', help='folder to save logs')
parser.add_argument('--keep', default=1, metavar='KP', help='high-level policy interval parameter')
parser.add_argument('--model', default='multi-att-shap-het', metavar='M', help='multi-shapleyV|')
# parser.add_argument('--model', default='multi-att-shap-het', metavar='M', help='multi-shapleyV|')
parser.add_argument('--gpu-ids', type=int, default=-1, nargs='+', help='GPUs to use [-1 CPU only] (default: -1)')
parser.add_argument('--norm-reward', dest='norm_reward', action='store_true', default=False, help='normalize reward')
parser.add_argument('--max_reward', type=float, default=50, help='ignore if norm-reward is false')
parser.add_argument('--min_reward', type=float, default=-120, help='ignore if norm-reward is false')
# parser.add_argument('--value-norm', dest='value-norm', action='store_true', default=True, help='normalize image')
parser.add_argument('--render', default=False, dest='render', action='store_true', help='render test')
parser.add_argument('--fix', dest='fix', action='store_true', help='fix random seed')
parser.add_argument('--shared-optimizer', dest='shared_optimizer', action='store_true', help='use an optimizer without shared statistics.')
parser.add_argument('--train-mode', type=int, default=-1, metavar='TM', help='his')
parser.add_argument('--input-size', type=int, default=80, metavar='IS', help='input image size')
parser.add_argument('--lstm-out', type=int, default=128, metavar='LO', help='lstm output size')
parser.add_argument('--sleep-time', type=int, default=0, metavar='LO', help='seconds')
parser.add_argument('--max-step', type=int, default=15000000, metavar='LO', help='max learning steps')
parser.add_argument('--render_save', default=False, dest='render_save', action='store_true', help='render save')
parser.add_argument('--include_time_feature', default=False, help='parameter which decide whether we use time feature in state')
parser.add_argument('--reward_scale', default=1, help='parameter which decide whether we use time feature in state')
parser.add_argument('--out_of_fuel_episode_end', default=True, help='out_of_fuel_episode_end')
parser.add_argument('--sequential', default=False, help='same type of agents choose actions and afterward other type of agents choose thier actions')


# HiT-MAC & Ocean Env parameters (some parameters are shared with BC Ocean Env)
parser.add_argument('--env', default='Ocean-het-v1', metavar='Ocean-v0', help='environment to train on (default: Ocean-v0|Ocean-v1)')
parser.add_argument("--scenario-difficulty", default='hard', help="hard or easy")
parser.add_argument("--use_obs_instead_of_state", action='store_true', default=False, help="Whether to use global state or concatenated obs")
parser.add_argument("--num_P", type=int, default=2, help="number of routng agents for Ocean/OceanReal")
parser.add_argument("--num_A", type=int, default=1, help="number of logistics agents for Ocean/OceanReal")
parser.add_argument("--num_X", type=int, default=0, help="number of X agents for 3-class problems")
parser.add_argument('--vision', type=int, default=1, help="Vision of agents") # routing
parser.add_argument('--intensity_levels', default=4, type=int, help='the number of intensity levels (default: 4)')
parser.add_argument('--fixed', type=bool, default=False, help="To fix the starting params for data or randomly sample")
parser.add_argument('--limited_refuel', action="store_true", default=False, help="To limit the ability to refuel")
parser.add_argument('--num_dest', type=int, default=1, help="Number of destination")
parser.add_argument("--dim", type=int, default=5, help="size of grid dimension")
parser.add_argument('--mode', default='cooperative', type=str, help='cooperative|competitive|mixed (default: mixed)')
parser.add_argument("--episode_limit", type=int, default=50, help="max steps in a single episode before timing out")
parser.add_argument('--logis_init_position_over_the_space', action='store_true', default=True, help='either set the init position of logis all over the plane or the bottom half circle')
parser.add_argument('--reward_structure', default='frequent', help = 'sparse or freqeunt, it decides the reward structure of the environment')


# Behavior Cloning & Ocean Env parameters
parser.add_argument("--env_name", type=str, default='OceanRealMulti', help="specify the name of environment")
parser.add_argument('--tensor_obs', action="store_true", default=True, help="Do you want a tensorized observation?")
parser.add_argument('--behavior_cloning', default=False, help="behavior cloning signal")
parser.add_argument('--bc_env', default="Ocean-bc", help="behavior cloning target environment")

# Behavior Cloning & HetNet Actor parameters
parser.add_argument("--hidden_size", type=int, default=128,help="Dimension of hidden layers for actor/critic networks")
parser.add_argument("--hetnet_hidden_dim", type=int, default=16, help="Dimension of hidden layers for hetgat layers")
parser.add_argument("--hetnet_num_heads", type=int, default=4, help="Dimension of prediction heads for hetnet") 
parser.add_argument("--gain", type=float, default=0.01, help="The gain # of last action layer")
parser.add_argument("--use_orthogonal", action='store_false', default=True, help="Whether to use Orthogonal initialization for weights and 0 initialization for biases")
parser.add_argument("--use_policy_active_masks", action='store_false', default=True, help="by default True, whether to mask useless data in policy loss.")
parser.add_argument("--use_naive_recurrent_policy", action='store_true', default=False, help='Whether to use a naive recurrent policy')
parser.add_argument("--use_recurrent_policy", action='store_true', default=True, help='use a recurrent policy')
parser.add_argument("--recurrent_N", type=int, default=1, help="The number of recurrent layers.")
parser.add_argument("--use_LSTM", action='store_true',default=True, help="use LSTM instead of GRU, this not supported")
parser.add_argument("--n_types", type=int, default=2, help="Number of agent classes")
parser.add_argument("--with_state", type=bool, default=True, help="whether or not to add state in the graph composition")
parser.add_argument("--with_two_state", type=bool, default=True, help="include two state nodes in the graph, ignored if --with_state is False")

parser.add_argument("--bc_lr", type=float, default=5e-4, help='learning rate (default: 5e-4)')
parser.add_argument("--opti_eps", type=float, default=1e-5, help='RMSprop optimizer epsilon (default: 1e-5)')
parser.add_argument("--weight_decay", type=float, default=0)
parser.add_argument("--bc_amsgrad", default=False)

def start():
    args = parser.parse_args()
    args.shared_optimizer = True
    if args.gpu_ids == -1:
        torch.manual_seed(args.seed)
        args.gpu_ids = [-1]
        device_share = torch.device('cpu')
        mp.set_start_method('spawn')
    else:
        torch.cuda.manual_seed(args.seed)
        mp.set_start_method('spawn', force=True)
        if len(args.gpu_ids) > 1:
            device_share = torch.device('cpu')
        else:
            device_share = torch.device('cuda:' + str(args.gpu_ids[-1]))    
    env = create_env(args.env, args)
    shared_model = build_model(env.observation_space, env.action_space, args, device_share).to(device_share)
    shared_model.share_memory()

    if args.load_coordinator_dir is not None:
        saved_state = torch.load(
            args.load_coordinator_dir,
            map_location=lambda storage, loc: storage)
        if args.load_coordinator_dir[-3:] == 'pth':
            shared_model.load_state_dict(saved_state['model'], strict=False)
        else:
            shared_model.load_state_dict(saved_state)

    # optimizer for main model
    params = shared_model.parameters()
    if args.shared_optimizer:
        print('share memory (HiT-MAC)')
        if args.optimizer == 'RMSprop':
            optimizer = SharedRMSprop(params, lr=args.lr)
        if args.optimizer == 'Adam':
            optimizer = SharedAdam(params, lr=args.lr, amsgrad=args.amsgrad)

        if (args.load_coordinator_dir is not None) and (args.load_coordinator_optimizer):
            optimizer.load_state_dict(saved_state['optimizer'])
        optimizer.share_memory()
    else:
        optimizer = None

    current_time = datetime.now().strftime('%b%d_%H-%M')
    args.log_dir = os.path.join(args.log_dir, args.env, current_time)

    processes = []
    manager = mp.Manager()
    shared_data = manager.dict()
    train_modes = manager.list()
    n_iters = manager.list()
    reward_mean = manager.dict()
    reward_std = manager.dict()

    shared_data['wave_info'] = env.whole_intensity_data
    env.close()
    del env

    p = mp.Process(target=test, args=(args, shared_model, optimizer, train_modes, n_iters, shared_data, reward_mean, reward_std))
    p.start()
    processes.append(p)
    time.sleep(args.sleep_time)

    for rank in range(0, args.workers):
        p = mp.Process(target=train, args=(rank, args, shared_model, optimizer, train_modes, n_iters, shared_data, reward_mean, reward_std))
        p.start()
        processes.append(p)
        time.sleep(args.sleep_time)

    for p in processes:
        time.sleep(args.sleep_time)
        p.join()


if __name__=='__main__':
    start()