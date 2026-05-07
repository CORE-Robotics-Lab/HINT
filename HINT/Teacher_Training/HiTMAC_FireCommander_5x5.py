from __future__ import print_function, division
import os
import time
import torch
import argparse
from datetime import datetime
import torch.multiprocessing as mp

from HiTMAC.test_firecommander import test
from HiTMAC.train_firecommander import train
from HiTMAC.model import build_model
from ENV.environment_fire_commander import create_env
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
parser.add_argument('--load-executor-dir', default='HiTMAC/trainedModel/fc_executor_5x5.pth', metavar='LMD', help='folder to load trained models from')
parser.add_argument('--load-coordinator-optimizer', default=False, metavar='LMD', help='load the optimzer from exectutor')

parser.add_argument('--log-dir', default='logs/', metavar='LG', help='folder to save logs')
parser.add_argument('--keep', default=1, metavar='KP', help='high-level policy interval parameter')
parser.add_argument('--model', default='multi-att-shap-het', metavar='M', help='multi-shapleyV|')
parser.add_argument('--gpu-ids', type=int, default=-1, nargs='+', help='GPUs to use [-1 CPU only] (default: -1)')
parser.add_argument('--norm-reward', dest='norm_reward', action='store_true', default=False, help='normalize image')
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
parser.add_argument('--simple_action_obs', default = True)
parser.add_argument('--simple_perception_obs', default = True)

# HiT-MAC & Firecommander Env parameters (some parameters are shared with BC Ocean Env)
parser.add_argument('--env', default='firecommander-het-v1', help='environment to train on (default: firecommander-het-v0|firecommander-het-v1)')
parser.add_argument("--use_obs_instead_of_state", action='store_true', default=False, help="Whether to use global state or concatenated obs")
parser.add_argument("--num_P", type=int, default=2, help="number of perception agents for PP/PCP")
parser.add_argument("--num_A", type=int, default=1, help="number of action agents for PP/PCP")
parser.add_argument("--num_X", type=int, default=0, help="number of X agents for 3-class problems")
parser.add_argument('--vision', type=int, default=1, help="Vision of agents") # routing
parser.add_argument("--dim", type=int, default=5, help="size of grid dimension")
parser.add_argument('--mode', default='mixed', type=str, help='cooperative|competitive|mixed (default: mixed)')
parser.add_argument("--episode_limit", type=int, default=50, help="max steps in a single episode before timing out")
parser.add_argument('--reward_type', type=int, default=3, help="Reward type to use (0 -> negative timestep, 1 -> positive capture, 2 -> water dump penalty)")
parser.add_argument('--nfires', type=int, default=1, help="Original number of fires")
parser.add_argument('--fire_spread_off', action="store_true", default=False, help="Turn off fire spread")
parser.add_argument('--no_stay', action="store_true", default=False, help="Whether predators have an action to stay in place")
parser.add_argument('--max_wind_speed', type=float, default=None, help="Maximum speed of wind (default: grid size / 5)")
parser.add_argument('--num_monitoring_area', type=int, default=1, help="number of monitoring_areas")

# Behavior Cloning & Ocean Env parameters
parser.add_argument("--env_name", type=str, default='FireCommanderMulti', help="specify the name of environment")
parser.add_argument('--tensor_obs', action="store_true", default=True, help="Do you want a tensorized observation?")
parser.add_argument('--behavior_cloning', default=True, help="behavior cloning signal")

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
    env.close()
    del env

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
    train_modes = manager.list()
    n_iters = manager.list()
    reward_mean = manager.dict()
    reward_std = manager.dict()

    p = mp.Process(target=test, args=(args, shared_model, optimizer, train_modes, n_iters, reward_mean, reward_std))
    p.start()
    processes.append(p)
    time.sleep(args.sleep_time)

    for rank in range(0, args.workers):
        p = mp.Process(target=train, args=(rank, args, shared_model, optimizer, train_modes, n_iters, reward_mean, reward_std))
        p.start()
        processes.append(p)
        time.sleep(args.sleep_time)

    for p in processes:
        time.sleep(args.sleep_time)
        p.join()


if __name__=='__main__':
    start()