"""
Simulate an ocean environment.
Each agent can just observe itself (it's own identity) i.e. s_j = j and vision sqaure around it.

Design Decisions:
    - Memory cheaper than time (compute)
    - Using Vocab for class of box:
         -1 out of bound,
         indexing for routing agents (from 2?)
         ??? for prey agent (1 for fixed case, for now)
    - Action Space & Observation Space are according to an agent
    - Rewards -0.05 at each time step till the time
    - Episode ends when fuel_left == 0
    - Obs. State: Vocab of 1-hot < routing, logistics & nothing >
"""

### Each block has its intensity, its objects (0 for nothing, 1 for logistics agents, 2, 3, 4, ... for routing agents), and whether it is destination or not
### Let us first assume routing agents know the destination (i.e. we encode dest_pos along with each agent's obs)
### Let us first assume logistics agents do not move
###     Next step: logistics agents move based on predefined policy
###     Next step: we can also move logistics agents as well, with its own reward V
### Let us first assume the intensity does not change, while the center of the intensity is randomly sampled
###     Next step: to assume the intensity moves every 4 or 5 steps (center moves 1 block while covariance also changes -- noise sampled)
### Routing agents get a constant time-step penalty r_explore = -0.05, until any of them reaches the destination
### cooperative | competitive | mixed
### Following predator-prey environments, when a routing agent reaches the destination,
### the routing agent always gets a positive reward 0.05*(n^\lambda) where \lambda=1, -1, 0 for coperative, competitive, and mixed settings, respectively.
# setting path

import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
import PIL.Image as Image
import gym
import random
import math
from scipy.stats import multivariate_normal
import curses
import time
import os
from ENV.waves import WaveData
from gym.spaces import Discrete
import copy
import torch
from HiTMAC.model import A3C_Single_Het

from ENV.Ocean2D_Het.render import render
from HiTMAC.utils import goal_id_filter
from numba import njit, prange



@njit(fastmath=True)
def pad(array, pad_width, constant_value=-1):
    # Get dimensions of the input array
    h, w = array.shape
    
    # Compute dimensions of the padded array
    padded_h = h + 2 * pad_width
    padded_w = w + 2 * pad_width
    
    # Create a new array filled with the constant value
    padded_array = np.full((padded_h, padded_w), constant_value, dtype=array.dtype)
    
    # Copy the input array into the center of the padded array
    padded_array[pad_width:pad_width+h, pad_width:pad_width+w] = array
    
    return padded_array

@njit(fastmath=True)
def pad_multiple(arrays, pad_width, constant_value=-1):
    n, h, w = arrays.shape
    padded_arrays = np.empty((n, h + 2 * pad_width, w + 2 * pad_width), dtype=arrays.dtype)
    for i in range(n):
        padded_arrays[i] = pad(arrays[i], pad_width, constant_value)
    return padded_arrays

@njit(fastmath=True)
def update_true_feature_map(true_feature_map, routing_loc, logis_loc, dest_pos, 
                            agentwise_dest_id, nfriendly_P, intensity):
    """
    Update the true_feature_map using routing, logistics, and self-location data.
    """
    # Routing locations
    for j in range(routing_loc.shape[0]):  # Iterate over routing agents
        p = routing_loc[j]
        true_feature_map[p[0], p[1], 0] += 1  # Increment routing feature

    # Logistics locations
    for j in range(logis_loc.shape[0]):  # Iterate over logistics agents
        p = logis_loc[j]
        true_feature_map[p[0], p[1], 1] += 1  # Increment logistics feature

    # Combine all locations for self
    all_locs = np.vstack((routing_loc, logis_loc))
    for j in range(all_locs.shape[0]):
        p = all_locs[j]
        true_feature_map[p[0], p[1], 4 + j] = j + 1  # Encode agent ID

        if j < nfriendly_P:  # Routing agents
            agent_dest = dest_pos[agentwise_dest_id[j]]
            true_feature_map[agent_dest[0], agent_dest[1], 4 + j] = -1  # Mark destination
        else:  # Logistic agents
            for k in range(dest_pos.shape[0]):
                dest = dest_pos[k]
                true_feature_map[dest[0], dest[1], 4 + j] = -1  # Mark all destinations

    # Intensity map (tranquility map)
    true_feature_map[:, :, 3] = intensity[:, :]  # Direct copy of the intensity map

    return true_feature_map

@njit(fastmath=True)
def populate_obs_data(local_obs, global_obs, padded_feature_maps, routing_loc, 
                      logis_loc, true_feature_map, vision, fuel_left, dim):
    """
    Populate the observation arrays with data for each agent.
    """
    n_routing = len(routing_loc)
    all_locs = np.vstack((routing_loc, logis_loc))
    
    for j in prange(all_locs.shape[0]):
        p = all_locs[j]
        
        # Local observation
        for i in range(len(padded_feature_maps)):  # Loop over feature map channels
            local_obs[j, i, :, :] = padded_feature_maps[i][p[0]:p[0] + 2 * vision + 1,
                                                           p[1]:p[1] + 2 * vision + 1]
        # Fuel information
        if j < n_routing:
            fuel_value = fuel_left[j]
        else:
            fuel_value = dim * dim  # Enough fuel
        
        local_obs[j, 2, vision, vision] = fuel_value
        
        # Global observation
        global_obs[j, :, :] = true_feature_map[:, :, 4 + j]

    return local_obs, global_obs

class OceanRealMulti(gym.Env):
    def __init__(self, reset_type, args, rank,
                        n_enemies=0,
                        # dim=5,
                        # vision=1,
                        moving_logis=True,
                        no_stay=False,
                        # mode="cooperative",
                        enemy_comm=True,
                        # nfriendly_P=3,
                        # nfriendly_A=0,
                        # tensor_obs=True,
                        # episode_limit=100,
                        ):
        
        self.__version__ = "0.0.1"
        self.rank = rank # indicator of cpu thread
        self.args = args
        '''defaulty params'''
        self.tensor_obs = args.tensor_obs
        self.behavior_cloning = args.behavior_cloning
        self.OUTSIDE_CLASS = 1
        self.LOGISTICS_CLASS = 2
        self.ROUTING_CLASS = 3
        self.FUEL_START_IDX = 4
        self.TIMESTEP_PENALTY = -0.05
        self.LOGIS_REWARD = 0
        self.POS_LOGIS_REWARD = 0.05
        self.POS_DEST_REWARD = 0.05#0.10
        self.CONNECT_REWARD = 0.05
        self.episode_over = False
        self.moving_logis = moving_logis
        '''param arguments'''
        # TODO: clean up these arguments
        # TODO: this is hardcoded for now because my code doesn't support single agent type
        self.nfriendly_P = args.num_P # num of routing agents
        self.nfriendly_A = args.num_A # num of logistics agents
        self.vision = args.vision
        self.intensity_levels = args.intensity_levels
        self.fix_tranq = args.fixed #args.fix_env_tranq
        self.num_dest = args.num_dest
        self.limited_refuel = args.limited_refuel
        self.nrouting = self.nfriendly_P
        self.nlogis = self.nfriendly_A
        dim = args.dim
        self.dims = (dim, dim)
        self.dim = dim
        self.mode = args.mode # default cooperative
        self.enemy_comm = enemy_comm
        self.stay = not no_stay
        self.shared_reward = False # always individual reward
        self.scenario_difficulty = args.scenario_difficulty
        self.episode_limit = args.episode_limit
        # self.num_steps = args.num_steps
        # self.n_agents = self.nfriendly_P
        self.reward_structure = args.reward_structure
        self.sequential= args.sequential
        self.out_of_fuel_episode_end = args.out_of_fuel_episode_end

        self.n_total = self.nrouting
        if self.enemy_comm:
            self.n_total += self.nlogis

        self._episode_steps = 0
        self.battles_won = 0
        self.battles_game = 0
        self.timeouts = 0
        self.total_steps = 0
        self.keep = args.keep
        self.reward_scale = args.reward_scale
        
        self.count_steps = 0
        self.episode_num = 0

        if self.stay:
            self.naction = 5
        else:
            self.naction = 4
        self.BASE = (self.dims[0] * self.dims[1])
        self.OUTSIDE_CLASS += 2*self.BASE
        self.LOGISTICS_CLASS += 2*self.BASE
        self.ROUTING_CLASS += 2*self.BASE
        self.FUEL_START_IDX += 2*self.BASE
        # self.state_len = (self.nfriendly_P + self.nfriendly_A + 1)  # Change this if you change state_len in main_copy.py
        self.state_len = (self.nfriendly_P + self.nfriendly_A + 1 + self.num_dest)  # Change this if you change state_len in main_copy.py

        self.num_routing_target = (self.nlogis + 1)
        self.num_logis_target = (self.nrouting)

        # Maximum fuel routing agent can take at once
        # self.max_fuel = int(self.BASE / 4) #int(self.BASE / 2)
        self.max_fuel = int(self.dim)
        self.max_fuel_logis = self.BASE  # dim * dim
        # self.fuel_left = np.array([self.max_fuel] * self.nrouting)

        # if not self.limited_refuel:
        #     self.fuel_left = np.array([self.max_fuel] * self.nrouting)
        # else:  # self.limited_refuel
        #     self.fuel_left = np.array([self.max_fuel] * (self.nrouting + self.nlogis))
        #     self.fuel_left[self.nrouting:] = self.max_fuel_logis

        self.log_dir = args.log_dir
        self.render_save = args.render_save

        self.prev_start_lat, self.prev_start_long, self.prev_start_time = -1, -1, -1
        
        # define action space for coordinator
        self.action_space = [Discrete(2) for _ in range(self.nrouting*self.num_routing_target + self.nlogis*self.num_logis_target)]
        
        # define observation space (index of agent i, index of target j, fuel level of agent i, Manhattan distance between i and j (delta y, delta x), tranquility info of i, tranquility info of j)
        side_length = 2*self.vision+1
        grid_area = side_length**2
        # First value miht be time feature
        if self.args.include_time_feature:
            self.state_dim = 1 + 1 + 1 + 1 + 2 + 2 * grid_area
        else:
            self.state_dim = 1 + 1 + 1 + 2 + 2 * grid_area

        self.observation_space_P = np.zeros((self.nrouting, self.num_routing_target, self.state_dim), int)
        self.observation_space_A = np.zeros((self.nlogis, self.num_logis_target, self.state_dim), int)
        self.observation_space = [self.observation_space_P, self.observation_space_A]

        self.num_block_y = self.dim
        self.num_block_x = self.dim
        
        # load wave information
        if self.rank != 1000:
            self.WaveData = WaveData()
            self.whole_intensity_data = self.WaveData.get_region_intensity_all_data(self.scenario_difficulty)  # spatio-temporal data
        else:
            pass
        
        self.current_step = 0
        
        # define routing info, goal map 
        self.routing = dict() # each goal destination of routing agent might not be same if there are multiple destination points 
        for i in range(self.nrouting):
            self.routing[i] = dict(
                location=[0, 0],
                fuel= 0,
                goal= 0,
                init_goal_distance = 0
            )

        # Even if there are several goal points, one routing agent will be assigned to one goal point.      
        self.goals4routing = np.ones([self.nrouting, self.num_routing_target]) 
            
        # define logis info, goal map (basically -1 means that logistic agent does not use fuel info)
        self.logis = dict()
        for i in range(self.nlogis):
            self.logis[i] = dict(
                location=[0, 0],
                fuel= self.max_fuel_logis
            )
     
        self.goals4logis = np.ones([self.nlogis, self.num_logis_target]) # the traget of logistic agents are routing agents to be refueled.
        
        self.slave_rule = args.load_executor_dir is None
        if not self.slave_rule:
            self.device = torch.device('cpu')
            self.slave = A3C_Single_Het([np.zeros((1, 1, self.state_dim)), np.zeros((1, 1, self.state_dim))], 
                                        [[Discrete(self.naction)],[Discrete(self.naction)]], args)
            self.slave = self.slave.to(self.device)
            saved_state = torch.load(
                args.load_executor_dir,  # 'trainedModel/best_executor.pth',
                map_location=lambda storage, loc: storage)
            self.slave.load_state_dict(saved_state['model'], strict=False)
            self.slave.eval()
        
        # observation setting for decentralzied framework
        if self.behavior_cloning:
            if self.tensor_obs:
                self.feature_map = [np.zeros((4, 2*self.vision+1, 2*self.vision+1)), np.zeros((self.dim, self.dim, 1))]  # Channels: 1, 2, 3 each for logis, routing, dest & 4 for pairing from scheduler & 5 for intensity
                self.true_feature_map = np.zeros((self.dim, self.dim, 4 + self.nfriendly_P + self.nfriendly_A))                
        
        print('OceanRealMultiEnv is initialized')

    def get_stats(self):
        stats = {
            "battles_won": self.battles_won,
            "battles_game": self.battles_game,
            "battles_draw": self.timeouts,
            "win_rate": self.battles_won / self.battles_game,
            "timeouts": self.timeouts,
            "steps_taken": self.total_steps / self.battles_game,  # average steps taken
            "agent_locs": self.agentlocs
            # "restarts": self.force_restarts,
        }
        return stats

    def close(self):
        '''not applicable to PP or PCP'''
        pass
        # raise NotImplementedError

    def seed(self, seed, seed_on_env):
        self.seed_on_env = seed_on_env
        if self.seed_on_env:
            self.rng = np.random.default_rng(seed)
        return


    def save_replay(self):
        '''not implemented'''
        pass
        raise NotImplementedError

    def pick_intensity_data(self):

        if (not self.fix_tranq) and hasattr(self,'dims'): # randomly sample it
            if self.seed_on_env:
                start_lat = self.rng.integers(0, self.whole_intensity_data.shape[0] - self.dims[0])
                start_long = self.rng.integers(0, self.whole_intensity_data.shape[1] - self.dims[1])
                start_time = self.rng.integers(0, self.whole_intensity_data.shape[2] - (self.episode_limit+1))
            else:    
                start_lat = np.random.choice(self.whole_intensity_data.shape[0] - self.dims[0])
                start_long = np.random.choice(self.whole_intensity_data.shape[1] - self.dims[1])
                start_time = np.random.choice(self.whole_intensity_data.shape[2] - (self.episode_limit+1))

            self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                  start_long:start_long + self.dims[1], start_time:start_time + (self.episode_limit+1)]

        else: # either the first episode or fixing the tranquility
            start_lat = 0
            start_long = 0
            start_time = 0
            if hasattr(self, 'dims'):
                self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                      start_long:start_long + self.dims[1], start_time:start_time + (self.episode_limit+1)]
            else:
                self.intensity_data = self.whole_intensity_data

        self.wave_init_info = [start_lat, start_long, start_time]

    def reconstruct_timesteps(self, routing_loc, logistic_loc, fuel_left, wave_info, dest_pos, agentwise_dest_id, current_step):
        
        start_lat, start_long, start_time = wave_info
        self.current_step = current_step
        

        self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                  start_long:start_long + self.dims[1], start_time:start_time + (self.episode_limit+1)]
        
        
        self.routing_loc, self.logis_loc, self.fuel_left, self.dest_pos, self.agentwise_dest_id \
            = routing_loc, logistic_loc, fuel_left, dest_pos, agentwise_dest_id
        
        self.intensity_update()        
        # return np.array(self.get_state()), self._get_tensor_obs()
        return self.get_state(), self._get_tensor_obs_optimized()
    
    def _get_tensor_obs_optimized(self):
        """
        Notes: axis is initialized from the top corner. For example, (1,0) (one down, 0 right) refers to
        array([[0., 0., 0., 0., 0.],
               [1., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.]])
        """
        
        
        # this code is based on the assumption that self.vision = 1
        assert self.vision == 1 or self.vision == 2
        ### in the above, self.true_feature_map = np.zeros((self.dim, self.dim, 4 + self.nfriendly_P + self.nfriendly_A))
        true_feature_map = self.true_feature_map.copy()
        
        true_feature_map = update_true_feature_map(true_feature_map, np.array(self.routing_loc), np.array(self.logis_loc), np.array(self.dest_pos), 
                                                   self.agentwise_dest_id, self.nfriendly_P, self.intensity)
        
        
        
        slices = np.stack([true_feature_map[:, :, i] for i in range(4)], axis=0)
        padded_feature_maps = pad_multiple(slices, pad_width=self.vision)
        
        # Preallocate local and global observations
        local_shape = (4, 2 * self.vision + 1, 2 * self.vision + 1)
        global_shape = (self.dim, self.dim)
        

        # create a numba-compatible wrapper to fill observations
        local_obs = np.zeros((self.n_total, *local_shape), dtype=np.float32)
        global_obs = np.zeros((self.n_total, *global_shape), dtype=np.float32)
        
        # Populate observations
        local_obs, global_obs = populate_obs_data(
            local_obs, global_obs, padded_feature_maps, np.array(self.routing_loc), np.array(self.logis_loc), 
            true_feature_map, self.vision, np.array(self.fuel_left), self.dim)
        
        # Combine into the agent's observations
        # obs = np.stack([[local_obs[i], global_obs[i]] for i in range(self.n_total)])
        
        obs = np.empty((self.n_total, 2), dtype=object)
        for i in range(self.n_total):
            obs[i, 0] = local_obs[i]
            obs[i, 1] = global_obs[i]
        
        return obs
    
    def get_exp_state_dagger_analysis(self, itraj, n_step_rewards, routing_loc, logis_loc, fuel_left, wave_info, dest_pos, agentwise_dest_id, current_step, plot = False):
        
        start_lat, start_long, start_time = wave_info
        self.wave_init_info = wave_info
        self.current_step = current_step

        self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                  start_long:start_long + self.dims[1], start_time:start_time + (self.episode_limit+1)]
        
        self.intensity_update()

        for routing_id, loc in enumerate(routing_loc):
            self.set_routing_location(routing_id, loc)
        for logis_id, loc in enumerate(logis_loc):
            self.set_logis_location(logis_id, loc)

        # set up agents' fuel info
        routing_fuel = fuel_left
        for routing_id in range(self.nrouting):
            self.set_routing_fuel(routing_id, routing_fuel[routing_id])
        
        # set up agent's goal
        self.dest_pos = dest_pos
        self.agentwise_dest_id = agentwise_dest_id
        self.set_destination_index()

        state = self.get_exp_state()
        self.cumulative_rewards = 0

        if plot:
            routing_info, logis_info = [], [] 
            for routing_id in range(self.nrouting):
                routing_loc = self.get_routing_location(routing_id)
                routing_fuel = self.get_routing_fuel(routing_id)
                routing_goal = self.get_routing_goal(routing_id)
                routing_info.append([routing_loc, routing_fuel, routing_goal])    
            for logis_id in range(self.nlogis):
                logis_loc = self.get_logis_location(logis_id)
                logis_fuel = self.get_logis_fuel(logis_id)
                logis_info.append([logis_loc, logis_fuel])

            render(self.log_dir, itraj, routing_info, logis_info, None, None, 
                    self.intensity, self.current_step, self.dim, np.sum(n_step_rewards), 0, save=True, rank=self.rank)

        return state
    
    def get_state_from_expert_info(self, info):
        self.current_step = info['Current_steps']
        start_lat, start_long, start_time = info['Wave_init_info']
        self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                                        start_long:start_long + self.dims[1], start_time:start_time + (self.episode_limit+1)]
        
        self.intensity_update()
        state = self.preprocess_state(info)

        return state

    def take_env_info(self, info):
        # set up wave info
        self.current_step = info['Current_steps']
        start_lat, start_long, start_time = info['Wave_init_info'].copy()
        self.wave_init_info = [start_lat, start_long, start_time]
        self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                                        start_long:start_long + self.dims[1], start_time:start_time + (self.episode_limit+1)]
        
        self.intensity_update()


        # set up agents' locations
        routing_loc = info['Routing_locs'].copy()
        logis_loc = info['Logis_locs'].copy()

        for routing_id, loc in enumerate(routing_loc):
            self.set_routing_location(routing_id, loc)
        for logis_id, loc in enumerate(logis_loc):
            self.set_logis_location(logis_id, loc)

        self.routing_loc = [np.array(loc) for loc in routing_loc]
        self.logis_loc = [np.array(loc) for loc in logis_loc]    
            
        # set up agents' fuel info
        routing_fuel = info['Routing_fuel'].copy()
        for routing_id in range(self.nrouting):
            self.set_routing_fuel(routing_id, routing_fuel[routing_id])
        self.fuel_left =  np.array(routing_fuel)
        
        # set up agent's goal
        self.dest_pos = info['Dest_pos'].copy()
        self.agentwise_dest_id = info['Agentwise_dest_id'].copy()
        self.set_destination_index()
        
        # reset other arguments
        # self.episode_num += 1
        self.cumulative_rewards = 0
        self.empty_fuel_flag = False
        self.episode_over = False
        self.success = False
        self.reached_dest = np.zeros(self.nrouting)
        for routing_id in range(self.nrouting):
            if np.array_equal(self.routing_loc[routing_id], self.dest_pos[self.agentwise_dest_id[routing_id]]):
                self.reached_dest[routing_id] = 1


        # self.set_initial_dest_distance()
        # init_distances = [self.get_init_dest_distance(routing_id) for routing_id in range(self.nrouting)]
        # self.minimum_makespan = max(init_distances)
        
    def step(self, actions):
        # info will include the data for 1) next state preprocessing and 2) the result of taking actions
        info = dict(
            Done=False,
            Routing_locs = [],
            Logis_locs = [],
            Routing_fuel = [],
            Logis_fuel = [],
            Routing_goal = [],
            Current_steps = 0,
            Minimum_makespan = 0,
            Empty_fuel_flag = False,
            Success = False,
            Wave_init_info = self.wave_init_info,
        )
        
        # # wave intensity update
        # self.intensity_update()
    
        # Todo
        if self.episode_over:
            raise RuntimeError("Episode is done")
        
        actions_P, actions_A = actions

        # goal mapping for routing agents
        self.goals4routing = np.squeeze(actions_P)
        
        # goal mapping for logistic agents
        self.goals4logis = np.squeeze(actions_A)

        
        if len(self.goals4logis.shape):
            self.goals4logis = actions_A


        # self.goals4logis = np.transpose(self.goals4routing)[:self.nlogis, :]
        # self.goals4logis = np.transpose(self.goals4routing.cpu())[:self.nlogis, :]
        # self.goals4routing = torch.tensor(self.goals4logis, device='cuda')

        # routing and logistic agents move
        routing_info, logis_info = [], [] 
        for routing_id in range(self.nrouting):
            routing_loc = self.get_routing_location(routing_id)
            routing_fuel = self.get_routing_fuel(routing_id)
            routing_goal = self.get_routing_goal(routing_id)
            routing_info.append([routing_loc, routing_fuel, routing_goal])    
        for logis_id in range(self.nlogis):
            logis_loc = self.get_logis_location(logis_id)
            logis_fuel = self.get_logis_fuel(logis_id)
            logis_info.append([logis_loc, logis_fuel])
            
        # render initial frame of epsidoe 
        if self.render_save and self.current_step == 0:
            render(self.log_dir, self.episode_num -1, routing_info, logis_info, self.goals4routing, self.goals4logis, 
                   self.intensity, self.current_step, self.dim, 0, 0, save=self.render_save, rank=self.rank)

        gr, routing_info, logis_info, done, empty_fuel_flag, bc_info = self.simulate(self.goals4routing, self.goals4logis,
                                                                                     routing_info, logis_info, self.keep)
        
        # update routing and logistic agents info
        for routing_id in range(self.nrouting):
            self.set_routing_location(routing_id, routing_info[routing_id][0])
            self.set_routing_fuel(routing_id, routing_info[routing_id][1])    
        for logis_id in range(self.nlogis):
            self.set_logis_location(logis_id, logis_info[logis_id][0])  
        
        # update global reward and done condtion
        info['Global_reward'] = np.array(gr)
        self.count_steps += 1

        if empty_fuel_flag:
            self.empty_fuel_flag = True  

        if done:
            info['Done'] = True
            info['Empty_fuel_flag'] = self.empty_fuel_flag
            self.episode_over = True

            if np.all(self.reached_dest == 1) and (self.empty_fuel_flag == False):
                self.success = True
                info['Success'] = self.success

            
        # preprocess new state info
        for routing_id in range(self.nrouting):
            r_loc = self.get_routing_location(routing_id)
            r_fuel = self.get_routing_fuel(routing_id)
            r_goal = self.get_routing_goal(routing_id)
            info['Routing_locs'].append(r_loc)
            info['Routing_fuel'].append(r_fuel)
            info['Routing_goal'].append(r_goal)
            
        for logis_id in range(self.nlogis):
            l_loc = self.get_logis_location(logis_id)
            l_fuel = self.get_logis_fuel(logis_id)
            info['Logis_locs'].append(l_loc)
            info['Logis_fuel'].append(l_fuel)
        
        info['Current_steps'] = self.current_step
        state = self.preprocess_state(info)  
        reward = info['Global_reward']
        info['Minimum_makespan'] = self.minimum_makespan

        info['Dest_pos'] = self.dest_pos
        info['Agentwise_dest_id'] = self.agentwise_dest_id
    
        return state, reward, info['Done'], info, bc_info
    
    def get_exp_state(self):
        info = dict(
            Routing_locs = [],
            Logis_locs = [],
            Routing_fuel = [],
            Logis_fuel = [],
            Routing_goal = [],
            Current_steps = self.current_step
        )

        for routing_id in range(self.nrouting):
            r_loc = self.get_routing_location(routing_id)
            r_fuel = self.get_routing_fuel(routing_id)
            r_goal = self.get_routing_goal(routing_id)
            info['Routing_locs'].append(r_loc)
            info['Routing_fuel'].append(r_fuel)
            info['Routing_goal'].append(r_goal)
            
        for logis_id in range(self.nlogis):
            l_loc = self.get_logis_location(logis_id)
            l_fuel = self.get_logis_fuel(logis_id)
            info['Logis_locs'].append(l_loc)
            info['Logis_fuel'].append(l_fuel)
        
        state = self.preprocess_state(info)  
        return state
    
    def get_baseline_action(self, agent_loc, agent_fuel, target_pos_list, goals, agent_id, agent_type, padded_intensity, routing_fuels = None):
        # Action: 0 (up), 1 (right), 2 (down), 3 (left), 4 (stay)
        if agent_type == "routing":
            if agent_fuel == 0 or self.reached_dest[agent_id]:
                action = 4
                return action
            agent_id = agent_id
            agent_num = self.nrouting
            target_num = self.nlogis + 1
            p_target_num = self.nrouting # place holder
        elif agent_type == "logistic":
            agent_id = agent_id
            agent_num = self.nlogis
            target_num = self.nrouting
            p_target_num = self.nlogis + 1 # place holder    
        
        num_target = len(target_pos_list)
        assert num_target == target_num  # for debugging  
        goal_ids = goal_id_filter(goals)
        
        if len(goal_ids) != 0:
            if self.slave_rule:        
                action = self.get_heuristic_action(agent_loc, target_pos_list[goal_ids])
            else:
                tmp = []
                for target_j in goal_ids:
                    target_pose = target_pos_list[target_j]
                    index = [agent_id / agent_num, target_j / target_num]

                    if agent_type == 'routing':
                        fuel_level = [agent_fuel / self.max_fuel]
                    elif agent_type == 'logistic':
                        fuel_level = [routing_fuels[target_j] / self.max_fuel]

                    distance = target_pose - agent_loc
                    tq_i = self.get_tranquality(padded_intensity, agent_loc)
                    tq_j = self.get_tranquality(padded_intensity, target_pose)
                    distance = (np.array(distance) / self.dim).tolist()
                    if self.args.include_time_feature:
                        line = self.current_step + index + fuel_level + distance + tq_i + tq_j
                    else:
                        line = index + fuel_level + distance + tq_i + tq_j 
                    tmp.append(line)
                
                target = np.zeros((1, target_num, self.state_dim))
                target[0, :len(tmp)] = tmp
                null_target = np.zeros((1, p_target_num, self.state_dim)) # place holder

                if agent_type == "routing":
                    _, actions, _, _, _ = self.slave([torch.from_numpy(target).float().to(self.device),
                                                   torch.from_numpy(null_target).float().to(self.device)], 
                                                   test=True)
                    action = actions[0].item()

                elif agent_type == "logistic":
                    _, actions, _, _, _ = self.slave([torch.from_numpy(null_target).float().to(self.device),
                                                   torch.from_numpy(target).float().to(self.device)],
                                                   test=True)
                    action = actions[1].item()    
        else:
            action = 4
    
        return action

    def simulate(self, GoalMap_Routing, GoalMap_Logis, routing_info, logis_info, keep=-1):
        gre = np.array([0.0])
        done = False
        empty_fuel_flag = False

        bc_info = dict(
            Dec_Act_List = None,
            Dec_Goal_List = None,
            Dec_Dones_List = None,
            Routing_Locs = None,
            Logistic_Locs = None,
            Fuel_Left = None,
            Current_Step = None,
            # Reward_List = None 
        )
        
        dec_act_list = []
        dec_goal_list = []
        dec_dones_list = []
        routing_locs_list = []
        logistic_locs_list = []
        fuel_left_list = [] 
        current_step_list = []
        # reward_list = []

        for _ in range(keep):
            dones = np.zeros((self.n_total), dtype=bool)
            # collect observation for behavior cloning
            if self.behavior_cloning:
                routing_locs_list.append(self.routing_loc.copy())
                logistic_locs_list.append(self.logis_loc.copy())
                fuel_left_list.append(self.fuel_left.copy())
                current_step_list.append(self.current_step)

                dec_act = []
                dec_goal = []

            # simulation start
            just_arrived_dest = []
            padded_intensity = np.pad(self.intensity, self.vision, constant_values=-1)
            init_empty_fuel_list = self.get_empty_fuel_list(routing_info)
            routing_fuel_list = self.get_routing_fuel_list(routing_info)

            # update target position list of logistic agent (not sequential)
            if not self.sequential:
                target_pos_list_logis = self.get_logis_targets_pose(routing_info)

            # routing agent move
            for routing_id in range(self.nrouting):
                if self.reached_dest[routing_id] == 1:
                    if self.behavior_cloning:
                        dec_act.append(4)
                        dec_goal.append(np.concatenate((np.array([0]), GoalMap_Routing[routing_id]))) 
                    continue
                
                r_loc, r_fuel, r_goal = routing_info[routing_id]
                target_pos_list_routing = self.get_routing_targets_pose(logis_info, r_goal)
                action = self.get_baseline_action(r_loc, r_fuel, target_pos_list_routing, GoalMap_Routing[routing_id], routing_id, "routing", padded_intensity)
                routing_info[routing_id][0] = list(self.move(r_loc, action))

                # collect action for behavior cloning and update routing agent's location
                if self.behavior_cloning:
                    self.routing_loc[routing_id] = np.array(self.move(r_loc, action))
                    dec_act.append(action)
                    dec_goal.append(np.concatenate((np.array([0]), GoalMap_Routing[routing_id]))) 
                
                # fuel update for routing agents
                if action != 4:
                    routing_info[routing_id][1] -= 1
                    if self.behavior_cloning:
                        self.fuel_left[routing_id] -= 1
    
                #check reaching out destination (update self.reached_dest and just_arrived_dest)
                just_arrived_dest = self.check_destination(routing_info, just_arrived_dest)     
                
            # update target position list of logistic agent
            if self.sequential:
                target_pos_list_logis = self.get_logis_targets_pose(routing_info)
            
            # logistic agent move
            for logis_id in range(self.nlogis):
                l_loc, l_fuel = logis_info[logis_id]
                action = self.get_baseline_action(l_loc, l_fuel, target_pos_list_logis, GoalMap_Logis[logis_id], logis_id, "logistic", padded_intensity, routing_fuel_list)
                logis_info[logis_id][0] = list(self.move(l_loc, action))

                if self.behavior_cloning:
                    self.logis_loc[logis_id] = np.array(self.move(l_loc, action))
                    dec_act.append(action)
                    dec_goal.append(np.concatenate((np.array([1]), GoalMap_Logis[logis_id]))) 

            # update envrionment
            self.current_step += 1
            self.intensity_update()
                
            # refuel routing agents
            routing_info, refueled_list, refueled_amount, logis_loc_connected, prev_fuel_left, post_fuel_left = self.refuel_routing(routing_info, logis_info)
            # get empty fuel routing agent list
            post_empty_fuel_list = self.get_empty_fuel_list(routing_info)
            # if len(post_empty_fuel_list) > 0:
            #     empty_fuel_flag = True
            just_empty_fuel_list = [ele for ele in post_empty_fuel_list if ele not in init_empty_fuel_list]  
            
            # get reward
            if self.reward_structure == 'sparse':
                gr, others, empty_fuel_occurence  = self.get_reward_sparse(refueled_list, refueled_amount, just_empty_fuel_list, just_arrived_dest)
            elif self.reward_structure == 'frequent':
                gr, others, empty_fuel_occurence  = self.get_reward_frequent(routing_info, logis_info, logis_loc_connected, just_empty_fuel_list, just_arrived_dest, prev_fuel_left, post_fuel_left)

            gre += gr
            self.cumulative_rewards += gr

            # store action and reward list for behavior cloning
            if self.behavior_cloning:
                dec_act_list.append(np.array(dec_act))
                dec_goal_list.append(np.array(dec_goal))  
                # reward_list.append(np.array(others["Reward"]))
                # reward_list.append(np.array(gr))

            if empty_fuel_occurence == True:
                empty_fuel_flag = True

                # out fuel end episode condition
                if self.out_of_fuel_episode_end:
                    empty_fuel_occurence = True
                else:
                    empty_fuel_occurence = False

            # render
            if self.render_save:
                render(self.log_dir, self.episode_num -1, routing_info, logis_info, self.goals4routing, self.goals4logis, 
                       self.intensity, self.current_step, self.dim, self.cumulative_rewards, gr, others, save=self.render_save, rank=self.rank)
                
                
            if np.all(self.reached_dest == 1) or (self.current_step == self.episode_limit) or empty_fuel_occurence:
                for i in range(self.n_total):
                    dones[i] = True
                # dec_dones_list.append(dones)
                done = True
                dec_dones_list.append(done)    
                bc_info["Dec_Act_List"] = dec_act_list
                bc_info["Dec_Goal_List"] = dec_goal_list
                bc_info["Dec_Dones_List"] = dec_dones_list
                bc_info["Routing_Locs"] = routing_locs_list
                bc_info["Logistic_Locs"] = logistic_locs_list
                bc_info["Fuel_Left"] = fuel_left_list
                bc_info["Current_Step"] = current_step_list
                # bc_info["Reward_List"] = reward_list
                return gre, routing_info, logis_info, done, empty_fuel_flag, bc_info
            else: 
                # dec_dones_list.append(dones)
                dec_dones_list.append(done)
            
                    
        # return gre / keep, routing_info, logis_info, done
        bc_info["Dec_Act_List"] = dec_act_list
        bc_info["Dec_Goal_List"] = dec_goal_list
        bc_info["Dec_Dones_List"] = dec_dones_list
        bc_info["Routing_Locs"] = routing_locs_list
        bc_info["Logistic_Locs"] = logistic_locs_list
        bc_info["Fuel_Left"] = fuel_left_list
        bc_info["Current_Step"] = current_step_list
        # bc_info["Reward_List"] = reward_list

        return gre, routing_info, logis_info, done, empty_fuel_flag, bc_info

    def reset(self):
        self.episode_num += 1
        self.cumulative_rewards = 0
        self.empty_fuel_flag = False
        self.success = False
        
        # Reset the fuel consumed
        if not self.limited_refuel:
            for routing_id in range(self.nrouting):
                self.set_routing_fuel(routing_id, self.max_fuel)
                
        else: #self.limited_refuel
            for routing_id in range(self.nrouting):
                self.set_routing_fuel(routing_id, self.max_fuel)
            for logis_id in range(self.nlogis):
                self.set_logis_fuel(logis_id, self.max_fuel_logis)
    
        # Reset the reward
        # self.ep_return = 0

        # wave intensity update
        self.pick_intensity_data()
        self.current_step = 0
        self.intensity_update()

        self.episode_over = False
        self.success = False
        self.reached_dest = np.zeros(self.nrouting)
        self._episode_steps = 0
        self.battle_won = False
        
        self.count_steps = 0

        # destination position update
        if self.seed_on_env:
            self.dest_pos = [[self.rng.integers(self.num_block_y), self.num_block_x - 1] for _ in range(self.num_dest)] 
            self.agentwise_dest_id = self.rng.integers(self.num_dest, size=self.nrouting)
        else:    
            self.dest_pos = [[np.random.randint(self.num_block_y), self.num_block_x - 1] for _ in range(self.num_dest)]
            self.agentwise_dest_id = np.random.randint(self.num_dest, size=self.nrouting)
        
        self.set_destination_index()

        # Initial location of routing and logistics agents
        locs = self.get_coordinates().tolist()
        routing_loc, logis_loc = locs[:self.nrouting], locs[self.nrouting:]

        for routing_id, loc in enumerate(routing_loc):
            self.set_routing_location(routing_id, loc)
        for logis_id, loc in enumerate(logis_loc):
            self.set_logis_location(logis_id, loc)

        self.set_initial_dest_distance()

        init_distances = [self.get_init_dest_distance(routing_id) for routing_id in range(self.nrouting)]
        self.minimum_makespan = max(init_distances)

        # stat - like success ratio
        self.stat = dict()
        
        info = dict(
            Routing_locs = [],
            Logis_locs = [],
            Routing_fuel = [],
            Logis_fuel = [],
            Routing_goal = [],
            Current_steps = self.current_step,
            Wave_init_info = self.wave_init_info,
        )
        
        for routing_id in range(self.nrouting):
            r_loc = self.get_routing_location(routing_id)
            r_fuel = self.get_routing_fuel(routing_id)
            r_goal = self.get_routing_goal(routing_id)
            info['Routing_locs'].append(r_loc)
            info['Routing_fuel'].append(r_fuel)
            info['Routing_goal'].append(r_goal)
            
        for logis_id in range(self.nlogis):
            l_loc = self.get_logis_location(logis_id)
            l_fuel = self.get_logis_fuel(logis_id)
            info['Logis_locs'].append(l_loc)
            info['Logis_fuel'].append(l_fuel)
               
        state = self.preprocess_state(info)

        # warm up for behavior cloning
        if self.behavior_cloning:
            self.routing_loc = [np.array(loc) for loc in routing_loc]
            self.logis_loc = [np.array(loc) for loc in logis_loc]
            
            if not self.limited_refuel:
                self.fuel_left = np.array([self.max_fuel] * self.nrouting)
            else:  # self.limited_refuel
                self.fuel_left = np.array([self.max_fuel] * (self.nrouting + self.nlogis))
                self.fuel_left[self.nrouting:] = self.max_fuel_logis
            
        return state, info

    def preprocess_state(self, info):
        locs_routing = np.array(info['Routing_locs'])
        locs_logistic = np.array(info['Logis_locs'])
        
        routing_num = len(locs_routing)
        logis_num = len(locs_logistic)

        routing_target_num = logis_num + 1 # "1" means goal
        logis_target_num = routing_num

        fuel_left = np.array(info['Routing_fuel'])
        fuel_logis = np.array(info['Logis_fuel'])
        dest_pos = np.array(info['Routing_goal'])
        current_step = [info['Current_steps']]
    
        state_dim = self.state_dim

        feature_dim_routing = routing_target_num * state_dim
        feature_dim_logis = logis_target_num * state_dim

        padded_intensity = np.pad(self.intensity, self.vision, constant_values=-1)

        # routing observation process
        state_routing = np.zeros((routing_num, feature_dim_routing))
        
        for routing_i in range(routing_num):
            # target_info
            target_info = []
            for target_j in range(routing_target_num):
                # index of agent and target
                index = [routing_i / routing_num, target_j / routing_target_num]
                # fule level of agent i
                fuel_level = [fuel_left[routing_i] / self.max_fuel]
                # Manhattan distance between i and j with respect to delta y, delta x
                # tranquality info of i, tranquality info of j
                if target_j != routing_target_num - 1:
                    distance = locs_logistic[target_j] - locs_routing[routing_i]
                    tq_i = self.get_tranquality(padded_intensity, locs_routing[routing_i])
                    tq_j = self.get_tranquality(padded_intensity, locs_logistic[target_j])
                else:
                    distance = dest_pos[routing_i] - locs_routing[routing_i]
                    tq_i = self.get_tranquality(padded_intensity, locs_routing[routing_i])
                    tq_j = self.get_tranquality(padded_intensity, dest_pos[routing_i])
                distance = (np.array(distance) / self.dim).tolist()
                # First value miht be time feature
                if self.args.include_time_feature:
                    line = current_step + index + fuel_level + distance + tq_i + tq_j
                else:
                    line = index + fuel_level + distance + tq_i + tq_j 
                target_info += line
            state_routing[routing_i] = target_info    
        state_routing = state_routing.reshape((routing_num, routing_target_num, state_dim))

        # logistic observation process
        state_logis = np.zeros((logis_num, feature_dim_logis))
        
        for logis_i in range(logis_num):
            # target_info
            target_info = []
            for target_j in range(logis_target_num):
                # index of agent and target
                index = [logis_i / logis_num, target_j / logis_target_num]
                # fule level of target j(routing agent)
                fuel_level = [fuel_left[target_j] / self.max_fuel]

                # Manhattan distance between i and j with respect to delta y, delta x
                # tranquality info of i, tranquality info of j
                distance = locs_routing[target_j] - locs_logistic[logis_i]
                tq_i = self.get_tranquality(padded_intensity, locs_logistic[logis_i])
                tq_j = self.get_tranquality(padded_intensity, locs_routing[target_j])
                
                distance = (np.array(distance) / self.dim).tolist()
                # First value miht be time feature
                if self.args.include_time_feature:
                    line = current_step + index + fuel_level + distance + tq_i + tq_j
                else:
                    line = index + fuel_level + distance + tq_i + tq_j 
                target_info += line
            state_logis[logis_i] = target_info    
        state_logis = state_logis.reshape((logis_num, logis_target_num, state_dim))


        state = [state_routing, state_logis]    
        return state
    
    def get_tranquality(self, p_intensity, p):
        # intensity_copy = copy.deepcopy(self.intensity)
        y_start = p[0]  # + 1 - self.vision
        y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
        x_start = p[1]  # + 1 - self.vision
        x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1
        cropped_intensity = p_intensity[y_start:y_end, x_start:x_end]
        cropped_intensity = cropped_intensity.reshape(-1).tolist()
        
        return cropped_intensity
    
    def get_empty_fuel_list(self, agent_info):
        empty_fuel_list = []
        for agent_id in range(len(agent_info)):
            if agent_info[agent_id][1] == 0:
                empty_fuel_list.append(agent_id)
            
        return empty_fuel_list
    
    def get_routing_fuel_list(self, agent_info):
        routing_fuel_list = []
        for agent_id in range(len(agent_info)):
            routing_fuel_list.append(agent_info[agent_id][1])
            
        return routing_fuel_list
    
    def get_heuristic_action(self, agent_pos, target_pos_list):
        # Action: 0 (up), 1 (right), 2 (down), 3 (left), 4 (stay)
        possible_actions = [0, 1, 2, 3, 4]
        # if self.seed_on_env:
        #     self.rng.shuffle(possible_actions)
        # else:    
        #     random.shuffle(possible_actions)
        random.shuffle(possible_actions)
        MD_distances = []
        # shuffled_actions = []
        for action in possible_actions:
            new_pos = self.move(agent_pos, action)
            action_distance = sum(self.get_taxi_distance(new_pos, target) for target in target_pos_list)
            MD_distances.append(action_distance)   
            # shuffled_actions.append(action)         
        
        action_index = np.argmin(MD_distances)
        action = possible_actions[action_index]
        
        # if MD_distances[action_index] == 0:
        #     np.random.choice([action, 4])
            
        return action
    
    def move(self, position, action):
        y, x = position
        # Up
        if action == 0:
            return max(0, y-1), x
        # Right
        elif action == 1:
            return y, min(self.dims[1]-1,  x+1)
        # Down
        elif action == 2:
            return min(self.dims[0] - 1, y+1), x
        # Left
        elif action == 3:
            return y, max(0, x-1)
        # Stay
        elif action == 4:
            return y, x
        
    def check_destination(self, agent_info, just_arrived_dest):
        for agent_id in range(len(agent_info)):
            agent_loc, agent_dest = agent_info[agent_id][0], agent_info[agent_id][2]
            distance = self.get_taxi_distance(agent_loc, agent_dest)
            if distance == 0:
                if self.reached_dest[agent_id] != 1:
                    self.reached_dest[agent_id] = 1
                    just_arrived_dest.append(agent_id)     
                
        return just_arrived_dest        
    
    def refuel_routing(self, routing_info, logis_info):
        # refueled_list = np.zeros((len(routing_info), len(logis_info)))

        prev_fuel_left = self.get_fuel_left(routing_info)
        routing_num = len(routing_info)
        logis_num = len(logis_info)
        
        routing_locs = np.array([routing_info[routing_id][0] for routing_id in range(len(routing_info))])
        logis_locs = np.array([logis_info[logis_id][0] for logis_id in range(len(logis_info))])
        
        routing_fuel = np.array([routing_info[routing_id][1] for routing_id in range(len(routing_info))])
        
        # self.reached_dest = np.ones(self.nrouting)
        on_dest = np.where(self.reached_dest == 1)[0]
        logis_loc_connected = {}
        refueled_list = []
        refueled_amount = []
        
        for idx_l in range(logis_num):
            logis_loc_connected[idx_l] = []
            
        for idx_r, p in enumerate(routing_locs):
            # do not have to refule the routing agent on destination point (reward also)
            if idx_r in on_dest:
                continue
            for idx_l, q in enumerate(logis_locs):
                if p[0] == q[0] and p[1] == q[1]:
                    # If connected, logistic agent refuel the routing agent according to its intensity
                    logis_loc_connected[idx_l].append(idx_r)  
                    
        for idx_l in range(logis_num):
            logis_pos = logis_locs[idx_l]  # logistics agent's position
            logis_intensity = self.intensity[logis_pos[0], logis_pos[1]]  # intensity level
            logis_connected = logis_loc_connected[idx_l]  # connected routing agents' indexes
            # refuel_per_timestep = int((self.max_fuel / 2) * logis_intensity)
            if self.dim == 5:  # (0,1,2,3) for each intensity level
                logis_index = int(logis_intensity * 3)
                refuel_levels_per_intensity = [0, 1, 2, 3]
                refuel_per_timestep = refuel_levels_per_intensity[logis_index]
            elif self.dim == 10:  # (0,1,3,5) for each intensity level
                logis_index = int(logis_intensity * 3)
                refuel_levels_per_intensity = [0, 1, 3, 5]
                refuel_per_timestep = refuel_levels_per_intensity[logis_index]
            elif self.dim == 15:  # (0,3,5,8) for each intensity level
                logis_index = int(logis_intensity * 3)
                refuel_levels_per_intensity = [0, 3, 5, 8]
                refuel_per_timestep = refuel_levels_per_intensity[logis_index]
            elif self.dim == 20:  # (0,4,7,10) for each intensity level
                logis_index = int(logis_intensity * 3)
                refuel_levels_per_intensity = [0, 4, 7, 10]
                refuel_per_timestep = refuel_levels_per_intensity[logis_index]
            elif self.dim == 30:  # (0,3,5,8) for each intensity level
                logis_index = int(logis_intensity * 3)
                refuel_levels_per_intensity = [0, 5, 10, 15]
                refuel_per_timestep = refuel_levels_per_intensity[logis_index]    
            elif self.dim == 40:  # (0,4,7,10) for each intensity level
                logis_index = int(logis_intensity * 3)
                refuel_levels_per_intensity = [0, 7, 14, 20]
                refuel_per_timestep = refuel_levels_per_intensity[logis_index]    
            else:
                raise RuntimeError("dimension should be chosen within the list [5, 10, 15, 20, 30, 40]")
            
            fuel_connected = {}
            for i in logis_connected:
                fuel_connected[i] = routing_fuel[i]
            
            logis_connected.sort(
                key=lambda x: fuel_connected[x])  # sort the routing agents' order by fuel levels, ascending
            
            # if self.limited_refuel and len(logis_connected) > 2:  # a logistics agent can refuel up to 2 routing agents: refuel routing agents with lower fuel levels
            #     logis_connected = logis_connected[:2]
                
            refueled_list += logis_connected
            
            # update fuel level in routing_info 
            for idx_r in logis_connected:
                previous_fuel = copy.deepcopy(routing_info[idx_r][1])
                routing_info[idx_r][1] += refuel_per_timestep
                if routing_info[idx_r][1] >= self.max_fuel:  # clamp the amount of fuel
                    refueled_amount.append(self.max_fuel - previous_fuel)
                    routing_info[idx_r][1] = self.max_fuel
                else:    
                    refueled_amount.append(refuel_per_timestep)

                if self.behavior_cloning:
                    self.fuel_left[idx_r] = routing_info[idx_r][1]

        # get post fuel left of agents
        post_fuel_left = self.get_fuel_left(routing_info)
        return routing_info, refueled_list, refueled_amount, logis_loc_connected, prev_fuel_left, post_fuel_left
    
    def set_destination_index(self):        
        for i, goal_index in enumerate(self.agentwise_dest_id):
            self.routing[i]['goal'] = goal_index

    def set_initial_dest_distance(self):
        for agent_id in range(len(self.routing)):
            goal_loc = self.get_routing_goal(agent_id)
            routing_loc = self.get_routing_location(agent_id)
            init_dist = self.get_taxi_distance(goal_loc, routing_loc)
            self.routing[agent_id]['init_goal_distance'] = init_dist

    def set_routing_location(self, routing_id, loc):
        self.routing[routing_id]['location'] = loc
        
    def set_logis_location(self, logis_id, loc):
        self.logis[logis_id]['location'] = loc
        
    def set_routing_fuel(self, routing_id, fuel):
        self.routing[routing_id]['fuel'] = fuel
        
    def set_logis_fuel(self, logis_id, fuel):
        self.logis[logis_id]['fuel'] = fuel

    def get_init_dest_distance(self, routing_id):
        return self.routing[routing_id]['init_goal_distance']

    def get_fuel_left(self, routing_info):
        fuel_left = np.zeros(self.nrouting)
        for idx_r in range(self.nrouting):
            fuel_left[idx_r] = routing_info[idx_r][1]
        return fuel_left    
        
    def get_routing_location(self, routing_id):
        return self.routing[routing_id]['location']
    
    def get_logis_location(self, logis_id):
        return self.logis[logis_id]['location']
    
    def get_routing_fuel(self, routing_id):
        return self.routing[routing_id]['fuel']
    
    def get_logis_fuel(self, logis_id):
        return self.logis[logis_id]['fuel']
    
    def get_routing_goal(self, routing_id):
        goal_id = self.routing[routing_id]['goal']
        return self.dest_pos[goal_id]
    
    def get_routing_targets_pose(self, logis_info, r_goal):
        target_pos_list = [logis_info[i][0] for i in range(len(logis_info))]
        target_pos_list.append(r_goal)
        return np.array(target_pos_list)
        
    def get_logis_targets_pose(self, routing_info):
        target_pos_list = np.array([routing_info[i][0] for i in range(len(routing_info))])   
        return target_pos_list
    
    def get_taxi_distance(self, pos_x, pos_y):
        return abs(pos_x[0] - pos_y[0]) + abs(pos_x[1] - pos_y[1])

    def get_info(self):
        infos = [{} for i in range(self.n_total)]  # info per num. of routing agents
        for i in range(self.n_total):
            infos[i] = {"battles_won": self.battles_won,
                        "battles_game": self.battles_game,
                        "battles_draw": self.timeouts,
                        "bad_transition": False,
                        "won": self.battle_won,
                        "episode_steps": self._episode_steps,
                        "locs": np.vstack([self.routing_loc, self.logis_loc]),
                        "dest": self.dest_pos,
                        "dest_id": self.agentwise_dest_id,
                        "fuel_left": self.fuel_left
                        }
        return infos

    def intensity_update(self):
        self.intensity = self.intensity_data[:, :, self.current_step]

    def sample_init_position_of_logistics(self):
        if self.args.logis_init_position_over_the_space:
            if self.seed_on_env:
                idx = self.rng.choice(np.prod(self.dims), self.nlogis, replace=False)
            else:    
                idx = np.random.choice(np.prod(self.dims), (self.nlogis), replace=False)
            list_of_locs = np.vstack(np.unravel_index(idx, self.dims)).T
            return list(list_of_locs[:, 1]), list(list_of_locs[:, 0])
        else:
            # random sampling within a half circle centered at the center point at the bottom edge
            R_half_circle = self.num_block_y / 2  # must deal with float so we don't use self.num_block_x
            x_sampled = []
            y_sampled = []
            for _ in range(self.nlogis):
                r_sampled = R_half_circle * math.sqrt(random.random())
                theta_sampled = random.random() * math.pi
                x = R_half_circle + r_sampled * math.cos(theta_sampled)
                y = (self.num_block_x) - r_sampled * math.sin(theta_sampled)
                x = math.ceil(x)
                y = math.ceil(y)
                if x < 1:
                    x = 1
                if x >= self.num_block_x:
                    x = self.num_block_x - 1
                if y < 1:
                    y = 1
                if y >= self.num_block_y:
                    y = self.num_block_y - 1
                x_sampled.append(x)
                y_sampled.append(y)
            return x_sampled, y_sampled

    # def seed(self):
    #     return self.args.seed

    def get_coordinates(self):

        x_init_routing = [0] * self.nrouting  # horizontally left edge
        if self.seed_on_env:
            y_init_routing = list(self.rng.choice(self.num_block_y, self.nrouting, replace=False))
        else:
            y_init_routing = list(np.random.choice(self.num_block_y, self.nrouting, replace=False))  # random sampling
        x_logis, y_logis = self.sample_init_position_of_logistics()
        x = x_init_routing + x_logis
        y = y_init_routing + y_logis
        return np.vstack((np.array(y), np.array(x))).T


    def _set_grid(self):
        self.grid = np.arange(self.BASE).reshape(self.dims)
        # Mark agents in grid
        # self.grid[self.predator_loc[:,0], self.predator_loc[:,1]] = self.predator_ids
        # self.grid[self.prey_loc[:,0], self.prey_loc[:,1]] = self.prey_ids

        # Padding for vision
        self.grid = np.pad(self.grid, self.vision, 'constant', constant_values=self.OUTSIDE_CLASS)

        # self.empty_bool_base_grid = self._onehot_initialization(self.grid)
        # # encode dest_pos along with grid
        # self.empty_bool_base_grid[:, :, self.BASE + self.dest_pos_encode] = 1

    def _get_obs(self):
        self.bool_base_grid = self.empty_bool_base_grid.copy()

        # Intensity encoding
        for i in range(self.dims[0]):
            for j in range(self.dims[1]):
                if self.intensity[i, j] == 0:
                    self.bool_base_grid[i+self.vision, j+self.vision, -4] += 1
                elif self.intensity[i, j] == 1/3:
                    self.bool_base_grid[i+self.vision, j+self.vision, -3] += 1
                elif self.intensity[i, j] == 2/3:
                    self.bool_base_grid[i+self.vision, j+self.vision, -2] += 1
                else: # self.intensity[i, j] == 1
                    self.bool_base_grid[i+self.vision, j+self.vision, -1] += 1

        # for j in range(self.num_dest):
        #     self.bool_base_grid[self.dest_pos[j][0], self.dest_pos[j][1], self.DEST_CLASS] += 1

        for i, p in enumerate(self.routing_loc):
            self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.ROUTING_CLASS] += i # to denote there is routing agent
            # print('FUEL_START_IDX and self.fuel_left[i] are: ', self.FUEL_START_IDX, self.fuel_left[i])
            self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.FUEL_START_IDX + self.fuel_left[i]] += 1 # encode fuel level
            # encode dest_pos
            self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.BASE + self.dest_pos_encode[self.agentwise_dest_id[i]]] += 1

        for i, p in enumerate(self.logis_loc):
            self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.LOGISTICS_CLASS] += i+self.nrouting
            if self.limited_refuel: # bin the left fuel of logis agents, fuel level of i-th logis agent is encoded at self.fuel_left[i+self.nrouting]
                self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.FUEL_START_IDX + int(self.fuel_left[i+self.nrouting]/self.max_fuel)] += 1  # encode fuel level
            for j in range(self.num_dest): # logistics agents know all destination positions
                self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.BASE + self.dest_pos_encode[j]] = 1

        obs = []
        for p in self.routing_loc:
            #print(p)
            slice_y = slice(p[0], p[0] + (2 * self.vision) + 1)
            slice_x = slice(p[1], p[1] + (2 * self.vision) + 1)
            #print(self.bool_base_grid[slice_y, slice_x].shape)
            obs.append(self.bool_base_grid[slice_y, slice_x])

        if self.enemy_comm and self.moving_logis:
            for p in self.logis_loc:
                #print(p)
                slice_y = slice(p[0], p[0] + (2 * self.vision) + 1)
                slice_x = slice(p[1], p[1] + (2 * self.vision) + 1)
                obs.append(self.bool_base_grid[slice_y, slice_x])
        # obs = np.stack(obs)
        # return obs
        # obs = np.expand_dims(obs, axis=1)  # n * 1 * (2 * self.vision + 1) * (2 * self.vision + 1) * self.vocab_size
        self.obs = obs
        return obs

    def get_obs_agent(self, agent_id):
        """ Returns observation for agent_id """
        return self._get_obs()[agent_id]

    def get_obs_size(self):
        """ Returns the shape of the observation """
        # TODO: figure out why 29
        # return [self.vocab_size]
        return [self.vocab_size * ((2 * self.vision + 1) ** 2)]

    def get_state(self):
        # '''global state'''
        # #state = np.vstack((self.predator_loc, self.prey_loc))
        # state = np.vstack((self.routing_loc, self.logis_loc))
        # # print('state shape', state.shape) # (7, 2)
        # state = np.reshape(state, (-1)) / (self.dim - 1)  # flatten and normalize
        # state = np.append(state, self._episode_steps / self.episode_limit)
        # '''static SSN'''
        # # state = np.array([self.nfriendly_P, 0, self.dim, 400])
        # self.state = []
        # for i in range(self.n_total):
        #     self.state.append(state)
        # # self.state = [self.state
        # # print('Debug, state shape', state.shape)
        # return self.state

        # this is the coordinates in the world of each predator, capture and prey agents;
        state = np.vstack((self.routing_loc, self.logis_loc, self.dest_pos))

        state = np.reshape(state, (-1))  # flatten
        state = np.concatenate([state, self.fuel_left])

        state = np.append(state, self.current_step / self.episode_limit)
        # states = []
        # for i in range(self.n_total):
        #     states.append(state)
        states = np.tile(state, (self.n_total, 1))
        
        return states

    def get_state_size(self):
        """ Returns the shape of the state"""
        # state_size = (self.n_agents + self.nprey) * 2 + 1
        # state_size = self.n_agents
        # if self.enemy_comm:
        #     state_size += self.nlogis
        # state_size = state_size * 2 + 1
        # state_size = 4

        state_size = self.n_total * 2 + self.num_dest * 2 + 1
        state_size += self.nrouting
        if self.limited_refuel:
            state_size += self.nlogis

        return [state_size]


    def get_avail_actions(self):
        ''' all actions are available'''
        avail_actions = []
        for i in range(self.n_total):
            avail_actions.append([1] * self.naction)
        return avail_actions

    def get_avail_agent_actions(self, agent_id):
        """ Returns the available actions for agent_id """
        '''should be all the same'''
        return self.get_avail_actions()[agent_id]

    def get_total_actions(self):
        """ Returns the total number of actions an agent could ever take """
        # TODO: This is only suitable for a discrete 1 dimensional action space for each agent
        return self.naction

    def _get_tensor_obs(self):
        """
        Notes: axis is initialized from the top corner. For example, (1,0) (one down, 0 right) refers to
        array([[0., 0., 0., 0., 0.],
               [1., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.]])
        """
        # this code is based on the assumption that self.vision = 1
        assert self.vision == 1 or self.vision == 2
        ### in the above, self.true_feature_map = np.zeros((self.dim, self.dim, 4 + self.nfriendly_P + self.nfriendly_A))
        true_feature_map = self.true_feature_map.copy()
        ### TODOs: Must confirm it later, specifically the dest_pos should be encoded differently in routing and logis, but it seems like only sub_obs[0] is used??
        # for i in ['routing', 'logistics', 'dest', 'self']:
        for i in ['routing', 'logistics', 'self_fuel', 'self']:
            if i == 'routing':
                for j, p in enumerate(self.routing_loc):
                    true_feature_map[p[0], p[1], 0] += 1#j+1 # encode agent id ## TODOs: overlapping -- it will be weird, should we change it to 1?
            elif i == 'logistics':
                for j, p in enumerate(self.logis_loc):
                    true_feature_map[p[0], p[1], 1] += 1#j+self.nrouting+1 # encode agent id ## TODOs: overlapping -- it will be weird, should we change it to 1?
            # elif i == 'dest':
            #     for p in self.dest_pos:
            #         true_feature_map[p[0], p[1], 2] = 1 # Destination is encoded in 'self'
            elif i == 'self_fuel':
                pass # later fuel level will be recorded
            elif i == 'self':
                all_locs = np.vstack([self.routing_loc, self.logis_loc])
                for j, p in enumerate(all_locs):
                    # if (self.limited_refuel) or (j < self.nrouting):
                    #     true_feature_map[p[0], p[1], 4 + j] = self.fuel_left[j]
                    # elif (not self.limited_refuel) and (j >= self.nrouting):
                    #     true_feature_map[p[0], p[1], 4 + j] = self.dim * self.dim # to denote this logis agent has enough fuel
                    true_feature_map[p[0], p[1], 4 + j] = j+1

                    if j < self.nfriendly_P:  # routing
                        agent_dest = self.dest_pos[self.agentwise_dest_id[j]]
                        true_feature_map[agent_dest[0], agent_dest[1], 4 + j] = -1  # to encode its dest_pos
                    else:  # j >= self.nfriendly_P, logis
                        for k in self.dest_pos:
                            true_feature_map[k[0], k[1], 4 + j] = -1  # logis knows all dest

        true_feature_map[:, :, 3] = self.intensity[:, :] # it encodes tranquility map

        obs = []
        agent_counter = 0
        
        padded_feature_map_0 = np.pad(true_feature_map[:, :, 0], self.vision, constant_values=-1)
        padded_feature_map_1 = np.pad(true_feature_map[:, :, 1], self.vision, constant_values=-1)
        padded_feature_map_2 = np.pad(true_feature_map[:, :, 2], self.vision, constant_values=-1)
        padded_feature_map_3 = np.pad(true_feature_map[:, :, 3], self.vision, constant_values=-1)
        
        for j, p in enumerate(self.routing_loc):

            ### we assume self.vision = 1
            # in the above,
            # if self.vision == 0:
            #     self.feature_map = [np.zeros((1, 1, 3)), np.zeros((self.dim, self.dim, 1))]
            # elif self.vision == 1: ### this is the case
            #     self.feature_map = [np.zeros((4, 3, 3)), np.zeros((self.dim, self.dim, 1))]
            # else:
            #     self.feature_map = [np.zeros((3, 5, 5)), np.zeros((self.dim, self.dim, 1))]

            sub_obs = copy.deepcopy(self.feature_map)


            # self.vision is always larger than 0
            y_start = p[0]  # + 1 - self.vision
            y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
            x_start = p[1]  # + 1 - self.vision
            x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1

            sub_obs[0][0] = padded_feature_map_0[y_start:y_end, x_start:x_end]
            sub_obs[0][1] = padded_feature_map_1[y_start:y_end, x_start:x_end]
            sub_obs[0][2] = padded_feature_map_2[y_start:y_end, x_start:x_end]
            sub_obs[0][3] = padded_feature_map_3[y_start:y_end, x_start:x_end]
            sub_obs[1] = true_feature_map[:, :, 4 + agent_counter]

            # Record fuel level
            sub_obs[0][2][self.vision, self.vision] = self.fuel_left[j]

            agent_counter += 1
            obs.append(sub_obs)

        for j, p in enumerate(self.logis_loc):

            sub_obs = copy.deepcopy(self.feature_map)
          
            # self.vision is always larger than 0
            y_start = p[0]  # + 1 - self.vision
            y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
            x_start = p[1]  # + 1 - self.vision
            x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1
            
            sub_obs[0][0] = padded_feature_map_0[y_start:y_end, x_start:x_end]
            sub_obs[0][1] = padded_feature_map_1[y_start:y_end, x_start:x_end]
            sub_obs[0][2] = padded_feature_map_2[y_start:y_end, x_start:x_end]
            sub_obs[0][3] = padded_feature_map_3[y_start:y_end, x_start:x_end]
            sub_obs[1] = true_feature_map[:, :, 4 + agent_counter]

            # Record fuel level
            if self.limited_refuel:
                sub_obs[0][2][self.vision, self.vision] = self.fuel_left[j+self.nrouting]
            else:
                sub_obs[0][2][self.vision, self.vision] = self.dim * self.dim  # to denote this logis agent has enough fuel

            agent_counter += 1
            obs.append(sub_obs)

        obs = np.stack(obs)

        return obs

    def reward_terminal(self):
        return np.zeros_like(self._get_reward())
        # return np.zeros_like(self._get_reward()[0])

    def _onehot_initialization(self, a):
        ncols = self.vocab_size
        #print('vocab_size: ', ncols)
        out = np.zeros(a.shape + (ncols,), dtype=int)
        out[self._all_idx(a, axis=2)] = 1
        return out

    def _all_idx(self, idx, axis):
        grid = np.ogrid[tuple(map(slice, idx.shape))]
        grid.insert(axis, idx)
        return tuple(grid)
    
    def get_reward_sparse(self, refueled_list, refueled_amount, just_empty_fuel_list, just_arrived_dest):
        
        gr_arrived_dest = 0
        gr_empty_fuel = 0
        empty_fuel_occurence = False
        
        gr_arrived_dest_min = 100

        # empty fuel penalty
        if len(just_empty_fuel_list) > 0:
            for empty_agent in just_empty_fuel_list:
                if self.reached_dest[empty_agent] == 0:
                    # gr_empty_fuel -= 0.01
                    # gr_empty_fuel -= 1
                    gr_empty_fuel -= 5
                    empty_fuel_occurence = True
                elif self.reached_dest[empty_agent] == 1:
                    gr_empty_fuel += 0

        # non-arrival penalty
        if self.current_step == self.episode_limit:
            if not np.all(self.reached_dest == 1):
                gr_arrived_dest = -10    
        # if self.current_step == self.episode_limit:
        #     if not np.all(self.reached_dest == 1):
        #         gr_arrived_dest = -10

        # arrival reward
        if len(just_arrived_dest) != 0:
            if np.all(self.reached_dest == 1):
                for routing_id in just_arrived_dest:
                    
                    init_distance = self.get_init_dest_distance(routing_id)
                    current_step = self.current_step
                    
                    # if current_step < init_distance:
                    #     raise RuntimeError("impossible")
                    # gr_arrived_dest_can = 10*(1 - 1 / (1 + math.exp(-0.5 * (current_step - init_distance - 30))))
                    gr_arrived_dest_can = 10
                    if gr_arrived_dest_can <= gr_arrived_dest_min:
                        gr_arrived_dest_min = gr_arrived_dest_can
                    
                gr_arrived_dest = gr_arrived_dest_min
            
        gr = np.sum([gr_arrived_dest, gr_empty_fuel])
        
        others = dict(
            arrived_dest_reward = gr_arrived_dest,
            empty_fuel_reward = gr_empty_fuel,
            Reward = gr
        )        
        
        return gr, others, empty_fuel_occurence
    
    def get_reward_frequent(self, routing_info, logis_info, logis_loc_connected, 
                            just_empty_fuel_list, just_arrived_dest, prev_fuel_left, post_fuel_left):

        fueled_amount = post_fuel_left - prev_fuel_left                    
        
        empty_fuel_occurence = False
        n = self.nrouting if (not self.moving_logis) else self.nrouting + self.nlogis
        reward = np.full(n, -0.05) # each time step, agents get timestep penalty to not slack off
        # reward = np.zeros(n)
        on_dest = []
        not_on_dest = []
        for j in range(self.nrouting):
            if self.reached_dest[j] == 1:
                on_dest.append(j)
            else:
                not_on_dest.append(j)
                dist_to_dest = self.get_taxi_distance(routing_info[j][0], routing_info[j][2])
                # reward[j] = -0.01 * dist_to_dest # more penalty for agents further from the destination
                reward[j] = -0.05 * dist_to_dest # more penalty for agents further from the destination

        on_dest = np.array(on_dest, dtype=int)
        not_on_dest = np.array(not_on_dest, dtype=int)
        just_arrived_dest = np.array(just_arrived_dest, dtype=int)
        nb_routing_on_dest = on_dest.size
        nb_just_arrived = just_arrived_dest.size

        # reward for arriving at destination points
        reward[on_dest] = 0.1 * nb_just_arrived
        # reward[on_dest] = 2.5 * nb_just_arrived
        # reward[on_dest] = 10 * nb_just_arrived


        # If routing agents meet an logistics agent (refuelling), logistics agents get reward
        for idx_l in range(self.nlogis):    
            if len(logis_loc_connected[idx_l]) > 0:
                logis_intensity = self.intensity[logis_info[idx_l][0][0], logis_info[idx_l][0][1]]
                connected_routing = logis_loc_connected[idx_l]
                for idx_r in connected_routing:
                    if fueled_amount[idx_r] > 0:
                        reward[self.nrouting + idx_l] = self.CONNECT_REWARD * logis_intensity
                        # reward[self.nrouting + idx_l] = 0.2 * logis_intensity

        # for idx_l in range(self.nlogis):    
        #     if len(logis_loc_connected[idx_l]) > 0:
        #         logis_intensity = self.intensity[logis_info[idx_l][0][0], logis_info[idx_l][0][1]]
        #         # reward[self.nrouting + idx_l] = self.CONNECT_REWARD * logis_intensity
        #         reward[self.nrouting + idx_l] = 0.2 * logis_intensity


        # empty fuel penalty
        if len(just_empty_fuel_list) > 0:
            for empty_agent in just_empty_fuel_list:
                if self.reached_dest[empty_agent] == 0:
                    reward[:] = -10.0
                    # reward[:] = -5.0
                    empty_fuel_occurence = True
                elif self.reached_dest[empty_agent] == 1:
                    pass

        # failure penalty at epiosde limit
        # if self.current_step == self.episode_limit:
            # if not np.all(self.reached_dest == 1):
            #     reward[:] = -10.0       

        # reward scale
        reward = self.reward_scale * reward

        gr = np.sum(reward)
        
        # place holder code
        others = dict(
            arrived_dest_reward = 0,
            empty_fuel_reward = 0,
            Reward = gr
        )                

        return gr, others, empty_fuel_occurence



    def _get_reward(self):  

        n = self.nrouting if (not self.moving_logis) else self.nrouting + self.nlogis

        reward = np.full(n, -0.05) # each time step, agents get timestep penalty to not slack off
        # reward = np.zeros(n)
        on_dest = []
        not_on_dest = []
        just_arrived_dest = []
        for j in range(self.nrouting):
            if np.all(self.routing_loc[j] == self.dest_pos[self.agentwise_dest_id[j]]):
                on_dest.append(j)
                if self.reached_dest[j] != 1:
                    self.reached_dest[j] = 1
                    just_arrived_dest.append(j)
            else:
                not_on_dest.append(j)
                dist_to_dest = self.get_taxi_distance(self.routing_loc[j], self.dest_pos[self.agentwise_dest_id[j]])
                reward[j] = -0.05 * dist_to_dest # more penalty for agents further from the destination

        on_dest = np.array(on_dest, dtype=int)
        not_on_dest = np.array(not_on_dest, dtype=int)
        just_arrived_dest = np.array(just_arrived_dest, dtype=int)
        nb_routing_on_dest = on_dest.size
        nb_just_arrived = just_arrived_dest.size

        # if self.mode == 'cooperative':
        #     reward[on_dest] = self.POS_DEST_REWARD * nb_routing_on_dest
        # elif self.mode == 'competitive':
        #     if nb_routing_on_dest:
        #         reward[on_dest] = (self.POS_DEST_REWARD / nb_routing_on_dest)
        # elif self.mode == 'mixed':
        #     reward[on_dest] = self.POS_DEST_REWARD
        # else:
        #     raise RuntimeError("Incorrect mode, Available modes: [cooperative|competitive|mixed]")

        if self.mode == 'cooperative':
            # agents on destination are rewarded every time an agent is arriving
            reward[on_dest] = 0.1 * nb_just_arrived
        elif self.mode == 'competitive':
            # agents on destination are penalized every time an agent is arriving
            # agents having just arrived the destination are rewarded
            if nb_routing_on_dest:
                reward[on_dest] = -0.1 * nb_just_arrived
                reward[just_arrived_dest] = 0.1#self.POS_DEST_REWARD
        elif self.mode == 'mixed':
            # agents having just arrived the destination are rewarded
            reward[on_dest] = 0.0
            reward[just_arrived_dest] = 0.1#self.POS_DEST_REWARD
        else:
            raise RuntimeError("Incorrect mode, Available modes: [cooperative|competitive|mixed]")


        # self.reached_dest[on_dest] = 1

        if np.all(self.reached_dest == 1) and ((self.mode == 'mixed') or (self.mode == 'cooperative')):
            # self.episode_over = True
            # self.success = True
            self.battles_won += 1
            self.battles_game += 1
            self.episode_over = True
            self.battle_won = True


        # Success ratio
        if self.mode != 'competitive':
            if nb_routing_on_dest == self.nrouting:
                self.stat['success'] = 1
                # self.episode_over = True
                # print('episode_over is True due to success!')
            else:
                self.stat['success'] = 0

        ## If routing agents meet an logistics agent (refuelling), logistics agents get reward
        logis_loc_connected = {}
        for idx_l in range(self.nlogis):
            if self.limited_refuel:
                assert self.fuel_left[self.nrouting + idx_l] >= 0
                assert self.fuel_left[self.nrouting + idx_l] <= self.max_fuel_logis
            logis_loc_connected[idx_l] = []
        for idx_r, p in enumerate(self.routing_loc):
            #print(self.fuel_left[idx_r])
            assert self.fuel_left[idx_r] >= 0
            assert self.fuel_left[idx_r] <= self.max_fuel
            # If this agent has arrived the destination, do not do anything since we already gave them the reward
            if idx_r in on_dest:
                continue
            # If fuel_left=0, get minus rewards for both routing & logistic agents
            if self.fuel_left[idx_r] == 0:
                reward[:] = -10.0
                self.episode_over = True
                # print('episode_over is True due to running out of fuel from %d-th agent' % idx_r)
                break

            for idx_l, q in enumerate(self.logis_loc):
                if p[0] == q[0] and p[1] == q[1]:
                    # If connected, logistic agent refuel the routing agent according to its intensity
                    logis_loc_connected[idx_l].append(idx_r)
                    # # Routing agents get reward # Not yet confirmed
                    # reward[idx_r] = self.CONNECT_REWARD
                    # Logistic agents get reward
                    if self.moving_logis and ((not self.limited_refuel) or (self.fuel_left[self.nrouting + idx_l] > 0)):
                        reward[self.nrouting + idx_l] = self.CONNECT_REWARD
            # if self.reached_dest[idx_r] == 0:
            self.fuel_left[idx_r] -= 1  # Each time, routing agents not at the dest consume fuel by the amount of 1

        # Refuel
        if not self.episode_over:
            for idx_l in range(self.nlogis):
                logis_pos = self.logis_loc[idx_l]  # logistics agent's position
                logis_intensity = self.intensity[logis_pos[0], logis_pos[1]]  # intensity level
                logis_connected = logis_loc_connected[idx_l]  # connected routing agents' indexes
                # refuel_per_timestep = int((self.max_fuel / 2) * logis_intensity)
                if self.dim == 5:  # (0,1,2,3) for each intensity level
                    logis_index = int(logis_intensity * 3)
                    refuel_levels_per_intensity = [0, 1, 2, 3]
                    refuel_per_timestep = refuel_levels_per_intensity[logis_index]
                elif self.dim == 10:  # (0,1,3,5) for each intensity level
                    logis_index = int(logis_intensity * 3)
                    refuel_levels_per_intensity = [0, 1, 3, 5]
                    refuel_per_timestep = refuel_levels_per_intensity[logis_index]
                elif self.dim == 15:  # (0,3,5,8) for each intensity level
                    logis_index = int(logis_intensity * 3)
                    refuel_levels_per_intensity = [0, 3, 5, 8]
                    refuel_per_timestep = refuel_levels_per_intensity[logis_index]
                elif self.dim == 20:  # (0,4,7,10) for each intensity level
                    logis_index = int(logis_intensity * 3)
                    refuel_levels_per_intensity = [0, 4, 7, 10]
                    refuel_per_timestep = refuel_levels_per_intensity[logis_index]
                else:
                    refuel_per_timestep = int((self.max_fuel / 2) * logis_intensity)
                # fuel_connected = [self.fuel_left[i] for i in logis_connected] # connected routing agents' fuel levels
                fuel_connected = {}
                for i in logis_connected:
                    fuel_connected[i] = self.fuel_left[i]
                # print('ocmulti line 636: ', logis_pos, logis_intensity, logis_connected, fuel_connected)
                logis_connected.sort(
                    key=lambda x: fuel_connected[x])  # sort the routing agents' order by fuel levels, ascending
                if self.limited_refuel and len(logis_connected) > 2:  # a logistics agent can refuel up to 2 routing agents: refuel routing agents with lower fuel levels
                    logis_connected = logis_connected[:2]
                # print('ocmulti line643, logis_connected sorted: ', logis_connected)
                if not self.limited_refuel:
                    for idx_r in logis_connected:
                        self.fuel_left[idx_r] += refuel_per_timestep
                        if self.fuel_left[idx_r] > self.max_fuel:  # clamp the amount of fuel
                            self.fuel_left[idx_r] = self.max_fuel
                else:  # self.limited_refuel
                    for idx_r in logis_connected:
                        max_refuel_amount = min(self.max_fuel - self.fuel_left[idx_r], refuel_per_timestep)
                        refuel_amount = min(max_refuel_amount, self.fuel_left[self.nrouting + idx_l])
                        self.fuel_left[idx_r] += refuel_amount
                        self.fuel_left[self.nrouting + idx_l] -= refuel_amount
                        # if self.fuel_left[idx_r] > self.max_fuel:  # clamp the amount of fuel
                        #     self.fuel_left[idx_r] = self.max_fuel

        return reward