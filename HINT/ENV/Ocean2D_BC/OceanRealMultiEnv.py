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
from gym import spaces
import time
import os
from ENV.waves import WaveData
from gym.spaces import Discrete

import copy
from ENV.Ocean2D_BC.render import render


class OceanRealMulti(gym.Env):
    def __init__(self, args, rank,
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
                        second_reward_scheme=False,
                        # episode_limit=100,
                        ):

        self.__version__ = "0.0.1"
        self.rank = rank # indicator or cpu thread
        self.args = args
        '''defaulty params'''
        self.tensor_obs = args.tensor_obs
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
        self.win_game = False
        self.limited_refuel = args.limited_refuel
        # self.nprey = n_enemies
        # self.npredator = args.num_P
        ### no enemies in ocean env
        self.nrouting = self.nfriendly_P
        self.nlogis = self.nfriendly_A
        dim = args.dim
        self.dims = (dim, dim)
        self.dim = dim
        self.mode = args.mode # default cooperative
        self.enemy_comm = enemy_comm
        self.stay = not no_stay
        self.shared_reward = False # always individual reward
        self.second_reward_scheme = second_reward_scheme
        self.scenario_difficulty = args.scenario_difficulty
        self.episode_limit = args.episode_limit
        # self.max_steps = self.episode_limit
        self.n_agents = self.nfriendly_P
        self.n_total = self.nrouting
        if self.enemy_comm:
            self.n_total += self.nlogis
        # self.nagents = self.nfriendly_P
        self._episode_steps = 0
        self.battles_won = 0
        self.battles_game = 0
        self.timeouts = 0
        self.total_steps = 0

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

        self.episode_num = 0

        self.out_of_fuel_end = args.out_of_fuel_episode_end
        # self.PREY_CLASS += self.BASE
        # self.PREDATOR_CLASS += self.BASE
        # # self.PREDATOR_CAPTURE_CLASS += self.BASE
        # # self.state_len = (self.nfriendly_P + self.nfriendly_A + 1) # Change this if you change state_len in main_copy.py
        #
        # # self.vocab_size = self.BASE + self.state_len
        # # 4 is 4 types of classes!
        # self.num_classes = 4
        # self.vocab_size = self.BASE + self.num_classes


        # Maximum fuel routing agent can take at once
        # self.max_fuel = int(self.BASE / 4) #int(self.BASE / 2)
        self.max_fuel = int(self.dim)
        self.max_fuel_logis = self.BASE  # dim * dim
        # self.fuel_left = np.array([self.max_fuel] * self.nrouting)
        if not self.limited_refuel:
            self.fuel_left = np.array([self.max_fuel] * self.nrouting)
        else:  # self.limited_refuel
            self.fuel_left = np.array([self.max_fuel] * (self.nrouting + self.nlogis))
            self.fuel_left[self.nrouting:] = self.max_fuel_logis

        # Setting max vocab size for 1-hot encoding
        # if not self.limited_refuel:
        #     # Setting max vocab size for 1-hot encoding
        #     self.vocab_size = self.BASE + self.BASE + 1 + 1 + 1 + 1 + 1 + (1 + self.max_fuel) + self.intensity_levels
        #     #         grid (for agent's loc and dest_pos) + outside + logis + dest + routing + fuel level (0~max_fuel) + intensity levels
        # else: # self.limited_refuel
        #     # Setting max vocab size for 1-hot encoding
        #     self.vocab_size = self.BASE + self.BASE + 1 + 1 + 1 + 1 + 1 + (1 + self.max_fuel_logis) + self.intensity_levels
        #     #         grid (for agent's loc and dest_pos) + outside + logis + dest + routing + fuel level (0~max_fuel) + intensity levels

        # Bin logis fuel level (e.g. 100) into routing fuel level (e.g. 10) to reduce the observation size
        self.vocab_size = self.BASE + self.BASE + 1 + 1 + 1 + 1 + 1 + (1 + self.max_fuel) + self.intensity_levels
        #         grid (for agent's loc and dest_pos) + outside + logis + dest + routing + fuel level (0~max_fuel) + intensity levels
        # Observation for each agent will be vision * vision ndarray
        # self.observation_space = spaces.Box(low=0, high=1,
        #                                     shape=(self.vocab_size, (2 * self.vision) + 1, (2 * self.vision) + 1),
        #                                     dtype=int)
        # # Actual observation will be of the shape 1 * (nrouting+nlogis) * (2v+1) * (2v+1) * vocab_size

        if self.tensor_obs:
            self.observation_space_tens = spaces.Box(-np.inf, np.inf, shape=[self.dim, self.dim, 4])
            # if self.vision == 0:
            #     self.feature_map = [np.zeros((1, 1, 3)), np.zeros((self.dim, self.dim, 1))]
            # elif self.vision == 1:
            #     # self.feature_map = [np.zeros((3, 3, 3)), np.zeros((self.dim, self.dim, 1))]
            #     self.feature_map = [np.zeros((5, 3, 3)), np.zeros((self.dim, self.dim, 1))] # Channels: 1, 2, 3 each for logis, routing, dest & 4 for pairing from scheduler & 5 for intensity
            # else:
            #     self.feature_map = [np.zeros((3, 5, 5)), np.zeros((self.dim, self.dim, 1))]
            self.feature_map = [np.zeros((4, 2*self.vision+1, 2*self.vision+1)), np.zeros((self.dim, self.dim, 1))]  # Channels: 1, 2, 3 each for logis, routing, dest & 4 for pairing from scheduler & 5 for intensity
            self.scheduling_feature_map = [np.zeros((5, 2 * self.vision + 1, 2 * self.vision + 1)), np.zeros((self.dim, self.dim, 1))]  # Channels: 1, 2, 3 each for logis, routing, dest & 4 for pairing from scheduler & 5 for intensity

            # self.true_feature_map = np.zeros((self.dim, self.dim, 3 + self.nfriendly_P + self.nfriendly_A))
            self.true_feature_map = np.zeros((self.dim, self.dim, 4 + self.nfriendly_P + self.nfriendly_A))
            self.true_feature_scheduling_map = np.zeros((self.dim, self.dim, 5 + self.nfriendly_P + self.nfriendly_A))
        else:
            self.observation_space = spaces.Box(low=0, high=1,
                                                shape=(self.vocab_size, (2 * self.vision) + 1, (2 * self.vision) + 1),
                                                dtype=int)
            # Actual observation will be of the shape 1 * npredator * (2v+1) * (2v+1) * vocab_size


        self.action_space = []
        self.observation_space = []
        self.share_observation_space = []

        for i in range(self.n_total):
            self.action_space.append(Discrete(self.naction))
            self.share_observation_space.append(self.get_state_size())

            if self.tensor_obs:
                # self.observation_space.append(self.observation_space_tens)
                # this is the shape of the obs array from the environment in tensor_obs; in the policy this (3,2) of arrays
                # needs to converted in states and obs in tensor format inside the policy
                self.observation_space.append([2])
            else:
                self.observation_space.append(self.get_obs_size())

        self.num_block_y = self.dim
        self.num_block_x = self.dim
        # load wave information
        if self.rank != 1000:
            self.WaveData = WaveData()
            self.whole_intensity_data = self.WaveData.get_region_intensity_all_data(self.scenario_difficulty)  # spatio-temporal data
        else:
            pass
        # self.intensity_data = self.whole_intensity_data  # self.random_pick_intensity_data()
        self.current_step = 0
        self.current_epoch_rate = -1

        # TODO: write action and observation spaces
        # adapted part for BC merge
        self.log_dir = args.log_dir
        self.render_save = args.render_save
        print('Student OceanRealMultiEnv is initialized')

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


    def render(self):
        '''not implemented'''
        pass
        raise NotImplementedError


    def close(self):
        '''not applicable to PP or PCP'''
        pass
        raise NotImplementedError


    def save_replay(self):
        '''not implemented'''
        pass
        raise NotImplementedError
    
    def seed(self, seed, seed_on_env):
        self.seed_on_env = seed_on_env
        if self.seed_on_env:
            self.rng = np.random.default_rng(seed)
        return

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
                                                            start_long:start_long + self.dims[1], start_time:start_time + self.episode_limit+1]

        else: # either the first episode or fixing the tranquility
            start_lat = 0
            start_long = 0
            start_time = 0
            if hasattr(self, 'dims'):
                self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                      start_long:start_long + self.dims[1], start_time:start_time + self.episode_limit+1]
            else:
                self.intensity_data = self.whole_intensity_data

        self.wave_init_info = [start_lat, start_long, start_time]        
    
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
        
    def get_routing_location(self, routing_id):
        return self.routing_loc[routing_id].tolist()
    
    def get_logis_location(self, logis_id):
        return self.logis_loc[logis_id].tolist()
    
    def get_routing_fuel(self, routing_id):
        return self.fuel_left[routing_id]
    
    # not supproted function
    def get_logis_fuel(self, logis_id):
        return -1
    
    def get_routing_goal(self, routing_id):
        goal_id = self.agentwise_dest_id[routing_id]
        return self.dest_pos[goal_id]
    
    def get_empty_fuel_list(self):
        empty_fuel_list = []
        for agent_id in range(len(self.fuel_left)):
            if self.fuel_left[agent_id] == 0:
                empty_fuel_list.append(agent_id)
    
        return empty_fuel_list

    def step(self, actions):
        """
        The agents take a step in the environment.
        Parameters
        ----------
        action : list/ndarray of length m, containing the indexes of what lever each 'm' chosen agents pulled.
        Returns
        -------
        obs, reward, episode_over, info : tuple
            obs (object) :
            reward (float) : Ratio of Number of discrete levers pulled to total number of levers.
            episode_over (bool) : Will be true as episode length is 1
            info (dict) : diagnostic information useful for debugging.
        """
        self.prev_empty_fuel_list = self.get_empty_fuel_list()
        
         # render initial frame of epsidoe 
        if self.render_save and self._episode_steps == 0:
            render(self.log_dir, self.episode_num -1, self.routing_loc, self.logis_loc, self.fuel_left, self.dest_pos,
                   self.intensity, self._episode_steps, self.dim, 0, 0, save=self.render_save, rank=self.rank)        


        assert self.current_step <= self.episode_limit
        self.current_step += 1
        self.intensity_update()

        if self.episode_over:
            raise RuntimeError("Episode is done")
            # print("Episode is done")
            # return self.obs, [-100], self.episode_over, {'routing_locs':self.routing_loc,'logis_locs':self.logis_loc, 'fuel_left':self.fuel_left, 'current_step':self.current_step, 'intensity':self.intensity}
        # action = np.array(action).squeeze()
        # action = np.atleast_1d(action)
        #print('action in step in ocean_env', action)
        action = actions
        action = np.atleast_1d(action)
        infos = [{} for i in range(self.n_total)]  # info per num. of routing agents
        # Dones -- take care of only routing agents
        dones = np.zeros((self.n_total), dtype=bool)
        # dones[self.nrouting:] = True
        bad_transition = False
        for i, a in enumerate(action):
            #print('step i, a: ', i, a)
            self._take_action(i, a)
        self._episode_steps += 1
        self.total_steps += 1
        assert np.all(action <= self.naction), "Actions should be in the range [0,naction)."


        #self.episode_over = False
        if self.tensor_obs:
            self.obs = self._get_tensor_obs()
        else:
            self.obs = self._get_obs()
        # self.obs = self._get_obs()
        # self.obs_history = self._get_obs()
        self.state = self.get_state()

        if self._episode_steps >= self.episode_limit:
            self.episode_over = True
            self.battles_game += 1
            self.timeouts += 1
            bad_transition = True
        reward, gr, others = self._get_reward()


        for i in range(self.n_total):
            infos[i] = {"battles_won": self.battles_won,
                        "battles_game": self.battles_game,
                        "battles_draw": self.timeouts,
                        "bad_transition": bad_transition,
                        "won": self.battle_won,
                        "episode_steps": self._episode_steps,
                        "locs": np.vstack([self.routing_loc, self.logis_loc]),
                        "dest": self.dest_pos,
                        "dest_id": self.agentwise_dest_id,
                        "fuel_left": self.fuel_left
                        }

            if self.episode_over:
                dones[i] = True

        # return self.obs, reward, self.episode_over, debug
        # return self.obs, self.state, reward, dones, infos, self.get_avail_actions()
       
        if self.args.reward_structure == 'sparse':
            self.cumulative_rewards += gr
            if self.render_save:
                render(self.log_dir, self.episode_num -1, self.routing_loc, self.logis_loc, self.fuel_left, self.dest_pos,
                       self.intensity, self._episode_steps, self.dim, self.cumulative_rewards, gr, others, save=self.render_save, rank=self.rank)        
    
            return self.obs, self.state, self.get_avail_actions(), gr, self.episode_over, self.win_game, reward
        
        elif self.args.reward_structure == 'frequent':
            self.cumulative_rewards += np.sum(reward)
            if self.render_save:
                render(self.log_dir, self.episode_num -1, self.routing_loc, self.logis_loc, self.fuel_left, self.dest_pos,
                       self.intensity, self._episode_steps, self.dim, self.cumulative_rewards, reward, others, save=self.render_save, rank=self.rank)        
    
            return self.obs, self.state, self.get_avail_actions(), np.sum(reward), self.episode_over, self.win_game, reward

    def reset(self):
        """
        Reset the state of the environment and returns an initial observation.
        Returns
        -------
        observation (object): the initial observation of the space.
        """
        self.win_game = False
        self.fuel_left_failure = False
        
        self.episode_num += 1
        self.cumulative_rewards = 0
        self.current_epoch_rate = -1
        # Reset the fuel consumed
        if not self.limited_refuel:
            self.fuel_left = np.array([self.max_fuel] * self.nrouting)
        else: #self.limited_refuel
            self.fuel_left = np.array([self.max_fuel] * (self.nrouting+self.nlogis))
            self.fuel_left[self.nrouting:] = self.max_fuel_logis

        # Reset the reward
        # self.ep_return = 0

        self.pick_intensity_data()
        self.current_step = 0
        self.intensity_update()

        self.episode_over = False
        self.success = False
        self.reached_dest = np.zeros(self.nrouting)
        self._episode_steps = 0
        self.battle_won = False


        # destination position update
        if self.seed_on_env:
            self.dest_pos = [[self.rng.integers(self.num_block_y), self.num_block_x - 1] for _ in range(self.num_dest)] 
            self.agentwise_dest_id = self.rng.integers(self.num_dest, size=self.nrouting)
        else:    
            self.dest_pos = [[np.random.randint(self.num_block_y), self.num_block_x - 1] for _ in range(self.num_dest)]
            self.agentwise_dest_id = np.random.randint(self.num_dest, size=self.nrouting)
        self.dest_pos_encode = [x[0] * self.dims[0] + x[1] for x in self.dest_pos]    


        # Initial location of routing and logistics agents
        locs = self._get_coordinates()
        self.routing_loc, self.logis_loc = locs[:self.nrouting], locs[self.nrouting:]
        self._set_grid()

        # set expert state dim
        side_length = 2*self.vision+1
        grid_area = side_length**2

        # First value miht be time feature
        if self.args.include_time_feature:
            self.expert_state_dim = 1 + 1 + 1 + 1 + 2 + 2 * grid_area
        else:
            self.expert_state_dim = 1 + 1 + 1 + 2 + 2 * grid_area    

        # stat - like success ratio
        self.stat = dict()

        # # Observation will be nrouting * vision * vision ndarray
        # # self.obs = self._get_obs()
        # #
        # #
        # # return self.obs
        # self.obs_history = self._get_obs()
        #
        # return self.obs_history

        # Observation will be nrouting * vision * vision ndarray ## WHY???
        if self.tensor_obs:
            self.obs = self._get_tensor_obs()
        else:
            self.obs = self._get_obs()
        # return self.obs
        self.state = self.get_state()
        
        return self.obs, self.state, self.get_avail_actions()
    
    def reset_with_initiation_prior(self, info):
        """
        Reset the state of the environment and returns an initial observation.
        Returns
        -------
        observation (object): the initial observation of the space.
        """
        self.win_game = False
        self.fuel_left_failure = False
        
        self.episode_num += 1 # might be not important
        self.cumulative_rewards = 0 # might be not important
        self.current_epoch_rate = -1 # might be not important

        # Reset the fuel consumed
        if not self.limited_refuel:
            self.fuel_left = np.array([self.max_fuel] * self.nrouting)
        else: #self.limited_refuel
            self.fuel_left = np.array([self.max_fuel] * (self.nrouting+self.nlogis))
            self.fuel_left[self.nrouting:] = self.max_fuel_logis

        # Reset the reward
        # self.ep_return = 0
            
        # pick up wave info
        start_lat, start_long, start_time = info['Wave_init_info'].copy()
        self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                                        start_long:start_long + self.dims[1], start_time:start_time + (self.episode_limit+1)]
        self.wave_init_info = [start_lat, start_long, start_time]   
        
        self.current_step = 0
        self.intensity_update()

        self.episode_over = False
        self.success = False
        self.reached_dest = np.zeros(self.nrouting)
        self._episode_steps = 0
        self.battle_won = False

        # destination position update
        self.dest_pos = info['Dest_pos'].copy()
        self.agentwise_dest_id = info['Agentwise_dest_id'].copy()
        self.dest_pos_encode = [x[0] * self.dims[0] + x[1] for x in self.dest_pos]    


        # Initial location of routing and logistics agents
        self.routing_loc = np.array(info['Routing_Locs'].copy())
        self.logis_loc = np.array(info['Logistic_Locs'].copy())
        self._set_grid()

        # set expert state dim
        side_length = 2*self.vision+1
        grid_area = side_length**2

        # First value miht be time feature
        if self.args.include_time_feature:
            self.expert_state_dim = 1 + 1 + 1 + 1 + 2 + 2 * grid_area
        else:
            self.expert_state_dim = 1 + 1 + 1 + 2 + 2 * grid_area    

        # stat - like success ratio
        self.stat = dict()

        # # Observation will be nrouting * vision * vision ndarray
        # # self.obs = self._get_obs()
        # #
        # #
        # # return self.obs
        # self.obs_history = self._get_obs()
        #
        # return self.obs_history

        # Observation will be nrouting * vision * vision ndarray ## WHY???
        if self.tensor_obs:
            self.obs = self._get_tensor_obs()
        else:
            self.obs = self._get_obs()
        # return self.obs
        self.state = self.get_state()
        
        return self.obs, self.state, self.get_avail_actions()
    
    def take_env_info(self, info):
        self.win_game = False
        self.fuel_left_failure = False
        
        self.cumulative_rewards = 0
        self.current_epoch_rate = -1
        # Reset the fuel consumed
        self.fuel_left = np.array(info['Routing_fuel'])
            
        # pick up wave info
        start_lat, start_long, start_time = info['Wave_init_info'].copy()
        self.intensity_data = self.whole_intensity_data[start_lat:start_lat + self.dims[0],
                                                        start_long:start_long + self.dims[1], start_time:start_time + (self.episode_limit+1)]
        self.wave_init_info = [start_lat, start_long, start_time]   
        
        self.current_step = info['Current_steps']
        self.intensity_update()

        self.episode_over = False
        self.success = False
        # self.reached_dest = np.zeros(self.nrouting)
        self._episode_steps = self.current_step
        self.battle_won = False

        # destination position update
        self.dest_pos = info['Dest_pos'].copy()
        self.agentwise_dest_id = info['Agentwise_dest_id'].copy()
        self.dest_pos_encode = [x[0] * self.dims[0] + x[1] for x in self.dest_pos]    

        # Initial location of routing and logistics agents
        self.routing_loc = np.array(info['Routing_locs'].copy())
        self.logis_loc = np.array(info['Logis_locs'].copy())
        self._set_grid()

        # set whether there are routing agents reach the destination.
        self.reached_dest = np.zeros(self.nrouting)
        for j in range(self.nrouting):
            if np.all(self.routing_loc[j] == self.dest_pos[self.agentwise_dest_id[j]]):
                if self.reached_dest[j] != 1:
                    self.reached_dest[j] = 1

        # set expert state dim
        side_length = 2*self.vision+1
        grid_area = side_length**2

        # First value miht be time feature
        if self.args.include_time_feature:
            self.expert_state_dim = 1 + 1 + 1 + 1 + 2 + 2 * grid_area
        else:
            self.expert_state_dim = 1 + 1 + 1 + 2 + 2 * grid_area    

        # stat - like success ratio
        self.stat = dict()

        # # Observation will be nrouting * vision * vision ndarray
        # # self.obs = self._get_obs()
        # #
        # #
        # # return self.obs
        # self.obs_history = self._get_obs()
        #
        # return self.obs_history

        # Observation will be nrouting * vision * vision ndarray ## WHY???
        if self.tensor_obs:
            self.obs = self._get_tensor_obs()
        else:
            self.obs = self._get_obs()
        # return self.obs
        self.state = self.get_state()
        
        return self.obs, self.state, self.get_avail_actions()
    
    def convert_to_expert_env_info(self):
        info = dict(
            Routing_locs = [],
            Logis_locs = [],
            Routing_fuel = [],
            Logis_fuel = [],
            Routing_goal = [],
            Current_steps = self.current_step,
            Wave_init_info = self.wave_init_info,
            Dest_pos = self.dest_pos,
            Agentwise_dest_id = self.agentwise_dest_id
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

        if self.args.reward_structure == "sparse" and not 'het' in self.args.teacher_env:       
            state = self.preprocess_expert_state_sparse(info)
        elif self.args.reward_structure == "frequent" and 'het' in self.args.teacher_env:
            state = self.preprocess_expert_state_frequent_het(info)


        return state, info, self.current_step

    def preprocess_expert_state_sparse(self, info):
        locs_routing = np.array(info['Routing_locs'])
        locs_logistic = np.array(info['Logis_locs'])
        routing_num = len(locs_routing)
        target_num = len(locs_logistic) + 1 # "1" means goal 
        fuel_left = np.array(info['Routing_fuel'])
        # fuel_logis = np.array(info['Logis_fuel'])
        dest_pos = np.array(info['Routing_goal'])
        current_step = [info['Current_steps']]
    
        state_dim = self.expert_state_dim
        feature_dim = target_num * state_dim
                
        state = np.zeros((routing_num, feature_dim))
        padded_intensity = np.pad(self.intensity, self.vision, constant_values=-1)
        for routing_i in range(routing_num):
            # target_info
            target_info = []
            for target_j in range(target_num):
                # index of agent and target
                index = [routing_i / routing_num, target_j / target_num]
                # fule level of agent i
                fuel_level = [fuel_left[routing_i] / self.max_fuel]
                # Manhattan distance between i and j with respect to delta y, delta x
                # tranquality info of i, tranquality info of j
                if target_j != target_num - 1:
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
            state[routing_i] = target_info    
        state = state.reshape((routing_num, target_num, state_dim))
            
        return state
    
    def preprocess_expert_state_frequent_het(self, info):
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
    
        state_dim = self.expert_state_dim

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

    def curr_epoch_update(self, epoch_rate):
        self.current_epoch_rate = epoch_rate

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

    def _get_coordinates(self):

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
        # this is the coordinates in the world of each predator, capture and prey agents;
        state = np.vstack((self.routing_loc, self.logis_loc, self.dest_pos))

        state = np.reshape(state, (-1))  # flatten
        state = np.concatenate([state, self.fuel_left])

        state = np.append(state, self._episode_steps / self.episode_limit)
        self.state = []
        for i in range(self.n_total):
            self.state.append(state)
        return self.state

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

        for j, p in enumerate(self.routing_loc):
            sub_obs = copy.deepcopy(self.feature_map)


            # self.vision is always larger than 0
            y_start = p[0]  # + 1 - self.vision
            y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
            x_start = p[1]  # + 1 - self.vision
            x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1
            padded_feature_map_0 = np.pad(true_feature_map[:, :, 0], self.vision, constant_values=-1)
            padded_feature_map_1 = np.pad(true_feature_map[:, :, 1], self.vision, constant_values=-1)
            padded_feature_map_2 = np.pad(true_feature_map[:, :, 2], self.vision, constant_values=-1)
            padded_feature_map_3 = np.pad(true_feature_map[:, :, 3], self.vision, constant_values=-1)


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
            padded_feature_map_0 = np.pad(true_feature_map[:, :, 0], self.vision, constant_values=-1)
            padded_feature_map_1 = np.pad(true_feature_map[:, :, 1], self.vision, constant_values=-1)
            padded_feature_map_2 = np.pad(true_feature_map[:, :, 2], self.vision, constant_values=-1)
            padded_feature_map_3 = np.pad(true_feature_map[:, :, 3], self.vision, constant_values=-1)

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

    def _take_action(self, idx, act):
        # routing agents action
        if idx >= self.nrouting:
            # fixed logistics agents
            if not self.moving_logis:
                return
            # moving logistics agents
            else:
                #raise NotImplementedError
                # STAY action
                #print(idx, self.nrouting)
                #print('idx, act: ', idx, act)
                #print('logis loc: ', self.logis_loc[idx - self.nrouting])
                if act == 4:
                    return
                # UP
                if act == 0 and self.grid[max(0,
                                              self.logis_loc[idx - self.nrouting][0] + self.vision - 1),
                                          self.logis_loc[idx - self.nrouting][1] + self.vision] != self.OUTSIDE_CLASS:
                    self.logis_loc[idx - self.nrouting][0] = max(0, self.logis_loc[idx - self.nrouting][0] - 1)

                # RIGHT
                elif act == 1 and self.grid[self.logis_loc[idx - self.nrouting][0] + self.vision,
                                            min(self.dims[1] - 1,
                                                self.logis_loc[idx - self.nrouting][1] + self.vision + 1)] != self.OUTSIDE_CLASS:
                    self.logis_loc[idx - self.nrouting][1] = min(self.dims[1] - 1,
                                                   self.logis_loc[idx - self.nrouting][1] + 1)

                # DOWN
                elif act == 2 and self.grid[min(self.dims[0] - 1,
                                                self.logis_loc[idx - self.nrouting][0] + self.vision + 1),
                                            self.logis_loc[idx - self.nrouting][1] + self.vision] != self.OUTSIDE_CLASS:
                    self.logis_loc[idx - self.nrouting][0] = min(self.dims[0] - 1,
                                                   self.logis_loc[idx - self.nrouting][0] + 1)

                # LEFT
                elif act == 3 and self.grid[self.logis_loc[idx - self.nrouting][0] + self.vision,
                                            max(0,
                                                self.logis_loc[idx - self.nrouting][1] + self.vision - 1)] != self.OUTSIDE_CLASS:
                    self.logis_loc[idx - self.nrouting][1] = max(0, self.logis_loc[idx - self.nrouting][1] - 1)
                #print('logis loc: ', self.logis_loc[idx - self.nrouting])
        else:
            if self.reached_dest[idx] == 1:
                return

            # print('idx, act: ', idx, act)
            # print('routing loc: ', self.routing_loc[idx])
            # STAY action
            if act==4:
                return
            
            if self.fuel_left[idx] == 0:
                return

            # UP
            if act==0 and self.grid[max(0,
                                    self.routing_loc[idx][0] + self.vision - 1),
                                    self.routing_loc[idx][1] + self.vision] != self.OUTSIDE_CLASS:
                self.routing_loc[idx][0] = max(0, self.routing_loc[idx][0]-1)
                self.fuel_left[idx] -= 1

            # RIGHT
            elif act==1 and self.grid[self.routing_loc[idx][0] + self.vision,
                                    min(self.dims[1] -1,
                                        self.routing_loc[idx][1] + self.vision + 1)] != self.OUTSIDE_CLASS:
                self.routing_loc[idx][1] = min(self.dims[1]-1,
                                                self.routing_loc[idx][1]+1)
                self.fuel_left[idx] -= 1

            # DOWN
            elif act==2 and self.grid[min(self.dims[0]-1,
                                        self.routing_loc[idx][0] + self.vision + 1),
                                        self.routing_loc[idx][1] + self.vision] != self.OUTSIDE_CLASS:
                self.routing_loc[idx][0] = min(self.dims[0]-1,
                                                self.routing_loc[idx][0]+1)
                self.fuel_left[idx] -= 1

            # LEFT
            elif act==3 and self.grid[self.routing_loc[idx][0] + self.vision,
                                        max(0,
                                        self.routing_loc[idx][1] + self.vision - 1)] != self.OUTSIDE_CLASS:
                self.routing_loc[idx][1] = max(0, self.routing_loc[idx][1]-1)
                self.fuel_left[idx] -= 1
            # print('routing loc: ', self.routing_loc[idx])

    def get_taxi_distance(self, pos_x, pos_y):
        return abs(pos_x[0] - pos_y[0]) + abs(pos_x[1] - pos_y[1])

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


    def _get_reward(self):  # TODO: is reward function good enough? ### NEW REWARD STRUCTURE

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

        if self.mode == 'cooperative':
            # agents on destination are rewarded every time an agent is arriving
            reward[on_dest] = 0.1 * nb_just_arrived
            # reward[on_dest] = 2.5 * nb_just_arrived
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
            # if self.fuel_left[idx_r] == 0:
            #     reward[:] = -10.0
            #     self.episode_over = True
            #     # print('episode_over is True due to running out of fuel from %d-th agent' % idx_r)
            #     break

            for idx_l, q in enumerate(self.logis_loc):
                if p[0] == q[0] and p[1] == q[1]:
                    # If connected, logistic agent refuel the routing agent according to its intensity
                    logis_loc_connected[idx_l].append(idx_r)
                    # # Routing agents get reward # Not yet confirmed
                    # reward[idx_r] = self.CONNECT_REWARD
                    # Logistic agents get reward
                    # if self.moving_logis and ((not self.limited_refuel) or (self.fuel_left[self.nrouting + idx_l] > 0)):
                    #     logis_intensity = self.intensity[p[0], p[1]]
                    #     reward[self.nrouting + idx_l] = self.CONNECT_REWARD * logis_intensity
            # if self.reached_dest[idx_r] == 0:
            # self.fuel_left[idx_r] -= 1  # Each time, routing agents not at the dest consume fuel by the amount of 1

        prev_fuel_left = self.fuel_left.copy()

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
                elif self.dim == 40:  # (0,4,7,10) for each intensity level
                    logis_index = int(logis_intensity * 3)
                    refuel_levels_per_intensity = [0, 7, 14, 20]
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
        
        post_fuel_left = self.fuel_left.copy()
        fueled_amount = post_fuel_left - prev_fuel_left

        assert min(self.fuel_left) >= 0
        
        for idx_l, q in enumerate(self.logis_loc):
            if len(logis_loc_connected[idx_l]) > 0:
                # If connected, logistic agent refuel the routing agent according to its intensity
                logis_intensity = self.intensity[q[0], q[1]]
                connected_routing = logis_loc_connected[idx_l]
                for idx_r in connected_routing:
                    if fueled_amount[idx_r] > 0:
                        reward[self.nrouting + idx_l] = self.CONNECT_REWARD * logis_intensity
        
        post_empty_fuel_list = self.get_empty_fuel_list()
        just_empty_fuel_list = [ele for ele in post_empty_fuel_list if ele not in self.prev_empty_fuel_list]
        if len(just_empty_fuel_list) > 0:
            for empty_agent in just_empty_fuel_list:
                if self.reached_dest[empty_agent] == 0:
                    reward[:] = -10.0
                    self.fuel_left_failure = True
                    if self.out_of_fuel_end:
                        self.episode_over = True
                    self.win_game = False
                    break
        
        if np.all(self.reached_dest == 1) and ((self.mode == 'mixed') or (self.mode == 'cooperative')):
            if (self.fuel_left_failure == False):
                # self.success = True
                self.battles_won += 1
                self.battles_game += 1
                self.episode_over = True
                self.battle_won = True
                self.win_game = True
            else:
                self.battles_game += 1
                self.episode_over = True
                self.win_game = False
                    
            
        # Success ratio
        if self.mode != 'competitive':
            if nb_routing_on_dest == self.nrouting:
                if (self.fuel_left_failure == False): 
                    self.stat['success'] = 1
                # self.episode_over = True
                # print('episode_over is True due to success!')
                else:
                    self.stat['success'] = 0
            else:
                self.stat['success'] = 0                     

        # return reward
        # remove
        gr_empty_fuel = 0
        gr_arrived_dest = 0                
        post_empty_fuel_list = self.get_empty_fuel_list() 
        just_empty_fuel_list = [ele for ele in post_empty_fuel_list if ele not in self.prev_empty_fuel_list]
        # empty fuel penalty
        if len(just_empty_fuel_list) > 0:
            for empty_agent in just_empty_fuel_list:
                if self.reached_dest[empty_agent] == 0:
                    gr_empty_fuel -= 5
                elif self.reached_dest[empty_agent] == 1:
                    gr_empty_fuel += 0
        # non-arrival penalty
        if self._episode_steps == self.episode_limit:
            if not np.all(self.reached_dest == 1):
                gr_arrived_dest = -10
        # arrival reward
        if np.all(self.reached_dest == 1):
            # self.episode_over = True (already declared before)
            gr_arrived_dest = 10

        gr = np.sum([gr_arrived_dest, gr_empty_fuel])
        
        others = dict(
            arrived_dest_reward = gr_arrived_dest,
            empty_fuel_reward = gr_empty_fuel
        )     
        
        return reward, gr, others

    def _get_scheduling_tensor_obs(self):
        ### TODOs: encode agent id
        """
        Notes: axis is initialized from the top corner. For example, (1,0) (one down, 0 right) refers to
        array([[0., 0., 0., 0., 0.],
               [1., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.]])
        """
        # this code is based on the assumption that self.vision = 1
        assert self.vision == 1
        ### in the above, self.true_feature_map = np.zeros((self.dim, self.dim, 4 + self.nfriendly_P + self.nfriendly_A))
        true_feature_map = self.true_feature_scheduling_map.copy()
        ### TODOs: Must confirm it later, specifically the dest_pos should be encoded differently in routing and logis, but it seems like only sub_obs[0] is used??
        # for i in ['routing', 'logistics', 'dest', 'pairing', 'self']: # previous version
        for i in ['routing', 'logistics', 'self_fuel', 'pairing', 'self']: # current version
            if i == 'routing':
                for j, p in enumerate(self.routing_loc):
                    true_feature_map[p[0], p[1], 0] += 1#j+1 # encode agent id ## TODOs: overlapping -- it will be weird, should we change it to 1? # j+1 for previous version, 1 for current version
            elif i == 'logistics':
                for j, p in enumerate(self.logis_loc):
                    true_feature_map[p[0], p[1], 1] += 1#j+self.nrouting+1 # encode agent id ## TODOs: overlapping -- it will be weird, should we change it to 1? # j+self.nrouting+1 for previous version, 1 for current version
            # elif i == 'dest':
            #     for p in self.dest_pos:
            #         true_feature_map[p[0], p[1], 2] = 1 # Destination is encoded in 'self'
            elif i == 'self_fuel':
                pass # later fuel level will be recorded
            elif i == 'pairing':
                pass # the pairing info will be encoded in true_feature_map[:, :, 3] outside of the environment -- in runner
            elif i == 'self':
                all_locs = np.vstack([self.routing_loc, self.logis_loc])
                for j, p in enumerate(all_locs):
                    # if (self.limited_refuel) or (j < self.nrouting):
                    #     true_feature_map[p[0], p[1], 5 + j] = self.fuel_left[j]
                    # elif (not self.limited_refuel) and (j >= self.nrouting): # comment for previous version
                    #     true_feature_map[p[0], p[1], 5 + j] = self.dim * self.dim # to denote this logis agent has enough fuel
                    true_feature_map[p[0], p[1], 5 + j] = j+1 # agent id # comment for previous version
                    if j < self.nfriendly_P: # routing
                        agent_dest = self.dest_pos[self.agentwise_dest_id[j]]
                        true_feature_map[agent_dest[0], agent_dest[1], 5 + j] = -1 # to encode its dest_pos
                    else: # j >= self.nfriendly_P, logis
                        for k in self.dest_pos:
                            true_feature_map[k[0], k[1], 5 + j] = -1 # logis knows all dest

        true_feature_map[:, :, 4] = self.intensity[:, :] # it encodes tranquility map

        obs = []
        agent_counter = 0

        for j, p in enumerate(self.routing_loc):

            sub_obs = copy.deepcopy(self.scheduling_feature_map)


            # self.vision is always larger than 0
            y_start = p[0]  # + 1 - self.vision
            y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
            x_start = p[1]  # + 1 - self.vision
            x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1
            padded_feature_map_0 = np.pad(true_feature_map[:, :, 0], self.vision, constant_values=-1)
            padded_feature_map_1 = np.pad(true_feature_map[:, :, 1], self.vision, constant_values=-1)
            padded_feature_map_2 = np.pad(true_feature_map[:, :, 2], self.vision, constant_values=-1)
            padded_feature_map_3 = np.pad(true_feature_map[:, :, 3], self.vision, constant_values=-1)
            padded_feature_map_4 = np.pad(true_feature_map[:, :, 4], self.vision, constant_values=-1)


            sub_obs[0][0] = padded_feature_map_0[y_start:y_end, x_start:x_end]
            sub_obs[0][1] = padded_feature_map_1[y_start:y_end, x_start:x_end]
            sub_obs[0][2] = padded_feature_map_2[y_start:y_end, x_start:x_end]
            sub_obs[0][3] = padded_feature_map_3[y_start:y_end, x_start:x_end]
            sub_obs[0][4] = padded_feature_map_4[y_start:y_end, x_start:x_end]
            sub_obs[1] = true_feature_map[:, :, 5 + agent_counter]

            # Record fuel level # comment for previous version
            sub_obs[0][2][self.vision, self.vision] = self.fuel_left[j]

            agent_counter += 1
            obs.append(sub_obs)

        for p in self.logis_loc:

            sub_obs = copy.deepcopy(self.scheduling_feature_map)
            # self.vision is always larger than 0
            y_start = p[0]  # + 1 - self.vision
            y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
            x_start = p[1]  # + 1 - self.vision
            x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1
            padded_feature_map_0 = np.pad(true_feature_map[:, :, 0], self.vision, constant_values=-1)
            padded_feature_map_1 = np.pad(true_feature_map[:, :, 1], self.vision, constant_values=-1)
            padded_feature_map_2 = np.pad(true_feature_map[:, :, 2], self.vision, constant_values=-1)
            padded_feature_map_3 = np.pad(true_feature_map[:, :, 3], self.vision, constant_values=-1)
            padded_feature_map_4 = np.pad(true_feature_map[:, :, 4], self.vision, constant_values=-1)

            sub_obs[0][0] = padded_feature_map_0[y_start:y_end, x_start:x_end]
            sub_obs[0][1] = padded_feature_map_1[y_start:y_end, x_start:x_end]
            sub_obs[0][2] = padded_feature_map_2[y_start:y_end, x_start:x_end]
            sub_obs[0][3] = padded_feature_map_3[y_start:y_end, x_start:x_end]
            sub_obs[0][4] = padded_feature_map_4[y_start:y_end, x_start:x_end]
            sub_obs[1] = true_feature_map[:, :, 5 + agent_counter]

            # Record fuel level # comment for previous version
            if self.limited_refuel:
                sub_obs[0][2][self.vision, self.vision] = self.fuel_left[j+self.nrouting]
            else:
                sub_obs[0][2][self.vision, self.vision] = self.dim * self.dim  # to denote this logis agent has enough fuel

            agent_counter += 1
            obs.append(sub_obs)

        obs = np.stack(obs)

        return obs
