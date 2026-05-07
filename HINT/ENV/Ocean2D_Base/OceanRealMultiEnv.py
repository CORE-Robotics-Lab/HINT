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
import random
from ENV.waves import WaveData
from gym.spaces import Discrete
import copy

from ENV.Ocean2D_Het.render import render
from HiTMAC.utils import goal_id_filter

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
        self.rank = rank # indicator or cpu thread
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

        self.n_total = self.nrouting
        if self.enemy_comm:
            self.n_total += self.nlogis

        self._episode_steps = 0
        self.battles_won = 0
        self.battles_game = 0
        self.timeouts = 0
        self.total_steps = 0
        self.keep = 1
        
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
        
        # define action space for executor
        self.action_space_P = [Discrete(self.naction) for i in range(self.nrouting)]
        self.action_space_A = [Discrete(self.naction) for i in range(self.nlogis)]
        self.action_space = [self.action_space_P, self.action_space_A]
        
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
        self.goals4routing = np.zeros([self.nrouting, self.num_routing_target]) 
            
        # define logis info, goal map (basically -1 means that logistic agent does not use fuel info)
        self.logis = dict()
        for i in range(self.nlogis):
            self.logis[i] = dict(
                location=[0, 0],
                fuel= self.max_fuel_logis
            )
     
        self.goals4logis = np.zeros([self.nlogis, self.num_logis_target]) # the traget of logistic agents are routing agents to be refueled.

        self.curriculum_flag = False    
        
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

    def step(self, actions_base):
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
        
        actions_base_P, actions_base_A = actions_base
        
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
                   self.intensity, self.current_step, self.dim, save=self.render_save, rank=self.rank)

        lr, routing_info, logis_info, done = self.simulate(self.goals4routing, self.goals4logis, 
                                                           actions_base_P, actions_base_A,
                                                           routing_info, logis_info)
        self.count_steps += 1
        
        if self.dim ==5 or self.dim == 10:
            reset_freq = 10
        else:
            reset_freq = 10
        
        if self.count_steps % reset_freq == 0:
            # reset goal mapping for agents
            self.reset_goalmap()
            # Reset the fuel consumed
            self.random_reset_fuel()
            # wave intensity update
            self.pick_intensity_data()
            self.intensity_update()

            # destination position update
            if self.seed_on_env:
                self.dest_pos = [[self.rng.integers(self.num_block_y), self.num_block_x - 1] for _ in range(self.num_dest)] 
                self.agentwise_dest_id = self.rng.integers(self.num_dest, size=self.nrouting)
            else:    
                self.dest_pos = [[np.random.randint(self.num_block_y), self.num_block_x - 1] for _ in range(self.num_dest)]
                self.agentwise_dest_id = np.random.randint(self.num_dest, size=self.nrouting)

            self.set_destination_index()

            # Initial location of routing and logistics agents
            locs = self.get_random_coordinates().tolist()
            routing_loc, logis_loc = locs[:self.nrouting], locs[self.nrouting:]

            for routing_id, loc in enumerate(routing_loc):
                self.set_routing_location(routing_id, loc)
            for logis_id, loc in enumerate(logis_loc):
                self.set_logis_location(logis_id, loc)

            self.set_initial_dest_distance()

            init_distances = [self.get_init_dest_distance(routing_id) for routing_id in range(self.nrouting)]
            self.minimum_makespan = max(init_distances)
        
        else:
            # update routing and logistic agents info
            for routing_id in range(self.nrouting):
                self.set_routing_location(routing_id, routing_info[routing_id][0])
                self.set_routing_fuel(routing_id, routing_info[routing_id][1])    
            for logis_id in range(self.nlogis):
                self.set_logis_location(logis_id, logis_info[logis_id][0])
        


        # update global reward and done condtion
        info['Local_reward_multi'] = lr
        
        if done:
            info['Done'] = True  
            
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
        
        state = self.preprocess_state(info)  
        reward = info['Local_reward_multi']
        info['Current_steps'] = self.current_step
        info['Minimum_makespan'] = self.minimum_makespan

        bc_info = None # place holder  
        return state, reward, info['Done'], info, bc_info
    
    def reset_goalmap(self):
        for routing_id in range(self.nrouting):
            self.goals4routing[routing_id] = np.random.randint(0, 2, size=self.num_routing_target)

        for logis_id in range(self.nlogis):
            self.goals4logis[logis_id] = np.random.randint(0, 2, size=self.num_logis_target)
        
    def get_baseline_best_actions(self, agent_loc, agent_fuel, target_pos_list, goals, agent_id, agent_type):
        # Action: 0 (up), 1 (right), 2 (down), 3 (left), 4 (stay)
        # if agent_type == "routing":
        #     if agent_fuel == 0 or self.reached_dest[agent_id]:
        #         action = 4
        #         return action
        
        goal_ids = goal_id_filter(goals)
        
        if len(goal_ids) != 0: 
            actions = self.get_heuristic_best_actions(agent_loc, target_pos_list[goal_ids], agent_type, agent_fuel, agent_id)
        else:
            actions = [4]
    
        return actions

    def simulate(self, GoalMap_Routing, GoalMap_Logis, actions_P, actions_A, routing_info, logis_info):
        done = False

        self.current_step += 1
        self.intensity_update()
        
        # update target position list of logistic agent
        target_pos_list_logis = self.get_logis_targets_pose(routing_info)

        routing_follow_rule = np.zeros(self.nrouting)
        logis_follow_rule = np.zeros(self.nlogis)

        just_arrived_dest = []

        # routing agent move
        for routing_id in range(self.nrouting):
            # if self.reached_dest[routing_id] == 1:
            #     continue

            r_loc, r_fuel, r_goal = routing_info[routing_id]
            target_pos_list_routing = self.get_routing_targets_pose(logis_info, r_goal)
            best_actions = self.get_baseline_best_actions(r_loc, r_fuel, target_pos_list_routing, GoalMap_Routing[routing_id], routing_id, "routing")
            action = actions_P[routing_id]

            if action in best_actions:
                routing_follow_rule[routing_id] = 1

            routing_info[routing_id][0] = list(self.move(r_loc, action))
            
            #fuel update
            if action != 4:
                routing_info[routing_id][1] -= 1

            #check reaching out destination (update self.reached_dest and just_arrived_dest)
            just_arrived_dest = self.check_destination(routing_info, just_arrived_dest)     
            
        # logistic agent move
        for logis_id in range(self.nlogis):
            l_loc, l_fuel = logis_info[logis_id]
            best_actions = self.get_baseline_best_actions(l_loc, l_fuel, target_pos_list_logis, GoalMap_Logis[logis_id], logis_id, "logistic")
            action = actions_A[logis_id]

            if action in best_actions:
                logis_follow_rule[logis_id] = 1

            logis_info[logis_id][0] = list(self.move(l_loc, action))

        # refuel routing agents
        routing_info, _, _, _ = self.refuel_routing(routing_info, logis_info)
        
        # get reward
        lr = self.get_multi_reward(routing_follow_rule, logis_follow_rule)
        
        # render
        if self.render_save:
            render(self.episode_num -1, routing_info, logis_info, self.goals4routing, self.goals4logis, 
                   self.intensity, self.current_step, self.dim, save=self.render_save, rank=self.rank)
            
        if self.current_step == self.episode_limit:
            done = True
    
        return lr, routing_info, logis_info, done

    def reset(self):
        self.episode_num += 1
        self.cumulative_rewards = 0

        # reset goal mapping for agents
        self.reset_goalmap()
                
        # Reset the fuel consumed
        self.random_reset_fuel()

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
        locs = self.get_random_coordinates().tolist()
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
        return state, info
        
    
    # Reset the fuel consumed
    def random_reset_fuel(self):
        if not self.limited_refuel:
            for routing_id in range(self.nrouting):
                random_fuel = np.random.randint(0, self.max_fuel + 1)
                self.set_routing_fuel(routing_id, random_fuel)
                
        else: #self.limited_refuel
            for routing_id in range(self.nrouting):
                random_fuel = np.random.randint(0, self.max_fuel + 1)
                self.set_routing_fuel(routing_id, self.max_fuel)
            for logis_id in range(self.nlogis):
                self.set_logis_fuel(logis_id, self.max_fuel_logis) 
    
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
            target_isSelected_list = self.goals4routing[routing_i]
            # target_info
            target_info = []
            for target_j in range(routing_target_num):
                if target_isSelected_list[target_j] == 0:
                    continue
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
            target_info = target_info + [0] * (feature_dim_routing - len(target_info))    
            state_routing[routing_i] = target_info    
        state_routing = state_routing.reshape((routing_num, routing_target_num, state_dim))

        # logistic observation process
        state_logis = np.zeros((logis_num, feature_dim_logis))
        
        for logis_i in range(logis_num):
            target_isSelected_list = self.goals4logis[logis_i]
            # target_info
            target_info = []
            for target_j in range(logis_target_num):
                if target_isSelected_list[target_j] == 0:
                    continue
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
            target_info = target_info + [0] * (feature_dim_logis - len(target_info))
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
    
    def get_heuristic_best_actions(self, agent_pos, target_pos_list, agent_type, agent_fuel, agent_id):
        # Action: 0 (up), 1 (right), 2 (down), 3 (left), 4 (stay)

        if agent_type == "routing":
            if not self.curriculum_flag:
                if agent_fuel == 0:
                    best_actions = [4]
                    return best_actions
            else:
                if agent_fuel == 0 or (self.reached_dest[agent_id] == 1):
                    best_actions = [4]
                    return best_actions

        possible_actions = [0, 1, 2, 3, 4]

        MD_distances = []
        for action in possible_actions:
            new_pos = self.move(agent_pos, action)
            action_distance = sum(self.get_taxi_distance(new_pos, target) for target in target_pos_list)
            MD_distances.append(action_distance)   

        min_distance = min(MD_distances)
        best_actions = [action for action, distance in zip(possible_actions, MD_distances) if distance == min_distance]

        return best_actions
    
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

            # to prevent minus fuel
            for idx_r in range(routing_num):
                if routing_info[idx_r][1] < 0 :
                    routing_info[idx_r][1] = self.max_fuel

        return routing_info, refueled_list, refueled_amount, logis_loc_connected
    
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

    def get_random_coordinates(self):

        if self.seed_on_env:
            x_init_routing = list(self.rng.choice(self.num_block_x, self.nrouting, replace=False))
            y_init_routing = list(self.rng.choice(self.num_block_y, self.nrouting, replace=False))
        else:
            x_init_routing = list(np.random.choice(self.num_block_x, self.nrouting, replace=False))  # random sampling
            y_init_routing = list(np.random.choice(self.num_block_y, self.nrouting, replace=False))  # random sampling
        x_logis, y_logis = self.sample_init_position_of_logistics()
        x = x_init_routing + x_logis
        y = y_init_routing + y_logis
        return np.vstack((np.array(y), np.array(x))).T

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
        states = []
        for i in range(self.n_total):
            states.append(state)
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

    
    def get_multi_reward(self, routing_follow_rule, logis_follow_rule):

        local_rewards_routing = np.zeros_like(routing_follow_rule)
        local_rewards_logis = np.zeros_like(logis_follow_rule)

        
        for routing_id in range(self.nrouting):
            if routing_follow_rule[routing_id] == 1:
                local_rewards_routing[routing_id] = 1

            elif routing_follow_rule[routing_id] == 0:
                local_rewards_routing[routing_id] = -1 

        for logis_id in range(self.nlogis):
            if logis_follow_rule[logis_id] == 1:
                local_rewards_logis[logis_id] = 1
            elif logis_follow_rule[logis_id] == 0:
                local_rewards_logis[logis_id] = -1    


        local_rewards = [local_rewards_routing, local_rewards_logis]
        
        return local_rewards