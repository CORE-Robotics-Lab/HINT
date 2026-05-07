
import curses
import copy
import random
import math

import numpy as np
import gym
import torch
from gym.spaces import Discrete

from .WildFire_Simulate_Original import WildFire
from ENV.FireCommander2D_Het.render import render
from HiTMAC.model import A3C_Single_Het
from HiTMAC.utils import goal_id_filter
from scipy.ndimage import gaussian_filter
from scipy.stats import entropy
from numba import njit, prange
import time

@njit(fastmath=True)
def get_taxi_distance(pos_x, pos_y):
    return abs(pos_x[0] - pos_y[0]) + abs(pos_x[1] - pos_y[1])



@njit(fastmath=True)
def fast_entropy_calculation(dims, fire_prob, entropies, actively_observed):
    for py in range(dims[0]):
        for px in range(dims[1]):
            p_fire = fire_prob[py, px]                  
            q_fire = 1.0 - p_fire
            entropy = 0.0
            if p_fire > 0:
                entropy -= p_fire * np.log(p_fire)
            if q_fire > 0:
                entropy -= q_fire * np.log(q_fire)
            entropies[py, px] = np.round(entropy, 3)

            # fixes for edge cases, precision
            if not actively_observed[py, px]:
                if fire_prob[py, px] <= 1e-4:
                    fire_prob[py, px] = 1e-4
                fire_prob[py, px] = np.round(fire_prob[py, px], 3)
    
    return fire_prob, entropies
@njit(fastmath=True)
def fast_discover_fire(dis_fire_map, predator_loc, fire_loc, vision):
    for i in range(predator_loc.shape[0]):
        py, px = predator_loc[i]

        for j in range(fire_loc.shape[0]):
            fy, fx = fire_loc[j]

            # Check vision range and bounds
            if abs(fy - py) <= vision and abs(fx - px) <= vision:
                dis_fire_map[fy, fx] = 1
    
    return dis_fire_map

@njit(fastmath=True)
def filter_valid_fire_points(new_fire_front, fire_map, dim):
    n = new_fire_front.shape[0]
    result = np.zeros((n, 2), dtype=np.int32)
    count = 0

    for i in range(n):
        fire_y = int(new_fire_front[i, 0])
        fire_x = int(new_fire_front[i, 1])

        if 0 <= fire_y < dim and 0 <= fire_x < dim:
            result[count, 0] = fire_y
            result[count, 1] = fire_x
            fire_map[fire_y, fire_x] = 1
            count += 1

    return result[:count], fire_map


@njit(fastmath=True)
def fire_map_init(grid, fire_loc):
    for i in range(fire_loc.shape[0]):
        y, x = fire_loc[i]
        grid[y, x] = 1
    return grid



class FireCommanderEnv(gym.Env):
    """
    Simulate a Fire Commander environment.
    Each agent can just observe itself (its own identity) i.e. s_j = j and vision squares around it.

    Built on top of predator capture environment with updated fire movement and no prey sink.
    """
    def __init__(self, reset_type, args, rank):
        self.__version__ = "0.0.1"
        self.rank = rank # indicator of cpu thread

        self.OUTSIDE_CLASS = 1
        self.FIRE_CLASS = 2
        self.PREDATOR_CLASS = 3
        self.PREDATOR_CAPTURE_CLASS = 4
        self.TIMESTEP_PENALTY = -0.1
        self.FALSE_WATER_DROP_PENALTY = 0.0
        self.CAPTURE_REWARD = 10
        self.NONSOURCE_CAPTURE_REWARD = 10
        # self.CAPTURE_REWARD = 0
        # self.NONSOURCE_CAPTURE_REWARD = 0
        self.FIRE_PENALTY = -0.1
        self.DISCOVER_SOURCE_REWARD = 0
        self.DISCOVER_NONSOURCE_REWARD = 0
        self.episode_over = False

        self.args = args

        self.log_dir = args.log_dir
        self.render_save = args.render_save

        self.dim = args.dim
        self.npredator = args.num_P
        self.npredator_capture = args.num_A
        self.nfriendly_P = args.num_P 
        self.nfriendly_A = args.num_A 

        self.n_agents = self.npredator + self.npredator_capture

        self.nfire_start = args.nfires
        self.nfire = args.nfires
        self.predator_capture_index = self.npredator
        self.captured_fire_index = self.npredator + self.npredator_capture

        self.dims = dims = (self.dim, self.dim)
        self.fire_spread_off = args.fire_spread_off
        self.mode = args.mode
        self.stay = not args.no_stay

        self.duration = args.episode_limit
        self.reward_type = args.reward_type
        self.max_wind_speed = args.max_wind_speed
        self.vision = args.vision
        self.tensor_obs = args.tensor_obs
        self.behavior_cloning = args.behavior_cloning
        self.num_monitoring_area = args.num_monitoring_area

        self.episode_limit = args.episode_limit
        self.keep = args.keep

        self.count_steps = 0
        self.episode_num = 0


        self.eval_init_states = None
        self.episode_eval_counter = 0

        if self.reward_type == 0:
            self.TEMP_REWARD_TYPE = 'NEG_PER_FIRE'
        elif self.reward_type == 1:
            self.TEMP_REWARD_TYPE = 'NEG_TIMESTEP_BIG_POS_CAPTURE'
        elif self.reward_type == 2:
            self.TEMP_REWARD_TYPE = 'NEG_FALSE_DUMP_PENALTY'
        elif self.reward_type == 3:
            self.TEMP_REWARD_TYPE = 'COMBINED'

        if self.max_wind_speed is None:
            self.max_wind_speed = self.dim / 5

        # Define what an agent can do -
        # (0: UP, 1: RIGHT, 2: DOWN, 3: LEFT, 4: STAY)
        if self.stay:
            self.naction = 6
        else:
            self.naction = 5

        self.naction_P = 5
        self.naction_A = 6 

        self.BASE = (dims[0] * dims[1])
        self.binary_BASE = self.BASE.bit_length() # binarized value
        self.OUTSIDE_CLASS += self.BASE
        self.FIRE_CLASS += self.BASE
        self.PREDATOR_CLASS += self.BASE
        self.PREDATOR_CAPTURE_CLASS = self.BASE

        self.current_step = 0

        # set mid point of monitoring area
        self.monitoring_area_mid_points, self.monitoring_range, self.dim_monitor = self.get_mid_point_of_monitoring_area(self.num_monitoring_area, self.dim)

        # Setting max vocab size for 1-hot encoding
        # self.vocab_size = 1 + 1 + self.BASE + 1 + 1
        #          predator + fire + grid + outside
        self.vocab_size = self.binary_BASE + (self.n_agents + 1 + 1) * (2*self.vision+1)**2

        # define action space for coordinator
        self.action_space = [Discrete(2) for _ in range(self.npredator*self.num_monitoring_area + self.npredator_capture*self.num_monitoring_area)]
        
        # define observation space (index of agent i, index of target j, Manhattan distance between i and j (delta y, delta x))
        # it is obervation for target-agent assignment. It differs from ordinary agent's observations.
        if self.args.include_time_feature:
            if self.args.simple_perception_obs:
                self.state_dim_P = 1 + 2 + 2 + 1
            else:
                self.state_dim_P = 1 + 2 + 2 + self.dim_monitor*self.dim_monitor
            if self.args.simple_action_obs:
                self.state_dim_A = 1 + 2 + 2 + 1
            else:
                self.state_dim_A = 1 + 2 + 2 + self.dim_monitor*self.dim_monitor 
        else:
            if self.args.simple_perception_obs:
                self.state_dim_P = 2 + 2 + 1
            else:
                self.state_dim_P = 2 + 2 + self.dim_monitor*self.dim_monitor
            if self.args.simple_action_obs:
                self.state_dim_A = 2 + 2 + 1
            else:
                self.state_dim_A = 2 + 2 + self.dim_monitor*self.dim_monitor     
        self.observation_space_P = np.zeros((self.npredator, self.num_monitoring_area, self.state_dim_P), int)
        self.observation_space_A = np.zeros((self.npredator_capture, self.num_monitoring_area, self.state_dim_A), int)
        self.observation_space = [self.observation_space_P, self.observation_space_A]

        # observation setting for decentralzied framework
        if self.behavior_cloning:
            if self.tensor_obs:
                if self.vision == 0:
                    self.feature_map = [np.zeros((1, 1, 3)), np.zeros((self.dim, self.dim, 1))]
                elif self.vision == 1:
                    self.feature_map = [np.zeros((3, 3, 3)), np.zeros((self.dim, self.dim, 1))]
                else:
                    self.feature_map = [np.zeros((3, 5, 5)), np.zeros((self.dim, self.dim, 1))]
                self.true_feature_map = np.zeros((self.dim, self.dim, 3 + self.npredator + self.npredator_capture))

        # Even if there are several goal points, one perception agent will be assigned to one goal point.      
        self.goals4perception = np.ones([self.npredator, self.num_monitoring_area])
        self.goals4action = np.ones([self.npredator_capture, self.num_monitoring_area]) # the traget of actiontic agents are perception agents to be refueled.         

        self.slave_rule = args.load_executor_dir is None
        if not self.slave_rule:
            self.device = torch.device('cpu')
            self.slave = A3C_Single_Het([np.zeros((1, 1, self.state_dim_P)), np.zeros((1, 1, self.state_dim_A))], 
                                        [[Discrete(self.naction_P)],[Discrete(self.naction_A)]], args)
            self.slave = self.slave.to(self.device)
            saved_state = torch.load(
                args.load_executor_dir,  # 'trainedModel/best_executor.pth',
                map_location=lambda storage, loc: storage)
            self.slave.load_state_dict(saved_state['model'], strict=False)
            self.slave.eval()

        # Fire probaility calculation
        self.fire_prob = np.full((self.dims[0], self.dims[1]), fill_value=0.1)

        # Track actually observed cells
        self.actively_observed = np.zeros((self.dims[0], self.dims[1]), dtype=bool)

        # To-Do, Train low-level policy

        print('FireCommanderEnv is initialized')

    def get_mid_point_of_monitoring_area(self, num_area, dim):
        num_row = num_col = int(np.sqrt(num_area))
        assert dim % num_row == 0
        dim_monitor = dim // num_row
        monitoring_range = (dim_monitor - 1)/2
        monitoring_area_mid_points = []
        for r_i in range(num_row):
            for c_i in range(num_col):
                monitoring_area_mid_points.append([r_i*dim_monitor+monitoring_range, c_i*dim_monitor+monitoring_range])

        monitoring_area_mid_points = np.vstack(monitoring_area_mid_points)

        return monitoring_area_mid_points, monitoring_range, dim_monitor
                

    def step(self, actions):
        # info will include the data for 1) next state preprocessing and 2) the result of taking actions
        info = dict(
            Done=False,
            Perception_locs = [],
            Action_locs = [],
            Fire_locs = [],
            Current_steps = 0,
            # Discovered_fire_locs = None,
            Discovered_fire_maps = None,
            Entropy_map = None,
            Ign_points_all = None,
            Success = False,
            Fire_Out = False
        )

        if self.episode_over:
            raise RuntimeError("Episode is done")

        self.false_water_drop = np.zeros(self.npredator_capture)
        self.fire_extinguished = np.zeros(self.npredator_capture)   # 0 -> no fire, 1 -> normal fire, 2 -> fire source
        self.extinguishing = np.zeros(self.npredator_capture)       # if the A agent took the extinguish action
        self.just_discovered_source = np.zeros(self.npredator)      # if the P agent discovered a source fire
        self.just_discovered_nonsource = np.zeros(self.npredator)   # if the P agent discovered a nonsource fire

        actions_P, actions_A = actions

        # goal mapping for routing agents
        self.goals4perception = np.squeeze(actions_P)
        
        # goal mapping for logistic agents
        self.goals4action = np.squeeze(actions_A)

        # render initial frame of epsidoe 
        if self.render_save and self.current_step == 0:
        # if self.render_save:
            render(self.log_dir, self.episode_num -1, self.predator_loc, self.predator_capture_loc, self.vision, self.goals4perception, self.goals4action, 
                   self.fire_loc, self.dis_fire_feature_map, self.ign_points_all, self.fire_prob, self.entropies, self.current_step, self.dim, 0, 0, save=self.render_save, rank=self.rank)

        gr, done, bc_info = self.simulate(self.goals4perception, self.goals4action, self.keep)

        # update global reward and done condtion
        info['Global_reward'] = np.array(gr)
        self.count_steps += 1

        if done:
            info['Done'] = True
            self.episode_over = True

            if self.fire_out:
                self.success = True
                info['Success'] = self.success

        # preprocess new state info
        for perception_id in range(self.npredator):
            info['Perception_locs'].append(self.predator_loc[perception_id])

        for action_id in range(self.npredator_capture):
            info['Action_locs'].append(self.predator_capture_loc[action_id])

        info['Fire_locs'] = self.fire_loc
        # info['Discovered_fire_locs'] = self.discovered_fire
        info['Entropy_map'] = self.entropies
        info['Ign_points_all'] = self.ign_points_all
        info['Current_steps'] = self.current_step
        info['Discovered_fire_maps'] = self.dis_fire_feature_map

        state = self.preprocess_state(info) 

        reward = info['Global_reward']

        return state, reward, info['Done'], info, bc_info
    
    def get_baseline_action(self, agent_loc, goals, agent_id, agent_type):
        # Action: 0 (up), 1 (right), 2 (down), 3 (left), 4 (stay)
        if agent_type == "perception":
            agent_id = agent_id
            agent_num = self.npredator
            target_num = self.num_monitoring_area
            p_target_num = self.num_monitoring_area # place holder
            target_pos_list = self.monitoring_area_mid_points
            locs_monitoring_area = self.monitoring_area_mid_points
            monitoring_range = self.monitoring_range
            target_map = np.round(np.array(self.entropies),3)
        elif agent_type == "action":
            agent_id = agent_id
            agent_num = self.npredator_capture
            target_num = self.num_monitoring_area
            p_target_num = self.num_monitoring_area # place holder
            target_pos_list = self.monitoring_area_mid_points
            locs_monitoring_area = self.monitoring_area_mid_points
            monitoring_range = self.monitoring_range
            target_map = self.dis_fire_feature_map

        num_target = len(target_pos_list)
        assert num_target == target_num  # for debugging 
        goal_ids = goal_id_filter(goals)
        
        if len(goal_ids) != 0:
            if self.slave_rule:        
                action = self.get_heuristic_action(agent_loc, target_pos_list[goal_ids], agent_type)
            else:
                # action = self.get_trained_action(agent_loc, target_pos_list, goal_ids, agent_type)
                if agent_type == "perception":
                    tmp = []
                    for target_j in goal_ids:
                        target_pose = target_pos_list[target_j]
                        index = [agent_id / agent_num, target_j / target_num]

                        distance = target_pose - agent_loc

                        if self.args.simple_perception_obs:
                            entropy_j = self.get_map_for_monitoring(target_map, locs_monitoring_area[target_j], monitoring_range)
                            entropy_loc = self.get_entropy_loc(entropy_j, distance)
                            if self.args.include_time_feature:
                                line = self.current_step + index + entropy_loc
                            else:
                                line = index + entropy_loc

                        else:    
                            distance = (np.array(distance) / self.dim).tolist()

                            entropy_j = self.get_array_for_monitoring(target_map, locs_monitoring_area[target_j], monitoring_range)
                            if self.args.include_time_feature:
                                line = self.current_step + index + distance + entropy_j
                            else:
                                line = index + distance + entropy_j 
                        tmp.append(line)
                    target = np.zeros((1, target_num, self.state_dim_P))
                    target.fill(-1)
                    target[0, :len(tmp)] = tmp
                    
                    null_target = np.zeros((1, p_target_num, self.state_dim_A)) # place holder
                    null_target.fill(-1)
                elif agent_type == "action":
                    tmp = []
                    for target_j in goal_ids:
                        target_pose = target_pos_list[target_j]
                        index = [agent_id / agent_num, target_j / target_num]

                        distance = target_pose - agent_loc
                        if self.args.simple_action_obs:
                            dis_fire_j = self.get_map_for_monitoring(target_map, locs_monitoring_area[target_j], monitoring_range)
                            fire_loc = self.get_fire_loc(dis_fire_j, distance)
                            # First value miht be time feature 
                            if self.args.include_time_feature:
                                line = self.current_step + index + fire_loc
                            else:
                                line = index + fire_loc
                        else:
                            dis_fire_j = self.get_array_for_monitoring(target_map, locs_monitoring_area[target_j], monitoring_range)
                            distance = (np.array(distance) / self.dim).tolist()
                            # First value miht be time feature
                            if self.args.include_time_feature:
                                line = self.current_step + index + distance + dis_fire_j
                            else:
                                line = index + distance + dis_fire_j
                        tmp.append(line)
                    target = np.zeros((1, target_num, self.state_dim_A))
                    target.fill(-1)
                    target[0, :len(tmp)] = tmp
                    
                    null_target = np.zeros((1, p_target_num, self.state_dim_P)) # place holder
                    null_target.fill(-1)

                if agent_type == "perception":
                    _, actions, _, _, _ = self.slave([torch.from_numpy(target).float().to(self.device),
                                                    torch.from_numpy(null_target).float().to(self.device)], 
                                                    test=True)
                    action = actions[0].item()

                elif agent_type == "action":
                    _, actions, _, _, _ = self.slave([torch.from_numpy(null_target).float().to(self.device),
                                                    torch.from_numpy(target).float().to(self.device)],
                                                    test=True)
                    action = actions[1].item()
        else:
            action = 4

        return action

    def simulate(self, GoalMap_Perception, GoalMap_Action, keep=-1):
        gre = np.array([0.0])
        done = False

        if isinstance(GoalMap_Action, np.ndarray):
            GoalMap_Action = torch.from_numpy(GoalMap_Action)

        bc_info = dict(
            Dec_Act_List = None,
            Dec_Dones_List = None,
            Perception_Locs = None,
            Action_Locs = None,
            Fire_Locs_List = None,
            # Dis_Fire_Locs_List = None,
            Ign_points_List = None,
            Current_Step = None, 
        )

        dec_act_list = []
        dec_dones_list = []
        perception_locs_list = []
        action_locs_list = []
        fire_locs_list = []
        # dis_fire_locs_list = []
        ign_points_list = []
        current_step_list = []

        for _ in range(keep):
            # t0 = time.time()

            # Step 1: Init & Storage
            dones = np.zeros((self.n_agents), dtype=bool)
            # t1 = time.time()

            # Step 2: Behavior Cloning Storage
            if self.behavior_cloning:
                perception_locs_list.append(self.predator_loc.copy())
                action_locs_list.append(self.predator_capture_loc.copy())
                current_step_list.append(self.current_step)
                fire_locs_list.append(self.fire_loc.copy())
                # dis_fire_locs_list.append(self.discovered_fire.copy())
                ign_points_list.append(self.ign_points_all.copy())
                dec_act = []
            # t2 = time.time()

            # Step 3: Reset flags
            self.false_water_drop = np.zeros(self.npredator_capture)
            self.fire_extinguished = np.zeros(self.npredator_capture)
            self.extinguishing = np.zeros(self.npredator_capture)
            self.just_discovered_source = np.zeros(self.npredator)
            self.just_discovered_nonsource = np.zeros(self.npredator)
            # t3 = time.time()

            # Step 4: Move perception agents
            for perception_id in range(self.npredator):
                p_loc = self.predator_loc[perception_id]
                action = self.get_baseline_action(p_loc, GoalMap_Perception[perception_id], perception_id, "perception")
                self._take_action(perception_id, action)
                if self.behavior_cloning:
                    dec_act.append(action)
            # t4 = time.time()

            # Step 5: Move action agents
            for action_id in range(self.npredator_capture):
                a_loc = self.predator_capture_loc[action_id]
                if GoalMap_Action.dim() == 0:
                    GoalMap_Action = GoalMap_Action.unsqueeze(0)
                action = self.get_baseline_action(a_loc, GoalMap_Action[action_id], action_id, "action")
                self._take_action(action_id + self.npredator, action)
                if self.behavior_cloning:
                    dec_act.append(action)
            # t5 = time.time()

            # Step 6: Update counters
            self.current_step += 1
            self._episode_steps += 1        
            self.total_steps += 1        
            # t6 = time.time()

            # Step 7: Fire propagation
            if not self.fire_spread_off:
                # self._fire_propagation()
                self._fast_fire_propagation()
            # t7 = time.time()

            # Step 8: Get observation
            obs = self._get_tensor_obs()
            # t8 = time.time()

            # Step 9: Update entropy map
            self._entropy_map(obs)
            # t9 = time.time()

            # Step 10: Get reward
            reward = self._get_reward()
            gr = np.sum(reward)
            # t10 = time.time()


            gre += gr
            self.cumulative_rewards += gr

            # store action and reward list for behavior cloning
            if self.behavior_cloning:
                dec_act_list.append(np.array(dec_act))

            # render
            if self.render_save:
                render(self.log_dir, self.episode_num -1, self.predator_loc, self.predator_capture_loc, self.vision, self.goals4perception, self.goals4action, 
                       self.fire_loc, self.dis_fire_feature_map, self.ign_points_all, self.fire_prob, self.entropies,self.current_step, self.dim, self.cumulative_rewards, gr, save=self.render_save, rank=self.rank)   

            if self.fire_out or (self.current_step >= self.episode_limit):
                for i in range(self.n_agents):
                    dones[i] = True
                # dec_dones_list.append(dones)
                done = True
                dec_dones_list.append(done)    
                bc_info["Dec_Act_List"] = dec_act_list
                bc_info["Dec_Dones_List"] = dec_dones_list
                bc_info["Perception_Locs"] = perception_locs_list
                bc_info["Action_Locs"] = action_locs_list
                bc_info["Fire_Locs_List"] = fire_locs_list
                # bc_info["Dis_Fire_Locs_List"] = dis_fire_locs_list
                bc_info["Ign_points_List"] = ign_points_list
                bc_info["Current_Step"] = current_step_list

                return gre, done, bc_info
            else: 
                # dec_dones_list.append(dones)
                dec_dones_list.append(done)
            
        # return gre / keep, routing_info, logis_info, done
        bc_info["Dec_Act_List"] = dec_act_list
        bc_info["Dec_Dones_List"] = dec_dones_list
        bc_info["Perception_Locs"] = perception_locs_list
        bc_info["Action_Locs"] = action_locs_list
        bc_info["Fire_Locs_List"] = fire_locs_list
        # bc_info["Dis_Fire_Locs_List"] = dis_fire_locs_list
        bc_info["Ign_points_List"] = ign_points_list
        bc_info["Current_Step"] = current_step_list

        return gre, done, bc_info    
    
    def simulate_(self, GoalMap_Perception, GoalMap_Action, keep=-1):
        gre = np.array([0.0])
        done = False

        if isinstance(GoalMap_Action, np.ndarray):
            GoalMap_Action = torch.from_numpy(GoalMap_Action)

        bc_info = dict(
            Dec_Act_List = None,
            Dec_Dones_List = None,
            Perception_Locs = None,
            Action_Locs = None,
            Fire_Locs_List = None,
            # Dis_Fire_Locs_List = None,
            Ign_points_List = None,
            Current_Step = None, 
        )

        dec_act_list = []
        dec_dones_list = []
        perception_locs_list = []
        action_locs_list = []
        fire_locs_list = []
        # dis_fire_locs_list = []
        ign_points_list = []
        current_step_list = []

        for _ in range(keep):
            # t0 = time.time()
            dones = np.zeros((self.n_agents), dtype=bool)
            # collect observation for behavior cloning

            t6 = time.time()
            if self.behavior_cloning:
                perception_locs_list.append(self.predator_loc.copy())
                action_locs_list.append(self.predator_capture_loc.copy())
                current_step_list.append(self.current_step)
                fire_locs_list.append(self.fire_loc.copy())
                # dis_fire_locs_list.append(self.discovered_fire.copy())
                ign_points_list.append(self.ign_points_all.copy())

                dec_act = []

            # t7 = time.time()

            # simulation start
            self.false_water_drop = np.zeros(self.npredator_capture)
            self.fire_extinguished = np.zeros(self.npredator_capture)   # 0 -> no fire, 1 -> normal fire, 2 -> fire source
            self.extinguishing = np.zeros(self.npredator_capture)       # if the A agent took the extinguish action
            self.just_discovered_source = np.zeros(self.npredator)      # if the P agent discovered a source fire
            self.just_discovered_nonsource = np.zeros(self.npredator)   # if the P agent discovered a nonsource fire

            # t5 = time.time()
            # perception agent move
            for perception_id in range(self.npredator):
                p_loc = self.predator_loc[perception_id]
                action = self.get_baseline_action(p_loc, GoalMap_Perception[perception_id], perception_id, "perception")
                self._take_action(perception_id, action)
                
                # collect action for behavior cloning and update routing agent's location
                if self.behavior_cloning:
                    dec_act.append(action) 
                    
            # action agent move
            for action_id in range(self.npredator_capture):
                a_loc = self.predator_capture_loc[action_id]
                
                if GoalMap_Action.dim() == 0:
                    GoalMap_Action = GoalMap_Action.unsqueeze(0)

                action = self.get_baseline_action(a_loc, GoalMap_Action[action_id], action_id, "action")
                self._take_action(action_id + self.npredator, action)

                if self.behavior_cloning:
                    dec_act.append(action)

            print(f"doing action:{time.time()-t5}")    

            # update time
            self.current_step += 1
            self._episode_steps += 1
            self.total_steps += 1        
            
            # t1 = time.time()
            # Propagate fire
            if not self.fire_spread_off:
                self._fast_fire_propagation()

            # t2 = time.time()

            # Discover fire (included in getting observation)
            obs = self._get_tensor_obs()

            # t3 = time.time()

            # print(f"fire detection:{t3- t2} and fire propagation: {t2-t1}, store info: {t7-t6}, create variable: {t5-t7}")

            # update fire probaility based on observation and following entropy map
            self._entropy_map(obs)

            # print(f"entropy map:{time.time()-t3}")


            # Get reward
            reward = self._get_reward()
            gr = np.sum(reward)



            # shared_reward = np.sum(reward)
            # new_reward = np.ones_like(reward) * shared_reward
            # if self.shared_reward:
            #     return new_reward
            # else:
            #     return reward

            # print(f"time for one step {time.time()-t0}")

            gre += gr
            self.cumulative_rewards += gr

            # store action and reward list for behavior cloning
            if self.behavior_cloning:
                dec_act_list.append(np.array(dec_act))

            # render
            if self.render_save:
                render(self.log_dir, self.episode_num -1, self.predator_loc, self.predator_capture_loc, self.vision, self.goals4perception, self.goals4action, 
                       self.fire_loc, self.discovered_fire, self.ign_points_all, self.fire_prob, self.entropies,self.current_step, self.dim, self.cumulative_rewards, gr, save=self.render_save, rank=self.rank)   

            if self.fire_out or (self.current_step >= self.episode_limit):
                for i in range(self.n_agents):
                    dones[i] = True
                # dec_dones_list.append(dones)
                done = True
                dec_dones_list.append(done)    
                bc_info["Dec_Act_List"] = dec_act_list
                bc_info["Dec_Dones_List"] = dec_dones_list
                bc_info["Perception_Locs"] = perception_locs_list
                bc_info["Action_Locs"] = action_locs_list
                bc_info["Fire_Locs_List"] = fire_locs_list
                # bc_info["Dis_Fire_Locs_List"] = dis_fire_locs_list
                bc_info["Ign_points_List"] = ign_points_list
                bc_info["Current_Step"] = current_step_list

                return gre, done, bc_info
            else: 
                # dec_dones_list.append(dones)
                dec_dones_list.append(done)
            
        # return gre / keep, routing_info, logis_info, done
        bc_info["Dec_Act_List"] = dec_act_list
        bc_info["Dec_Dones_List"] = dec_dones_list
        bc_info["Perception_Locs"] = perception_locs_list
        bc_info["Action_Locs"] = action_locs_list
        bc_info["Fire_Locs_List"] = fire_locs_list
        # bc_info["Dis_Fire_Locs_List"] = dis_fire_locs_list
        bc_info["Ign_points_List"] = ign_points_list
        bc_info["Current_Step"] = current_step_list

        return gre, done, bc_info

    def reconstruct_timesteps(self, perception_loc, action_loc, fire_locs, current_step):
        
        self.current_step = current_step
        self._episode_steps = current_step
        
        self.predator_loc, self.predator_capture_loc, self.fire_loc \
            = perception_loc, action_loc, fire_locs
        
        # since it does not afafect observation, it is set null list for convenience.
        # if we plan to restore environment, it should be tracked as well.
        # self.discovered_fire = []

        self.dis_fire_feature_map = np.zeros((self.dim, self.dim))
        self.fire_map = np.zeros((self.dim, self.dim))
        self.fire_map = fire_map_init(self.fire_map, self.fire_loc)

        self.ign_points_all = np.empty((0, 2))
        self.just_discovered_source = np.zeros(self.npredator)
        self.just_discovered_nonsource = np.zeros(self.npredator)
                
        # return np.array(self.get_state()), self._get_tensor_obs()
        return self.get_state(), self._get_tensor_obs() 

    def get_temp_target_map(self, target_pos_list, map, vision):
        temp_map = np.full_like(map, -1)
        for p in target_pos_list:
            y_start = int(p[0] - vision)  
            y_end = int(p[0] + vision + 1)  
            x_start = int(p[1] - vision) 
            x_end = int(p[1] + vision + 1)
            temp_map[y_start:y_end, x_start:x_end] = map[y_start:y_end, x_start:x_end]

        return temp_map
    
    def get_scores_perception(self, max_points, new_pos, prev_pos):
        score = 0
        for p in max_points:
            dist_prev = get_taxi_distance(prev_pos, p)
            dist_curr = get_taxi_distance(new_pos, p)
            # Second-best: move to near the highest entropy point
            if dist_curr < dist_prev:
                score = 1
                break
            # Best: observe the highest entropy point
            # if p[0] >= new_pos[0] - self.vision and p[0] <= new_pos[0] + self.vision and p[1] >= new_pos[1] - self.vision and p[1] <= new_pos[1] + self.vision:
            #     score = 2
            #     break
        return score
    
    def get_scores_action(self, max_points, max_value, new_pos, prev_pos, action):
        score = 0
        for p in max_points:
            dist_prev = get_taxi_distance(prev_pos, p)
            dist_curr = get_taxi_distance(new_pos, p)
            # Second-best: move to near the fire point
            if dist_curr < dist_prev:
                score = 1

            # Best: Extinguish the fire point
            if dist_curr == 0 and action == 5 and max_value == 1:
                score = 2
                break

            if dist_curr == 0 and action == 5 and max_value == 0:
                score = -1
        
        return score    
                    
    def get_heuristic_action(self, agent_pos, target_pos_list, agent_type):
        # Action: 0 (up), 1 (right), 2 (down), 3 (left), 4 (stay), 5 (put out fire, only for action agents)

        if agent_type == "perception":
            possible_actions = [0, 1, 2, 3, 4]
            random.shuffle(possible_actions)
            scores = []
            # Get the temporary target map and the indices of maximum value
            temp_entropy_map = self.get_temp_target_map(target_pos_list, self.entropies, self.monitoring_range)

            max_value = np.max(temp_entropy_map)
            max_points = [(i, j) for i, j in zip(*np.where(temp_entropy_map == max_value))]
            
            for action in possible_actions:
                new_pos = self.move(agent_pos, action)
                score = self.get_scores_perception(max_points, new_pos, agent_pos)
                scores.append(score)  
            
            action_index = np.argmax(scores)
            action = possible_actions[action_index]
                
            return action
        
        elif agent_type == "action":
            possible_actions = [0, 1, 2, 3, 4, 5]
            random.shuffle(possible_actions)
            scores = []
            # Get the temporary target map and the indices of maximum value
            temp_dis_fire_map = self.get_temp_target_map(target_pos_list, self.dis_fire_feature_map, self.monitoring_range)

            max_value = np.max(temp_dis_fire_map)
            if max_value == 1:
                all_max_points = [(i, j) for i, j in zip(*np.where(temp_dis_fire_map == max_value))]
            elif max_value == 0:
                all_max_points = [(pos[0], pos[1]) for pos in target_pos_list]

            distances = [get_taxi_distance(agent_pos, point) for point in all_max_points]
            min_distance = min(distances)
            # Keep all points with the minimum distance
            max_points = [point for point, dist in zip(all_max_points, distances) if dist == min_distance]

            for action in possible_actions:
                if action != 5:
                    new_pos = self.move(agent_pos, action)
                else:
                    new_pos = agent_pos
                score = self.get_scores_action(max_points, max_value, new_pos, agent_pos, action)
                scores.append(score)

            action_index = np.argmax(scores)
            action = possible_actions[action_index]
                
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


    def reset(self, eval_init_states=None):
        """
        Reset the state of the environment and returns an initial observation.

        Returns
        -------
        observation (object): the initial observation of the space.
        """
        self.episode_num += 1
        self.cumulative_rewards = 0
        self.success = False
        self.current_step = 0

        if eval_init_states is not None:
            self.eval_init_states = eval_init_states

        self._episode_steps = 0
        self.battles_won = 0
        self.battles_game = 0
        self.timeouts = 0
        self.total_steps = 0
        self.battle_won = False

        self.episode_over = False
        self.fire_out = False
        self.nfire = self.nfire_start   # reset fire count
        self.extinguishing = np.zeros(self.npredator_capture)
        # self.discovered_fire = []
        self.just_discovered_source = np.zeros(self.npredator)
        self.just_discovered_nonsource = np.zeros(self.npredator)

        self.dis_fire_feature_map = np.zeros((self.dim, self.dim))
        self.fire_map = np.zeros((self.dim, self.dim))

        # Locations
        if self.eval_init_states is not None:
            locs = self.eval_init_states[self.episode_eval_counter]
            if self.episode_eval_counter < len(self.eval_init_states) - 1:
                self.episode_eval_counter += 1
        else:
            locs = self._get_coordinates()

        self.predator_loc = locs[:self.npredator]
        self.predator_capture_loc = locs[self.predator_capture_index:self.captured_fire_index]

        self.fire_loc = locs[self.captured_fire_index:]
        self.init_fire_loc = self.fire_loc

        self._fire_init()
        self._set_grid()

        # Fire probaility calculation
        self.fire_prob = np.full((self.dims[0], self.dims[1]), fill_value=0.1)
        # Track actually observed cells
        self.actively_observed = np.zeros((self.dims[0], self.dims[1]), dtype=bool)

        self.fire_map = fire_map_init(self.fire_map, self.fire_loc)

        # stat - like success ratio
        self.stat = dict()
        self.stat['enemy_count'] = []

        # Discover fire (included in getting observation)
        obs = self._get_tensor_obs()

        # update fire probaility based on observation and following entropy map
        self._entropy_map(obs)

        # todo, may need to add fire intensity
        info = dict(
            Perception_locs = [],
            Action_locs = [],
            Fire_locs = [],
            Current_steps = self.current_step,
            # Discovered_fire_locs = self.discovered_fire,
            Discovered_fire_maps = self.dis_fire_feature_map,
            Ign_points_all = self.ign_points_all,
            Entropy_map = self.entropies
        )

        info['Fire_locs'] = self.fire_loc

        for perception_id in range(self.npredator):
            info['Perception_locs'].append(self.predator_loc[perception_id])

        for action_id in range(self.npredator_capture):
            info['Action_locs'].append(self.predator_capture_loc[action_id])

        state = self.preprocess_state(info)            
        
        return state, info
    
    def in_bounds(self, x, y, dim):
        return 0 <= x < dim and 0 <= y < dim
    

    # This function is from Esi's Mixture Paper, currently vision=0 is not checked
    def _entropy_map(self, obs):
        for i, p in enumerate(self.predator_loc):
            for ox in range(2 * self.vision + 1):
                for oy in range(2 * self.vision + 1):
                    real_x = p[1] - self.vision + ox
                    real_y = p[0] - self.vision + oy
                    if not self.in_bounds(real_x, real_y, self.dim):
                        continue

                    self.fire_prob[real_y, real_x] = obs[i][0][2, oy, ox]
                    self.actively_observed[real_y, real_x] = True

        self.fire_prob = np.maximum(self.fire_prob, gaussian_filter(self.fire_prob, sigma=0.5))
        self.entropies = np.empty_like(self.fire_prob)

        # previous entropy calculation  
        # for py in range(self.dims[0]):
        #     for px in range(self.dims[1]):
        #         self.entropies[py, px] = np.round(entropy([self.fire_prob[py, px], 1 - self.fire_prob[py, px]]),3)

        #         # fixes for edge cases, precision
        #         if not self.actively_observed[py, px]:
        #             if self.fire_prob[py, px] <= 1e-4:
        #                 self.fire_prob[py, px] = 1e-4
        #             self.fire_prob[py, px] = round(self.fire_prob[py, px], ndigits=5)


        fire_prob, entropies = fast_entropy_calculation(self.dims, self.fire_prob, self.entropies, self.actively_observed)
        self.fire_prob = fire_prob
        self.entropies = entropies



    def get_fire_locs(self, p_intensity, p, vision):
        # intensity_copy = copy.deepcopy(self.intensity)
        y_start = p[0]  # + 1 - self.vision
        y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
        x_start = p[1]  # + 1 - self.vision
        x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1
        cropped_intensity = p_intensity[y_start:y_end, x_start:x_end]
        cropped_intensity = cropped_intensity.reshape(-1).tolist()
        
        return cropped_intensity
    
    def get_array_for_monitoring(self, map, p, vision):
        y_start = int(p[0] - vision)  
        y_end = int(p[0] + vision + 1)  
        x_start = int(p[1] - vision) 
        x_end = int(p[1] + vision + 1)
        cropped_map = map[y_start:y_end, x_start:x_end]
        cropped_array = cropped_map.reshape(-1).tolist()

        return cropped_array
    
    def get_map_for_monitoring(self, map, p, vision):
        y_start = int(p[0] - vision)  
        y_end = int(p[0] + vision + 1)  
        x_start = int(p[1] - vision) 
        x_end = int(p[1] + vision + 1)
        cropped_map = map[y_start:y_end, x_start:x_end]

        return cropped_map

    
    def preprocess_state(self, info):
        locs_perception = np.array(info['Perception_locs'])
        locs_action = np.array(info['Action_locs'])
        locs_monitoring_area = self.monitoring_area_mid_points
        monitoring_range = self.monitoring_range
        # locs_discovered_fire = info['Discovered_fire_locs']
        entropy_map = np.round(np.array(info['Entropy_map']), 3)
        dis_fire_feature_map = info['Discovered_fire_maps']

        perception_num = len(locs_perception)
        action_num = len(locs_action)

        perception_target_num = self.num_monitoring_area
        action_target_num = self.num_monitoring_area

        current_step = [info['Current_steps']]
    
        state_dim_P = self.state_dim_P
        state_dim_A = self.state_dim_A

        feature_dim_perception = perception_target_num * state_dim_P
        feature_dim_action = action_target_num * state_dim_A

        # perception observation process
        state_perception = np.zeros((perception_num, feature_dim_perception))
        
        for perception_i in range(perception_num):
            # target_info
            target_info = []
            for target_j in range(perception_target_num):
                # index of agent and target
                index = [perception_i / perception_num, target_j / perception_target_num]
                # Manhattan distance between i and j with respect to delta y, delta x
                distance = locs_monitoring_area[target_j] - locs_perception[perception_i]

                if self.args.simple_perception_obs:
                    entropy_j = self.get_map_for_monitoring(entropy_map, locs_monitoring_area[target_j], monitoring_range)
                    entropy_loc = self.get_entropy_loc(entropy_j, distance)
                    # First value miht be time feature
                    if self.args.include_time_feature:
                        line = current_step + index + entropy_loc
                    else:
                        line = index + entropy_loc
                else:
                    distance = (np.array(distance) / self.dim).tolist()
                    entropy_j = self.get_array_for_monitoring(entropy_map, locs_monitoring_area[target_j], monitoring_range)
                    # First value miht be time feature
                    if self.args.include_time_feature:
                        line = current_step + index + distance + entropy_j
                    else:
                        line = index + distance + entropy_j
                target_info += line
            state_perception[perception_i] = target_info    
        state_perception = state_perception.reshape((perception_num, perception_target_num, state_dim_P))

        # action observation process
        state_action = np.zeros((action_num, feature_dim_action))
        
        for action_i in range(action_num):
            # target_info
            target_info = []
            for target_j in range(action_target_num):
                # index of agent and target
                index = [action_i / action_num, target_j / action_target_num]
                # Manhattan distance between i and j with respect to delta y, delta x
                distance = locs_monitoring_area[target_j] - locs_action[action_i]                
                # distance = (np.array(distance) / self.dim).tolist()

                if self.args.simple_action_obs:
                    dis_fire_j = self.get_map_for_monitoring(dis_fire_feature_map, locs_monitoring_area[target_j], monitoring_range)
                    fire_loc = self.get_fire_loc(dis_fire_j, distance)
                    # First value miht be time feature 
                    if self.args.include_time_feature:
                        line = current_step + index + fire_loc
                    else:
                        line = index + fire_loc
                else:
                    dis_fire_j = self.get_array_for_monitoring(dis_fire_feature_map, locs_monitoring_area[target_j], monitoring_range)
                    distance = (np.array(distance) / self.dim).tolist()

                    # First value miht be time feature
                    if self.args.include_time_feature:
                        line = current_step + index + distance + dis_fire_j
                    else:
                        line = index + distance + dis_fire_j
                target_info += line             
            state_action[action_i] = target_info    
        state_action = state_action.reshape((action_num, action_target_num, state_dim_A))

        state = [state_perception, state_action]    
        return state
    
    def get_entropy_loc(self, entropy_loc, agent_dis_to_mid):

        rows, cols = entropy_loc.shape
        midpoint = np.array([(rows - 1) / 2, (cols - 1) / 2])

        # max_val_1 = np.max(entropy_loc)
        # max_indices = np.argwhere(entropy_loc == max_val_1)
        # max_entropy_pos_ = max_indices[np.random.choice(len(max_indices))]

        # Flatten and shuffle indices
        flat_indices = np.arange(entropy_loc.size)
        np.random.shuffle(flat_indices)

        # Use shuffled indices to get a random tie-breaking argmax
        shuffled_flat_entropy = entropy_loc.flatten()[flat_indices]
        max_flat_idx = flat_indices[np.argmax(shuffled_flat_entropy)]
        max_entropy_pos = np.unravel_index(max_flat_idx, entropy_loc.shape)
        max_val = entropy_loc[max_entropy_pos]
        max_entropy_pos = np.array(max_entropy_pos)

        relative_positions_to_mid = max_entropy_pos - midpoint

        dis_to_agent = relative_positions_to_mid + agent_dis_to_mid
        
        sel_positions_array = dis_to_agent.tolist()
        
        sel_positions_array = [round(x / self.dim, 3) for x in sel_positions_array]
        sel_positions_array += [max_val]
        return sel_positions_array
    
    def get_fire_loc(self, fire_loc, agent_dis_to_mid):

        rows, cols = fire_loc.shape
        midpoint = np.array([(rows - 1) / 2, (cols - 1) / 2])

        flat_fire_indices = np.flatnonzero(fire_loc)
    
        if flat_fire_indices.size > 0:
            # Get 2D coordinates of 1s
            ones_indices = np.column_stack(np.unravel_index(flat_fire_indices, fire_loc.shape))

            # Compute relative positions and distances
            relative_positions_to_mid = ones_indices - midpoint
            dis_to_agent = relative_positions_to_mid + agent_dis_to_mid

            manhattan_distances = np.abs(dis_to_agent).sum(axis=1)
            nearest_idx = np.argmin(manhattan_distances)
            nearest_pos = dis_to_agent[nearest_idx]

            sel_positions_array = [round(x / self.dim, 3) for x in nearest_pos.tolist()]
        else:
            sel_positions_array = [round(x / self.dim, 3) for x in agent_dis_to_mid.tolist()]

        fire_density = round(np.sum(fire_loc)/(self.dim_monitor**2),3)
        sel_positions_array += [fire_density]

        return sel_positions_array
            

    def take_env_info(self, info):
        # reset arguments
        self.current_step = info['Current_steps']
        self._episode_steps = self.current_step

        # self.episode_num += 1
        self.cumulative_rewards = 0
        self.episode_over = False
        self.success = False
        self.fire_out = False

        # set up for baseline actions (since obs for lowlevel policy is re-constructed in env)
        self.entropies = info['Entropy_map'].copy()
        self.dis_fire_feature_map = info['Discovered_fire_maps'].copy()
        self.fire_map = info['Fire_map'].copy()

        # set up for fire propagation
        self.fire_prob = info['Fire_prob'].copy()
        self.actively_observed = info['Actively_observed'].copy()
        # self.discovered_fire = info['Discovered_fire_locs'].copy()

        self.fire_mdl = copy.deepcopy(info['Fire_mdl'])
        self.ign_points_all = info['Ign_points_all'].copy()
        self.geo_phys_info = info['Geo_phys_info'].copy()
        # self.previous_terrain_map = info['Previous_terrain_map'].copy()
        self.previous_terrain_map = None # not to be used
        self.pruned_list = info['Pruned_List'].copy()
        
        # set up agents' locations and fire locations
        self.predator_loc = np.array(info['Perception_locs'].copy())
        self.predator_capture_loc = np.array(info['Action_locs'].copy())
        self.fire_loc = info['Fire_locs'].copy()
        

    def seed(self, seed, seed_on_env):
        self.seed_on_env = seed_on_env
        if self.seed_on_env:
            self.rng = np.random.default_rng(seed)
        return

    def _fire_init(self):
        # Fire region (Color: Red (255, 0, 0))
        # The wildfire generation and propagation utilizes the FARSITE wildfire mathematical model
        # To clarify the fire state data, the state of the fire spot at each moment is stored in the dictionary list separately
        # Besides, the current fire map will also be stored as a matrix with the same size of the simulation model, which
        # reflects the fire intensity of each position on the world

        # Wildfire init parameters
        terrain_sizes = [*self.dims]
        hotspot_areas = []

        for fire in self.fire_loc:
            hotspot_areas.append([fire[0], fire[0], fire[1], fire[1]])

        avg_wind_speed = np.random.rand() * self.max_wind_speed
        avg_wind_direction = np.random.rand() * 2 * np.pi

        # Uniform fire model with default parameters
        self.fire_mdl = WildFire(terrain_sizes=terrain_sizes, hotspot_areas=hotspot_areas, num_ign_points=1,
                                 duration=self.duration, flame_angle=np.pi/3)
        self.ign_points_all = self.fire_mdl.hotspot_init()  # initialize hotspots (fire front fires)
        self.previous_terrain_map = self.ign_points_all.copy()  # initializing the starting terrain map
        self.geo_phys_info = self.fire_mdl.geo_phys_info_init(
            avg_wind_speed=avg_wind_speed, avg_wind_direction=avg_wind_direction)  # initialize geo-physical info
        self.pruned_list = []   # the pruned_List, store the pruned fire spots

    def _fast_fire_propagation(self):
        """Propagate fire one step forward according to the fire model.
        Details:
            Moving w/o spreading
        """
        # self.new_fire_front, current_geo_phys_info = self.fire_mdl.fire_propagation(
        #     self.dim, ign_points_all=self.ign_points_all, geo_phys_info=self.geo_phys_info,
        #     previous_terrain_map=self.previous_terrain_map, pruned_List=self.pruned_list)

        self.new_fire_front = self.fire_mdl.fast_fire_propagation(
            self.dim, ign_points_all=self.ign_points_all, geo_phys_info=self.geo_phys_info, pruned_List=self.pruned_list)

        # Add fire front to fire loc
        # for fire in self.new_fire_front:
        #     fire_x, fire_y = int(fire[0]), int(fire[1])

        #     if fire_x <= self.dim - 1 and fire_y <= self.dim - 1 and fire_x >= 0 and fire_y >= 0:
        #         self.fire_loc = np.concatenate((self.fire_loc, [[fire_x, fire_y]]))
        
        valid_fires, self.fire_map = filter_valid_fire_points(self.new_fire_front, self.fire_map, self.dim)

        self.fire_loc = np.concatenate((self.fire_loc, valid_fires), axis=0)

        if self.fire_loc.size > 0:
            self.fire_loc = np.unique(self.fire_loc, axis=0)
        self.nfire = self.fire_loc.shape[0]

        # Update propagation info
        if self.new_fire_front.shape[0] > 0:
            self.ign_points_all = self.new_fire_front

    def _fire_propagation(self):
        """Propagate fire one step forward according to the fire model.
        Details:
            Moving w/o spreading
        """
        self.new_fire_front, current_geo_phys_info = self.fire_mdl.fire_propagation(
            self.dim, ign_points_all=self.ign_points_all, geo_phys_info=self.geo_phys_info,
            previous_terrain_map=self.previous_terrain_map, pruned_List=self.pruned_list)

        updated_terrain_map = self.previous_terrain_map

        # Add fire front to fire loc
        for fire in self.new_fire_front:
            fire_x, fire_y = int(fire[0]), int(fire[1])

            if fire_x <= self.dim - 1 and fire_y <= self.dim - 1 and fire_x >= 0 and fire_y >= 0:
                self.fire_loc = np.concatenate((self.fire_loc, [[fire_x, fire_y]]))

        if self.fire_loc.size > 0:
            self.fire_loc = np.unique(self.fire_loc, axis=0)
        self.nfire = self.fire_loc.shape[0]

        # Update propagation info
        if self.new_fire_front.shape[0] > 0:
            self.previous_terrain_map = np.concatenate((updated_terrain_map, self.new_fire_front))  # fire map with fire decay
            self.ign_points_all = self.new_fire_front

        # This version ties fire_loc to terrain_map
        # self.fire_loc = np.unique(self.previous_terrain_map[:,:2].astype(np.int), axis=0)
        # self.nfire = self.fire_loc.shape[0]


    def _get_coordinates(self):
        idx = np.random.choice(np.prod(self.dims),(self.npredator + self.npredator_capture + self.nfire), replace=False)
        return np.vstack(np.unravel_index(idx, self.dims)).T

    def _set_grid(self):
        self.grid = np.arange(self.BASE).reshape(self.dims)
        # Padding for vision
        self.grid = np.pad(self.grid, self.vision, 'constant', constant_values=-1)
        # self.empty_bool_base_grid = self._onehot_initialization(self.grid)

    def _get_obs(self):
        self.bool_base_grid = self.empty_bool_base_grid.copy()

        for i, p in enumerate(self.predator_loc):
            self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.PREDATOR_CLASS] += 1

        for i, p in enumerate(self.predator_capture_loc):
            self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.PREDATOR_CAPTURE_CLASS] += 1

        for i, p in enumerate(self.fire_loc):
            self.bool_base_grid[p[0] + self.vision, p[1] + self.vision, self.FIRE_CLASS] += 1

        obs = []
        for p in self.predator_loc:
            slice_y = slice(p[0], p[0] + (2 * self.vision) + 1)
            slice_x = slice(p[1], p[1] + (2 * self.vision) + 1)
            obs.append(self.bool_base_grid[slice_y, slice_x])

        # 29 are concatenation of one-hot vectors including the information for the fire and predator, and also the position information of the grid
        # 10:14
        # There is also one indicating if this grid is a result of padding. There can be paddings at the edge of the grids when vision >= 1
        for p in self.predator_capture_loc:
            slice_y = slice(p[0], p[0] + (2 * self.vision) + 1)
            slice_x = slice(p[1], p[1] + (2 * self.vision) + 1)
            obs.append(self.bool_base_grid[slice_y, slice_x])
            # obs[-1][0][0][self.BASE:] = [0] * 4   # TODO: why this line here is added onto code from PCP
            obs[-1][:, :, self.BASE:] = np.zeros(shape=obs[-1][:, :, self.BASE:].shape)

        obs = np.stack(obs)
        return obs


    def _get_tensor_obs(self):
        """
        Notes: axis is initialized from the top corner. For example, (1,0) (one down, 0 right) refers to
        array([[0., 0., 0., 0., 0.],
               [1., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.],
               [0., 0., 0., 0., 0.]])
        """

        true_feature_map = self.true_feature_map.copy()

        for i in ['predator', 'predator_capture', 'fire', 'self']:
            if i == 'predator':
                for p in self.predator_loc:
                    true_feature_map[p[0], p[1], 0] += 1
            elif i== 'predator_capture':
                for p in self.predator_capture_loc:
                    true_feature_map[p[0], p[1], 1] += 1
            elif i == 'fire':
                # for p in self.fire_loc:
                # true_feature_map[p[0], p[1], 2] += 1
                true_feature_map[:, :, 2] = self.fire_map

            elif i == 'self':
                all_predator_locs = np.vstack([self.predator_loc, self.predator_capture_loc])
                for k, p in enumerate(all_predator_locs):
                    true_feature_map[p[0], p[1], 3 + k] = 1

        obs = []
        agent_counter = 0

        for p in self.predator_loc:
            sub_obs = copy.deepcopy(self.feature_map)

            if self.vision == 0:
                y_start = p[0] - self.vision
                y_end = p[0] + self.vision
                x_start = p[1] - self.vision
                x_end = p[1] + self.vision

                sub_obs[0][:,:,0] = true_feature_map[y_start, x_start, 0]
                sub_obs[0][:,:,1] = true_feature_map[y_start, x_start, 1]
                sub_obs[0][:,:,2] = true_feature_map[y_start, x_start, 2]
                sub_obs[1] = true_feature_map[:, :, 3 + agent_counter]

            elif self.vision == 1:
                y_start = p[0]  # + 1 - self.vision
                y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
                x_start = p[1]  # + 1 - self.vision
                x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1

                padded_feature_map_0 = np.pad(true_feature_map[:,:,0], self.vision, constant_values=-1)
                padded_feature_map_1 = np.pad(true_feature_map[:,:,1], self.vision, constant_values=-1)
                padded_feature_map_2 = np.pad(true_feature_map[:,:,2], self.vision, constant_values=-1)

                sub_obs[0][0] = padded_feature_map_0[y_start:y_end, x_start:x_end]
                sub_obs[0][1] = padded_feature_map_1[y_start:y_end, x_start:x_end]
                sub_obs[0][2] = padded_feature_map_2[y_start:y_end, x_start:x_end]
                sub_obs[1] = true_feature_map[:,:, 3 + agent_counter]
            else:
                # raise ValueError
                # Adds vision=2 support
                y_start = p[0]  # + 1 - self.vision
                y_end = p[0] + 2 * self.vision + 1  # + self.vision + 1 + 1
                x_start = p[1]  # + 1 - self.vision
                x_end = p[1] + 2 * self.vision + 1  # 1 + self.vision + 1

                padded_feature_map_0 = np.pad(true_feature_map[:, :, 0], self.vision, constant_values=-1)
                padded_feature_map_1 = np.pad(true_feature_map[:, :, 1], self.vision, constant_values=-1)
                padded_feature_map_2 = np.pad(true_feature_map[:, :, 2], self.vision, constant_values=-1)

                sub_obs[0][0] = padded_feature_map_0[y_start:y_end, x_start:x_end]
                sub_obs[0][1] = padded_feature_map_1[y_start:y_end, x_start:x_end]
                sub_obs[0][2] = padded_feature_map_2[y_start:y_end, x_start:x_end]
                sub_obs[1] = true_feature_map[:, :, 3 + agent_counter]

            agent_counter += 1
            obs.append(sub_obs)
        # self._discover_fire()
        self.dis_fire_feature_map = fast_discover_fire(self.dis_fire_feature_map, self.predator_loc, self.fire_loc, self.vision)
      

        # 29 are concatenation of one-hot vectors including the information for the prey and predator, and also the position information of the grid
        # 10:14
        # There is also one indicating if this grid is a result of padding. There can be paddings at the edge of the grids when vision >= 1
        for p in self.predator_capture_loc:
            sub_obs = self.feature_map.copy()
            sub_obs[1] = true_feature_map[:, :, 3 + agent_counter]
            # sub_obs[0] = -1 * np.ones_like(sub_obs[0])
            agent_counter += 1
            obs.append(sub_obs)

        # if self.enemy_comm:
        #     for p in self.prey_loc:
        #         slice_y = slice(p[0], p[0] + (2 * self.vision) + 1)
        #         slice_x = slice(p[1], p[1] + (2 * self.vision) + 1)
        #         obs.append(self.bool_base_grid[slice_y, slice_x])
        obs = np.stack(obs)

        return obs

    def fire_locs(self):
        env_grid = np.zeros((self.dim,)*2)
        env_grid[tuple(self.fire_loc.T)] = 1
        return env_grid.flatten()


    def get_state(self):
        """
        Returns the global state of the environment composed of agent coordinates, fire locations and episode step
        number.
        """
        # this is the coordinates in the world of each predator, capture and prey agents;
        state = np.vstack((self.predator_loc, self.predator_capture_loc))
        state = np.reshape(state, (-1)) # flatten

        # add environment states (fire locations and episode step number)
        state = np.append(state, self.fire_locs())
        state = np.append(state, self._episode_steps/self.episode_limit)

        # repeat global state each agent
        self.state = []
        for i in range(self.n_agents):
            self.state.append(state)

        return self.state

    def get_state_size(self):
        """
        Returns the shape of the state
        """
        state_size = (self.n_agents)*2 + self.dim**2 + 1

        return [state_size]

    def get_avail_actions(self):
        """ All actions are available"""
        avail_actions = []
        for i in range(self.n_agents):
            avail_actions.append([1]*self.naction)
        return avail_actions

    def _take_action(self, idx, act):
        if act==4: # STAY action
            return

        # Predator Capture action
        if idx >= self.predator_capture_index:
            # UP
            if act == 0 and self.grid[max(0,
                                          self.predator_capture_loc[idx - self.npredator][0] + self.vision - 1),
                                      self.predator_capture_loc[idx - self.npredator][1] + self.vision] != self.OUTSIDE_CLASS:
                self.predator_capture_loc[idx - self.npredator][0] = max(0, self.predator_capture_loc[idx - self.npredator][0] - 1)

            # RIGHT
            elif act == 1 and self.grid[self.predator_capture_loc[idx - self.npredator][0] + self.vision,
                                        min(self.dims[1] - 1,
                                            self.predator_capture_loc[idx - self.npredator][1] + self.vision + 1)] != self.OUTSIDE_CLASS:
                self.predator_capture_loc[idx - self.npredator][1] = min(self.dims[1] - 1,
                                                self.predator_capture_loc[idx - self.npredator][1] + 1)

            # DOWN
            elif act == 2 and self.grid[min(self.dims[0] - 1,
                                            self.predator_capture_loc[idx - self.npredator][0] + self.vision + 1),
                                        self.predator_capture_loc[idx - self.npredator][1] + self.vision] != self.OUTSIDE_CLASS:
                self.predator_capture_loc[idx - self.npredator][0] = min(self.dims[0] - 1,
                                                self.predator_capture_loc[idx - self.npredator][0] + 1)

            # LEFT
            elif act == 3 and self.grid[self.predator_capture_loc[idx - self.npredator][0] + self.vision,
                                        max(0,
                                            self.predator_capture_loc[idx - self.npredator][1] + self.vision - 1)] != self.OUTSIDE_CLASS:
                self.predator_capture_loc[idx - self.npredator][1] = max(0, self.predator_capture_loc[idx - self.npredator][1] - 1)

            elif act == 5:
                # put out fire
                pred_cap_loc = self.predator_capture_loc[idx - self.npredator]
                fy, fx = pred_cap_loc
                self.extinguishing[idx - self.npredator] = 1

                fire_loc_idx = np.argwhere(np.all(self.fire_loc == pred_cap_loc, axis=1))
                ign_point_idx = np.argwhere(np.all(self.ign_points_all[:,:2].astype(np.int) == pred_cap_loc, axis=1))

                if len(fire_loc_idx) + len(ign_point_idx) == 0:
                    self.false_water_drop[idx - self.npredator] = 1
                else:
                    # Use dis_fire_feature_map instead of discovered_fire list
                    if not self.dis_fire_feature_map[fy, fx]:
                        self.false_water_drop[idx - self.npredator] = 1
                    else:
                        # Proceed with extinguishing
                        self.dis_fire_feature_map[fy, fx] = 0
                        self.fire_map[fy, fx] = 0

                        if len(fire_loc_idx) > 0:
                            self.pruned_list.append([int(fy), int(fx)])
                            self.fire_extinguished[idx - self.npredator] = 1

                        if len(ign_point_idx) > 0:
                            self.fire_extinguished[idx - self.npredator] = 2

                        self.fire_loc = np.delete(self.fire_loc, fire_loc_idx, axis=0)
                        self.ign_points_all = np.delete(self.ign_points_all, ign_point_idx, axis=0)

                self.nfire = self.fire_loc.shape[0]

                if self.nfire == 0:
                    self.fire_out = True

        else:
            # UP
            if act==0 and self.grid[max(0,
                                    self.predator_loc[idx][0] + self.vision - 1),
                                    self.predator_loc[idx][1] + self.vision] != self.OUTSIDE_CLASS:
                self.predator_loc[idx][0] = max(0, self.predator_loc[idx][0]-1)

            # RIGHT
            elif act==1 and self.grid[self.predator_loc[idx][0] + self.vision,
                                    min(self.dims[1] -1,
                                        self.predator_loc[idx][1] + self.vision + 1)] != self.OUTSIDE_CLASS:
                self.predator_loc[idx][1] = min(self.dims[1]-1,
                                                self.predator_loc[idx][1]+1)

            # DOWN
            elif act==2 and self.grid[min(self.dims[0]-1,
                                        self.predator_loc[idx][0] + self.vision + 1),
                                        self.predator_loc[idx][1] + self.vision] != self.OUTSIDE_CLASS:
                self.predator_loc[idx][0] = min(self.dims[0]-1,
                                                self.predator_loc[idx][0]+1)

            # LEFT
            elif act==3 and self.grid[self.predator_loc[idx][0] + self.vision,
                                        max(0,
                                        self.predator_loc[idx][1] + self.vision - 1)] != self.OUTSIDE_CLASS:
                self.predator_loc[idx][1] = max(0, self.predator_loc[idx][1]-1)

            elif act==5:
                return

    def _get_reward(self):
        """ Calculate reward for each agent in environment based on mode.
        """
        if self.mode == 'cooperative':
            raise NotImplementedError('>>> Reward not implemented for cooperative Fire Commander')
        elif self.mode == 'competitive':
            raise NotImplementedError('>>> Reward not implemented for competitive Fire Commander')
        elif self.mode == 'mixed':
            if self.TEMP_REWARD_TYPE == 'NEG_PER_FIRE':
                reward_val = self.nfire * self.FIRE_PENALTY
                reward = np.full(self.captured_fire_index, reward_val)
            elif self.TEMP_REWARD_TYPE == 'NEG_TIMESTEP_BIG_POS_CAPTURE':
                best_extinguished_fire = np.max(self.fire_extinguished)

                if best_extinguished_fire == 1:
                    reward = np.full(self.captured_fire_index, 0)
                elif best_extinguished_fire == 2:
                    reward = np.full(self.captured_fire_index, self.CAPTURE_REWARD)
                else:
                    reward = np.full(self.captured_fire_index, self.TIMESTEP_PENALTY)
            elif self.TEMP_REWARD_TYPE == 'NEG_FALSE_DUMP_PENALTY':
                reward_val = self.nfire * self.FIRE_PENALTY
                reward = np.full(self.captured_fire_index, reward_val)

                false_drop_penalty = self.false_water_drop * self.FALSE_WATER_DROP_PENALTY
                reward[self.npredator:self.npredator + self.npredator_capture] += false_drop_penalty
            elif self.TEMP_REWARD_TYPE == 'COMBINED':
                reward = np.full(self.captured_fire_index, self.FIRE_PENALTY * self.nfire)
                best_extinguished_fire = np.max(self.fire_extinguished)

                # Set positive P reward (not activated)
                reward[:self.npredator] += self.just_discovered_source * self.DISCOVER_SOURCE_REWARD
                reward[:self.npredator] += self.just_discovered_nonsource * self.DISCOVER_NONSOURCE_REWARD

                # Set position A reward
                agents_extinguish_non_source_fire = np.array(np.where(self.fire_extinguished == 1)) + self.npredator
                agents_extinguish_source_fire = np.array(np.where(self.fire_extinguished == 2)) + self.npredator

                reward[agents_extinguish_non_source_fire] = self.NONSOURCE_CAPTURE_REWARD
                reward[agents_extinguish_source_fire] = self.CAPTURE_REWARD

                reward[self.npredator:self.npredator + self.npredator_capture] += self.false_water_drop * self.FALSE_WATER_DROP_PENALTY
        else:
            raise RuntimeError("Incorrect mode, Available modes: [cooperative|competitive|mixed]")
        
        return reward

    def reward_terminal(self):
        return np.zeros_like(self._get_reward())

    def _onehot_initialization(self, a):
        ncols = self.vocab_size
        out = np.zeros(a.shape + (ncols,), dtype=int)
        out[self._all_idx(a, axis=2)] = 1
        return out

    def _all_idx(self, idx, axis):
        grid = np.ogrid[tuple(map(slice, idx.shape))]
        grid.insert(axis, idx)
        return tuple(grid)
    
    def set_perception_location(self, perception_id, loc):
        self.predator_loc[perception_id] = loc
        
    def set_action_location(self, action_id, loc):
        self.predator_capture_loc[action_id] = loc

    def exit_render(self):
        curses.endwin()
