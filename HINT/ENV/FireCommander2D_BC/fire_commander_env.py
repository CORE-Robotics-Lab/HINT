
import curses
import copy
import random
import math

import numpy as np
import gym
from gym import spaces
from scipy.ndimage import gaussian_filter
from scipy.stats import entropy
from numba import njit, prange

from .WildFire_Simulate_Original import WildFire
from ENV.FireCommander2D_BC.render import render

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
    def __init__(self, args, rank):
        self.__version__ = "0.0.1"

        self.OUTSIDE_CLASS = 1
        self.FIRE_CLASS = 2
        self.PREDATOR_CLASS = 3
        self.PREDATOR_CAPTURE_CLASS = 4
        self.TIMESTEP_PENALTY = -0.1
        self.FALSE_WATER_DROP_PENALTY = 0.0
        self.CAPTURE_REWARD = 10
        # self.NONSOURCE_CAPTURE_REWARD = 0
        self.NONSOURCE_CAPTURE_REWARD = 10
        self.FIRE_PENALTY = -0.1
        self.DISCOVER_SOURCE_REWARD = 0
        self.DISCOVER_NONSOURCE_REWARD = 0
        self.episode_over = False
        self.win_game = False

        self.rank = rank

        self.args = args

        self.dim = args.dim
        self.npredator = args.num_P
        self.npredator_capture = args.num_A

        self.n_agents = self.npredator + self.npredator_capture

        self.nfire_start = args.nfires
        self.nfire = args.nfires
        self.predator_capture_index = self.npredator
        self.captured_fire_index = self.npredator + self.npredator_capture

        self.dims = dims = (self.dim, self.dim)
        self.fire_spread_off = args.fire_spread_off
        self.mode = args.mode
        self.stay = not args.no_stay
        self.episode_num = 0

        self.duration = args.episode_limit
        self.reward_type = args.reward_type
        self.max_wind_speed = args.max_wind_speed
        self.vision = args.vision
        self.tensor_obs = args.tensor_obs

        self.episode_limit = args.episode_limit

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

        self.BASE = (dims[0] * dims[1])
        self.binary_BASE = self.BASE.bit_length() # binarized value
        self.OUTSIDE_CLASS += self.BASE
        self.FIRE_CLASS += self.BASE
        self.PREDATOR_CLASS += self.BASE
        self.PREDATOR_CAPTURE_CLASS = self.BASE

        # Setting max vocab size for 1-hot encoding
        # self.vocab_size = 1 + 1 + self.BASE + 1 + 1
        #          predator + fire + grid + outside
        self.vocab_size = self.binary_BASE + (self.n_agents + 1 + 1) * (2*self.vision+1)**2

        if self.tensor_obs:
            self.observation_space_tens = spaces.Box(-np.inf, np.inf, shape=[self.dim, self.dim, 4])
            if self.vision == 0:
                self.feature_map = [np.zeros((1, 1, 3)), np.zeros((self.dim, self.dim, 1))]
            elif self.vision == 1:
                self.feature_map = [np.zeros((3, 3, 3)), np.zeros((self.dim, self.dim, 1))]
            else:
                self.feature_map = [np.zeros((3, 5, 5)), np.zeros((self.dim, self.dim, 1))]

            self.true_feature_map = np.zeros((self.dim, self.dim, 3 + self.npredator + self.npredator_capture))

        else:
            # Actual observation will be of the shape 1 * npredator * (2v+1) * (2v+1) * vocab_size
            self.observation_space = spaces.Box(low=0, high=1,
                                                shape=(self.vocab_size, (2 * self.vision) + 1, (2 * self.vision) + 1),
                                                dtype=int)
            
        self.just_discovered_source = np.zeros(self.npredator)
        self.just_discovered_nonsource = np.zeros(self.npredator)

        self.action_space = []
        self.observation_space = []
        self.share_observation_space = []
        for i in range(self.n_agents):
            self.action_space.append(spaces.Discrete(self.naction))
            # if i < self.npredator:
            #     self.action_space.append(spaces.Discrete(self.naction-1))
            # else:
            #     self.action_space.append(spaces.Discrete(self.naction))

            self.share_observation_space.append(self.get_state_size())

            if self.tensor_obs:
                # this is the shape of the obs array from the environment in tensor_obs; in the policy this (3,2) of arrays
                # needs to converted in states and obs in tensor format inside the policy
                self.observation_space.append([2])
            else:
                self.observation_space.append(self.get_obs_size())

        # For expert state conversion
        # set mid point of monitoring area
        self.num_monitoring_area = args.num_monitoring_area
        self.monitoring_area_mid_points, self.monitoring_range, self.dim_monitor = self.get_mid_point_of_monitoring_area(self.num_monitoring_area, self.dim)        
        
        # Fire probaility calculation
        self.fire_prob = np.full((self.dims[0], self.dims[1]), fill_value=0.1)

        # Track actually observed cells
        self.actively_observed = np.zeros((self.dims[0], self.dims[1]), dtype=bool)

        if self.args.include_time_feature:
            if self.args.simple_perception_obs:
                self.expert_state_dim_P = 1 + 2 + 2 + 1
            else:
                self.expert_state_dim_P = 1 + 2 + 2 + self.dim_monitor*self.dim_monitor
            if self.args.simple_action_obs:
                self.expert_state_dim_A = 1 + 2 + 2 + 1
            else:
                self.expert_state_dim_A = 1 + 2 + 2 + self.dim_monitor*self.dim_monitor 
        else:
            if self.args.simple_perception_obs:
                self.expert_state_dim_P = 2 + 2 + 1
            else:
                self.expert_state_dim_P = 2 + 2 + self.dim_monitor*self.dim_monitor
            if self.args.simple_action_obs:
                self.expert_state_dim_A = 2 + 2 + 1
            else:
                self.expert_state_dim_A = 2 + 2 + self.dim_monitor*self.dim_monitor

        self.log_dir = args.log_dir
        self.render_save = args.render_save
        print('Student FireCommanderMultiEnv is initialized')  


    def init_curses(self):
        self.stdscr = curses.initscr()
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_RED, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_CYAN, -1)
        curses.init_pair(4, curses.COLOR_GREEN, -1)

    def get_env_info(self):
        env_infos = {
            "perception_locs": self.predator_loc.copy(),
            "action_locs": self.predator_capture_loc.copy(),
            "fire_locs": self.fire_loc.copy(),
            "current_step": self._episode_steps,
            # "fire_model": copy.deepcopy(self.fire_mdl),
            # "geo_phys_info": self.geo_phys_info.copy(),
            # "previous_terrain_map": self.previous_terrain_map.copy(),
            # "pruned_list": self.pruned_list.copy(),
            # "ign_points_all": self.ign_points_all.copy()
        }

        return env_infos
    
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

    def step(self, action):
        """
        The agents take a step in the environment.

        Parameters
        ----------
        action : list/ndarray of length m, containing the indexes of what lever each 'm' chosen agents pulled.

        Returns
        -------
        obs, reward, episode_over, info : tuple
            obs (object) : agent observations
            state (object): agent states
            reward (float) : Ratio of Number of discrete levers pulled to total number of levers.
            episode_over (bool) : Will be true as episode length is 1
            info (dict) : diagnostic information useful for debugging.
        """
        if self.episode_over:
            raise RuntimeError("Episode is done")
        
        if self.render_save and self._episode_steps == 0:
            render(self.log_dir, self.episode_num -1, self.predator_loc, self.predator_capture_loc, self.vision, None, None, 
                    self.fire_loc, self.dis_fire_feature_map, self.ign_points_all, self.fire_prob, self.entropies, self.current_step, self.dim, 0, 0, save=self.render_save, rank=self.rank)   


        self.false_water_drop = np.zeros(self.npredator_capture)
        self.fire_extinguished = np.zeros(self.npredator_capture)   # 0 -> no fire, 1 -> normal fire, 2 -> fire source
        self.extinguishing = np.zeros(self.npredator_capture) 

        action = np.array(action).squeeze()
        action = np.atleast_1d(action)

        infos = [{} for i in range(self.n_agents)]
        dones = np.zeros((self.n_agents), dtype=bool)
        bad_transition = False

        # Take agent actions
        for i, a in enumerate(action):
            self._take_action(i, a)

        self._episode_steps += 1
        self.current_step += 1
        self.total_steps += 1

        # Propagate fire
        if not self.fire_spread_off:
            self._fast_fire_propagation()

        assert np.all(action <= self.naction), "Actions should be in the range [0,naction)."
        self.episode_over = False

        if self.tensor_obs:
            self.obs = self._get_tensor_obs()
        else:
            self.obs = self.get_obs()

        self.state = self.get_state()

        # update fire probaility based on observation and following entropy map (dor expert state conversion)
        self._entropy_map(self.obs)

        debug = {
            'predator_locs': self.predator_loc,
            'predator_capture_locs': self.predator_capture_loc,
            'fire_locs': self.fire_loc,
        }

        if self._episode_steps >= self.episode_limit:
            self.episode_over = True
            self.battles_game += 1
            self.timeouts += 1
            bad_transition = True

        reward = self._get_reward()

        

        for i in range(self.n_agents):
            infos[i] = {"battles_won": self.battles_won,
                        "battles_game": self.battles_game,
                        "battles_draw": self.timeouts,
                        "bad_transition": bad_transition,
                        "won": self.battle_won,
                        "episode_steps": self._episode_steps
                        }
            if self.episode_over:
                dones[i] = True

        self.cumulative_rewards += np.sum(reward)
        if self.render_save:
            render(self.log_dir, self.episode_num -1, self.predator_loc, self.predator_capture_loc, self.vision, None, None, 
                    self.fire_loc, self.dis_fire_feature_map, self.ign_points_all, self.fire_prob, self.entropies, self.current_step, 
                    self.dim, self.cumulative_rewards, reward, save=self.render_save, rank=self.rank)   
 

        # return self.obs, self.state, reward, dones, infos, self.get_avail_actions()
        # return self.obs, self.state, self.get_avail_actions(), reward, dones, infos
    
        return self.obs, self.state, self.get_avail_actions(), np.sum(reward), self.episode_over, self.win_game, reward
    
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

    def in_bounds(self, x, y, dim):
        return 0 <= x < dim and 0 <= y < dim

    
    def get_obs_state_with_info(self, info):
        """
        Reset the state of the environment and returns an initial observation.

        Returns
        -------
        observation (object): the initial observation of the space.
        """

        self._episode_steps = info['Current_Step']
        self.predator_loc = info['Perception_Locs'].copy()
        self.predator_capture_loc = info['Action_Locs'].copy()

        self.fire_loc = info['Fire_Locs'].copy()

        # since it does not afafect observation, it is set null list for convenience.
        # if we plan to restore environment, it should be tracked as well.
        # self.discovered_fire = []
        self.ign_points_all = np.empty((0, 2))

        assert self.tensor_obs
        self.obs = self._get_tensor_obs()

        self.state = self.get_state()

        return self.state, self.obs

    def get_stats(self):
        stats = {
            "battles_won": self.battles_won,
            "battles_game": self.battles_game,
            "battles_draw": self.timeouts,
            "win_rate": self.battles_won / self.battles_game,
            "timeouts": self.timeouts,
            "steps_taken": self.total_steps / self.battles_game, #average steps taken
        }

        return stats

    def reset(self, eval_init_states=None):
        """
        Reset the state of the environment and returns an initial observation.

        Returns
        -------
        observation (object): the initial observation of the space.
        """
        if eval_init_states is not None:
            self.eval_init_states = eval_init_states

        self._episode_steps = 0
        self.current_step = 0
        self.cumulative_rewards = 0

        self.episode_num += 1
        self.battles_won = 0
        self.battles_game = 0
        self.timeouts = 0
        self.total_steps = 0
        self.battle_won = False
        self.win_game = False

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

        # First value miht be time feature 

        self._fire_init()
        self._set_grid()

        # Fire probaility calculation (for expert conversion)
        self.fire_prob = np.full((self.dims[0], self.dims[1]), fill_value=0.1)
        # Track actually observed cells
        self.actively_observed = np.zeros((self.dims[0], self.dims[1]), dtype=bool)

        self.fire_map = fire_map_init(self.fire_map, self.fire_loc)

        # stat - like success ratio
        self.stat = dict()
        self.stat['enemy_count'] = []

        # Observation will be npredator * vision * vision ndarray
        if self.tensor_obs:
            self.obs = self._get_tensor_obs()
        else:
            self.obs = self.get_obs()
        self.state = self.get_state()

        # update fire probaility based on observation and following entropy map
        self._entropy_map(self.obs)

        return self.obs, self.state, self.get_avail_actions()
    
    def convert_to_expert_env_info(self):
        info = dict(
            Perception_locs = [],
            Action_locs = [],
            Fire_locs = self.fire_loc,
            Fire_prob = self.fire_prob,
            Actively_observed = self.actively_observed,
            Current_steps = self._episode_steps,
            # Discovered_fire_locs = self.discovered_fire,
            Discovered_fire_maps = self.dis_fire_feature_map,
            Fire_map = self.fire_map,
            Ign_points_all = self.ign_points_all,
            Entropy_map = self.entropies,
            Geo_phys_info=self.geo_phys_info,
            # Previous_terrain_map=self.previous_terrain_map, 
            Pruned_List=self.pruned_list,
            Fire_mdl = self.fire_mdl
        )

        for perception_id in range(self.npredator):
            info['Perception_locs'].append(self.predator_loc[perception_id])
            
        for action_id in range(self.npredator_capture):
            info['Action_locs'].append(self.predator_capture_loc[action_id])

        if 'het' in self.args.teacher_env:       
            state = self.preprocess_expert_state_het(info)

        return state, info, self._episode_steps
    
    def preprocess_expert_state_het(self, info):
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

    
        state_dim_P = self.expert_state_dim_P
        state_dim_A = self.expert_state_dim_A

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
    
    def get_map_for_monitoring(self, map, p, vision):
        y_start = int(p[0] - vision)  
        y_end = int(p[0] + vision + 1)  
        x_start = int(p[1] - vision) 
        x_end = int(p[1] + vision + 1)
        cropped_map = map[y_start:y_end, x_start:x_end]

        return cropped_map
    
    def get_array_for_monitoring(self, map, p, vision):
        y_start = int(p[0] - vision)  
        y_end = int(p[0] + vision + 1)  
        x_start = int(p[1] - vision) 
        x_end = int(p[1] + vision + 1)
        cropped_map = map[y_start:y_end, x_start:x_end]
        cropped_array = cropped_map.reshape(-1).tolist()

        return cropped_array
    
    def get_entropy_loc(self, entropy_loc, agent_dis_to_mid):

        rows, cols = entropy_loc.shape
        midpoint = np.array([(rows - 1) / 2, (cols - 1) / 2])

        # max_val = np.max(entropy_loc)
        # max_indices = np.argwhere(entropy_loc == max_val)

        # max_entropy_pos = max_indices[np.random.choice(len(max_indices))]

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

        # ones_indices = np.argwhere(fire_loc == 1)

        # relative_positions_to_mid = ones_indices - midpoint

        # dis_to_agent = relative_positions_to_mid + agent_dis_to_mid

        # manhattan_distances = np.sum(np.abs(dis_to_agent), axis=1)
        # sorted_indices = np.argsort(manhattan_distances)  # Indices to sort by Manhattan distance
        # sorted_positions = dis_to_agent[sorted_indices]

        # # Select defined numbers
        # if len(sorted_positions) >= 1:
        #     sel_positions = sorted_positions[:1]
        #     sel_positions_array = sel_positions.reshape(-1).tolist()
        # elif len(sorted_positions) == 0:
        #     # no fire, then assign mid point location
        #     sel_positions = agent_dis_to_mid.reshape(1,2)
        #     sel_positions_array = sel_positions.reshape(-1).tolist()
        # # else:
        # #     sel_positions = sorted_positions
        # #     deficient_count = 1 - len(sel_positions)
        # #     # Add `-1` for the missing points
        # #     sel_positions_array = sel_positions.reshape(-1).tolist() + [self.dim] * (deficient_count * 2)

        # sel_positions_array = [round(x / self.dim, 3) for x in sel_positions_array]
        # sel_positions_array += [round(np.sum(fire_loc)/(self.dim_monitor**2),3)]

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


    def seed(self, seed):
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
    
    # def _discover_fire(self):
    #     for i, p in enumerate(self.predator_loc):    
    #         for fire in self.fire_loc:
    #             # if fire in np.array(self.discovered_fire):
    #             #     continue
    #             if any(np.array_equal(fire, discovered) for discovered in self.discovered_fire):
    #                 continue

    #             if fire[0] >= p[0] - self.vision and fire[0] <= p[0] + self.vision and fire[1] >= p[1] - self.vision and fire[1] <= p[1] + self.vision:
    #                 self.discovered_fire.append(fire)

    #                 if fire in self.ign_points_all[:,:2].astype(np.int):
    #                     self.just_discovered_source[i] = 1
    #                 else:
    #                     self.just_discovered_nonsource[i] = 1

    #     self.dis_fire_feature_map = np.zeros((self.dim, self.dim))
    #     for p in self.discovered_fire:
    #         self.dis_fire_feature_map[p[0], p[1]] = 1

    # def _discover_fire(self):
    #     discovered_fire_set = set(map(tuple, self.discovered_fire))

    #     for i, p in enumerate(self.predator_loc):
    #         px, py = p    
    #         for fire in self.fire_loc:
    #             fx, fy = fire[0], fire[1]
    #             fire_tuple = (fx, fy)

    #             if fire_tuple in discovered_fire_set:
    #                 continue

    #             if abs(fx - px) <= self.vision and abs(fy - py) <= self.vision:
    #                 self.discovered_fire.append(fire)
    #                 discovered_fire_set.add(fire_tuple)

    #                 if fire_tuple in map(tuple, self.ign_points_all[:, :2].astype(int)):
    #                     self.just_discovered_source[i] = 1
    #                 else:
    #                     self.just_discovered_nonsource[i] = 1

    #     self.dis_fire_feature_map = np.zeros((self.dim, self.dim))
    #     for p in self.discovered_fire:
    #         self.dis_fire_feature_map[p[0], p[1]] = 1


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

                # Set positive P reward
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

        if self.mode == 'mixed' and self.fire_out:
            self.episode_over = True
            self.battles_won += 1
            self.battles_game += 1
            self.battle_won = True
            self.win_game = True

        # Success ratio
        if self.mode != 'competitive':
            self.stat['success'] = self.fire_out

        self.stat['enemy_count'].append(self.nfire)

        # reward = np.sum(reward)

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

    # def render(self, mode='human', close=False):
    #     grid = np.zeros(self.BASE, dtype=object).reshape(self.dims)
    #     self.stdscr.clear()

    #     for p in self.fire_loc:
    #         render_char = 'F' if np.all(self.ign_points_all[:,:2].astype(np.int) == p, axis=1) else 'f'

    #         if grid[p[0]][p[1]] != 0:
    #             grid[p[0]][p[1]] = str(grid[p[0]][p[1]]) + render_char
    #         else:
    #             grid[p[0]][p[1]] = render_char
    #         # grid[p[0]][p[1]] = render_char

    #     for p in self.predator_loc:
    #         if grid[p[0]][p[1]] != 0:
    #             grid[p[0]][p[1]] = str(grid[p[0]][p[1]]) + 'P'
    #         else:
    #             grid[p[0]][p[1]] = 'P'
    #         # grid[p[0]][p[1]] = 'P'

    #     for p in self.predator_capture_loc:
    #         if grid[p[0]][p[1]] != 0:
    #             grid[p[0]][p[1]] = str(grid[p[0]][p[1]]) + 'A'
    #         else:
    #             grid[p[0]][p[1]] = 'A'
    #         # grid[p[0]][p[1]] = 'A'

    #     screen = ''

    #     for row_num, row in enumerate(grid):
    #         for idx, item in enumerate(row):
    #             screen += str(item)
    #             if item != 0:
    #                 if 'X' in item and 'P' in item:
    #                     self.stdscr.addstr(row_num, idx * 4, item.center(3), curses.color_pair(3))
    #                 elif 'X' in item:
    #                     self.stdscr.addstr(row_num, idx * 4, item.center(3), curses.color_pair(1))
    #                 else:
    #                     self.stdscr.addstr(row_num, idx * 4, item.center(3),  curses.color_pair(2))
    #             else:
    #                 self.stdscr.addstr(row_num, idx * 4, '0'.center(3), curses.color_pair(4))
    #         # screen += '\n'

    #     self.stdscr.addstr(len(grid), 0, '\n')
    #     self.stdscr.refresh()
    #     # print(screen)

    def exit_render(self):
        curses.endwin()
