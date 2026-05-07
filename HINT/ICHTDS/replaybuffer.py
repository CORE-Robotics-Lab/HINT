import torch
import numpy as np
from Decentralized_algorithms.onpolicy.utils.util import get_shape_from_obs_space, get_shape_from_act_space
from HiTMAC.utils import check, _t2n


class ReplayBuffer(object):
    """
    Buffer to store training data.
    :param args: (argparse.Namespace) arguments containing relevant model, policy, and env information.
    :param num_agents: (int) number of agents in the env.
    :param obs_space: (gym.Space) observation space of agents.
    :param cent_obs_space: (gym.Space) centralized observation space of agents.
    :param act_space: (gym.Space) action space for agents.
    """

    def __init__(self, args, batch_size, num_agents, obs_space, cent_obs_space, act_space, exp_obs_space=None, store_graph = False):

        self.args = args
        self.batch_size = batch_size
        self.hidden_size = args.hidden_size
        self.recurrent_N = args.recurrent_N
        self.n_rollout_threads = args.n_rollout_threads
        
        # self.action_have_vision = ('Ocean' in args.env_name)
        self.action_have_vision = ('Ocean' in args.env_name or 'Fire' in self.args.env_name) # FC action agent actually does not have vison, but place holder data would be processed for simplicity 
        
        # print("Buffer, action_have_vision", self.action_have_vision)
        obs_shape = get_shape_from_obs_space(obs_space)
        share_obs_shape = get_shape_from_obs_space(cent_obs_space)
        # print('obs_shape, share_obs_shape', obs_shape, share_obs_shape) # [2] [13] in 10x10 3P2A

        if type(obs_shape[-1]) == list:
            obs_shape = obs_shape[:1]

        if type(share_obs_shape[-1]) == list:
            share_obs_shape = share_obs_shape[:1]
        ### TODOs: Must change here
        # share_obs_shape = [8]
        ###
        # print('share_obs_shape', share_obs_shape)
        self.share_obs = np.zeros((self.batch_size, self.n_rollout_threads, num_agents, *share_obs_shape),
                                   dtype=np.float32)
        # print('self.share_obs.shape', self.share_obs.shape) # (101, 1, num_agents, 2*num_agents+1)
        # print('obs_shape, share_obs_space', obs_shape, share_obs_shape) # [2] [15]

        if args.tensor_obs:
            self.obs = np.zeros((self.batch_size, self.n_rollout_threads, num_agents, *obs_shape), dtype=object)
            # print('self.obs.shape', self.obs.shape) # (101, 1, 7, 2)
            ### TODOs: currently hard coded
            # self.obs = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, 2), dtype=object)
        else:
            # self.obs = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, *obs_shape), dtype=np.float32)
            self.obs = np.zeros((self.batch_size, self.n_rollout_threads, num_agents, 2*args.vision+1, 2*args.vision+1, *obs_shape), dtype=np.float32)
            
        if store_graph:
            self.graphs = [None for _ in range(self.batch_size)]
        else:    
            self.graphs = np.zeros((self.batch_size, 1), dtype=np.int32)

        
        if args.tensor_obs:
            # hidden size of state hidden vectors: 128
            # hidden size of obs hidden vectors: 16
            self.rnn_states = np.zeros((self.batch_size + 1, self.n_rollout_threads, num_agents * 2,
                                        self.recurrent_N, 128), dtype=np.float32)

            if self.action_have_vision:
                # action agents also have vision
                self.rnn_obs = np.zeros((self.batch_size + 1, self.n_rollout_threads, num_agents * 2,
                                            self.recurrent_N, 16), dtype=np.float32)
            else:
                self.rnn_obs = np.zeros((self.batch_size + 1, self.n_rollout_threads, args.num_P * 2,
                                            self.recurrent_N, 16), dtype=np.float32)
        else:
            self.rnn_states = np.zeros((self.batch_size + 1, self.n_rollout_threads, num_agents * 2,
                                        self.recurrent_N, self.hidden_size), dtype=np.float32)
            if self.action_have_vision:
                # action agents also have vision
                self.rnn_obs = np.zeros((self.batch_size + 1, self.n_rollout_threads, num_agents * 2,
                                        self.recurrent_N, 16), dtype=np.float32)
            else:
                self.rnn_obs = np.zeros((self.batch_size + 1, self.n_rollout_threads, args.num_P * 2,
                                            self.recurrent_N, 16), dtype=np.float32)

        if act_space.__class__.__name__ == 'Discrete':
            self.available_actions = np.ones((self.batch_size + 1, self.n_rollout_threads, num_agents, act_space.n),
                                              dtype=np.float32)
        else:
            self.available_actions = None

        act_shape = get_shape_from_act_space(act_space)
        
        self.actions = np.zeros(
            (self.batch_size, self.n_rollout_threads, num_agents, act_shape), dtype=np.float32)
        
        self.action_log_probs = np.zeros(
            (self.batch_size, self.n_rollout_threads, num_agents, act_shape), dtype=np.float32)
        
        self.all_action_log_probs = np.zeros(
            (self.batch_size, self.n_rollout_threads, num_agents, act_space.n), dtype=np.float32)
        
        if self.args.use_MARWIL:
            if 'het' in self.args.model:
                self.exp_nrouting, self.exp_num_routing_target, self.exp_routing_state_dim = exp_obs_space[0].shape
                self.exp_nlogis, self.exp_num_logis_target, self.exp_logis_state_dim = exp_obs_space[1].shape
                
                self.exp_state = [np.zeros((self.batch_size, self.exp_nrouting, self.exp_num_routing_target, self.exp_routing_state_dim), dtype=np.float32),
                                  np.zeros((self.batch_size, self.exp_nlogis, self.exp_num_logis_target, self.exp_logis_state_dim), dtype=np.float32)]
                self.exp_n_step_next_state = [np.zeros((self.batch_size, self.exp_nrouting, self.exp_num_routing_target, self.exp_routing_state_dim), dtype=np.float32),
                                              np.zeros((self.batch_size, self.exp_nlogis, self.exp_num_logis_target, self.exp_logis_state_dim), dtype=np.float32)]
                
                self.exp_n_step_rewards = [None for _ in range(self.batch_size)]
            else:    
                self.exp_nrouting, self.exp_num_target, self.exp_state_dim = exp_obs_space.shape
                
                self.exp_state = np.zeros((self.batch_size, self.exp_nrouting, self.exp_num_target, self.exp_state_dim), dtype=np.float32)
                self.exp_n_step_next_state = np.zeros((self.batch_size, self.exp_nrouting, self.exp_num_target, self.exp_state_dim), dtype=np.float32)
                
                self.exp_n_step_rewards = [None for _ in range(self.batch_size)]

        if self.args.filter_exp_query:
            self.exp_success = np.zeros(self.batch_size, dtype=bool)
            
        self.masks = np.ones((self.batch_size + 1, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        self.bad_masks = np.ones_like(self.masks)
        self.active_masks = np.ones_like(self.masks)

        self.flags = np.ones(self.batch_size, dtype=bool)

        self.step = 0

    def insert(self, rnn_states_actor, rnn_obs_actor, masks, active_masks, graph):
        
        """
        Insert data into the buffer.
        :param share_obs: (argparse.Namespace) arguments containing relevant model, policy, and env information.
        :param obs: (np.ndarray) local agent observations.
        :param rnn_states_actor: (np.ndarray) RNN states for actor network. RNN states associated with the state input.
        :param rnn_obs_actor: (np.ndarray) RNN states for actor network. RNN states associated with the observation input.
        :param rnn_states_critic: (np.ndarray) RNN states for critic network.
        :param actions:(np.ndarray) actions taken by agents.
        :param action_log_probs:(np.ndarray) log probs of actions taken by agents
        :param value_preds: (np.ndarray) value function prediction at each step.
        :param rewards: (np.ndarray) reward collected at each step.
        :param masks: (np.ndarray) denotes whether the environment has terminated or not.
        :param bad_masks: (np.ndarray) action space for agents.
        :param active_masks: (np.ndarray) denotes whether an agent is active or dead in the env.
        :param available_actions: (np.ndarray) actions available to each agent. If None, all actions are available.
        """
        self.rnn_states[self.step + 1] = rnn_states_actor.copy()
        self.rnn_obs[self.step+1] = rnn_obs_actor.copy()
        self.masks[self.step + 1] = masks.copy()
        self.graphs[self.step] = graph
        
        
        if active_masks is not None:
            self.active_masks[self.step + 1] = active_masks.copy()

        self.step = (self.step + 1) % self.batch_size
        
    def after_update(self):
        """Copy last timestep data to first index. Called after update to model."""
        self.rnn_states[0] = self.rnn_states[-1].copy()
        self.rnn_obs[0] = self.rnn_obs[-1].copy()
        self.masks[0] = self.masks[-1].copy()
        self.bad_masks[0] = self.bad_masks[-1].copy()
        self.active_masks[0] = self.active_masks[-1].copy()
        if self.available_actions is not None:
            self.available_actions[0] = self.available_actions[-1].copy()

    def sample_generator(self, num_mini_batch=None, mini_batch_size=None):
        # episode_length, n_rollout_threads, num_agents = self.rewards.shape[0:3]
        # batch_size = n_rollout_threads * episode_length * num_agents
        # if mini_batch_size is None:
        #     assert batch_size >= num_mini_batch, (
        #         "PPO requires the number of processes ({}) "
        #         "* number of steps ({}) * number of agents ({}) = {} "
        #         "to be greater than or equal to the number of PPO mini batches ({})."
        #         "".format(n_rollout_threads, episode_length, num_agents,
        #                   n_rollout_threads * episode_length * num_agents,
        #                   num_mini_batch))
        #     mini_batch_size = batch_size // num_mini_batch
            
        share_obs_batch = self.share_obs[:].reshape(-1, *self.share_obs.shape[3:])
        obs_batch = self.obs[:].reshape(-1, *self.obs.shape[2:])
        rnn_states_batch = self.rnn_states[:-1].reshape(-1, 2 * (self.args.num_A + self.args.num_P), 128)
        if self.action_have_vision:
            # action agents also have vision
            rnn_obs_batch = self.rnn_obs[:-1].reshape(-1, 2 * (self.args.num_A + self.args.num_P), 16)
        else:
            rnn_obs_batch = self.rnn_obs[:-1].reshape(-1, 2 * (self.args.num_P), 16)

    
        actions_batch = self.actions.reshape(-1, self.actions.shape[-1])
        if self.available_actions is not None:
            available_actions_batch = self.available_actions[:-1].reshape(-1, self.available_actions.shape[-1])
        else:
            available_actions_batch = None
        
        masks_batch = self.masks[:-1].reshape(-1, 1)
        active_masks_batch = self.active_masks[:-1].reshape(-1, 1)
        
        yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
            masks_batch, active_masks_batch, available_actions_batch                            
        

    def random_sample_generator(self, num_mini_batch=None, mini_batch_size=None):
        """
        Yield training data for MLP policies.
        :param advantages: (np.ndarray) advantage estimates.
        :param num_mini_batch: (int) number of minibatches to split the batch into.
        :param mini_batch_size: (int) number of samples in each minibatch.
        """
        # episode_length, n_rollout_threads, num_agents = self.rewards.shape[0:3]
        batch_size = self.batch_size
        mini_batch_size = batch_size // num_mini_batch

        rand = torch.randperm(batch_size).numpy()
        sampler = [rand[i * mini_batch_size:(i + 1) * mini_batch_size] for i in range(num_mini_batch)]

        share_obs = self.share_obs[:].reshape(-1, *self.share_obs.shape[2:])
        obs = self.obs[:].reshape(-1, *self.obs.shape[2:])
        rnn_states = self.rnn_states[:-1].reshape(-1, 2 * (self.args.num_A + self.args.num_P), 128)
        if self.action_have_vision:
            # action agents also have vision
            rnn_obs = self.rnn_obs[:-1].reshape(-1, 2 * (self.args.num_A + self.args.num_P), 16)
        else:
            rnn_obs = self.rnn_obs[:-1].reshape(-1, 2 * (self.args.num_P), 16)
            
        actions = self.actions.reshape(-1, *self.actions.shape[2:])

        if self.available_actions is not None:
            available_actions = self.available_actions[:-1].reshape(-1, *self.available_actions.shape[2:])
        else:
            available_actions = None

        masks = self.masks[:-1].reshape(-1, *self.masks.shape[2:])
        active_masks = self.active_masks[:-1].reshape(-1, *self.active_masks.shape[2:])

        if self.args.use_MARWIL:
            exp_n_step_rewards = self.exp_n_step_rewards.copy()
            exp_n_step_next_state = self.exp_n_step_next_state.copy()
            exp_state = self.exp_state.copy()

        if self.args.filter_exp_query:
            exp_success = self.exp_success.copy()     

        for indices in sampler:
            # obs size [T+1 N M Dim]-->[T N M Dim]-->[T*N*M,Dim]-->[index,Dim]
            share_obs_batch = share_obs[indices].reshape(-1, share_obs.shape[2])
            obs_batch = obs[indices]
            rnn_states_batch = rnn_states[indices]
            rnn_obs_batch = rnn_obs[indices]
            actions_batch = actions[indices].reshape(-1, 1)
            if self.available_actions is not None:
                available_actions_batch = available_actions[indices].reshape(-1, available_actions.shape[2])
            else:
                available_actions_batch = None
            masks_batch = masks[indices].reshape(-1, 1)
            active_masks_batch = active_masks[indices].reshape(-1, 1)

            if self.args.use_MARWIL:
                # We couldn't process below like numpy, as these varaible contains variable length variable and dictionary
                exp_n_step_rewards_batch = [exp_n_step_rewards[i] for i in indices]
                exp_n_step_next_state_batch = exp_n_step_next_state[indices]
                exp_state_batch = exp_state[indices]
                
                if self.args.filter_exp_query:
                    exp_success_batch = exp_success[indices]

                    yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                        masks_batch, active_masks_batch, available_actions_batch,\
                        exp_n_step_rewards_batch, exp_n_step_next_state_batch, exp_state_batch, exp_success_batch
                    
                else:
                    yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                        masks_batch, active_masks_batch, available_actions_batch,\
                        exp_n_step_rewards_batch, exp_n_step_next_state_batch, exp_state_batch   


            else:
                if self.args.filter_exp_query:
                    exp_success_batch = exp_success[indices]

                    yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                        masks_batch, active_masks_batch, available_actions_batch, exp_success_batch

                else:
                    yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                        masks_batch, active_masks_batch, available_actions_batch
                    
class OffPolicyBuffer(object):
    def __init__(self, args, act_space):
        self.args = args
        self.num_agents = args.num_A + args.num_P
        self.act_space = act_space

        # self.num_high_level_steps = self.args.episode_limit // self.args.keep_teacher

    def reset_rollout_setup(self, obs, share_obs, available_actions):
        self.obs = np.array(obs)
        self.share_obs = np.array(share_obs)
        self.available_actions = np.array(available_actions)

        # self.rnn_states = np.zeros((self.num_agents * 2, self.args.recurrent_N, 128), dtype=np.float32)
        # self.rnn_obs = np.zeros((self.num_agents * 2, self.args.recurrent_N, 16), dtype=np.float32)

        self.rnn_states = np.zeros((self.num_agents * 2, 128), dtype=np.float32)
        self.rnn_obs = np.zeros((self.num_agents * 2, 16), dtype=np.float32)
        self.masks = np.ones((self.num_agents, 1), dtype=np.float32)
        self.available_actions = np.ones((self.num_agents, self.act_space.n), dtype=np.float32)

        self.step = 0

    def reset_training_setup(self):
        # self.importance_weights = np.zeros((self.num_high_level_steps, 1), dtype=np.float32)
        # self.behavior_policy_probs = np.zeros((self.num_high_level_steps, 1), dtype=np.float32)
        # self.current_policy_probs = np.zeros((self.num_high_level_steps, 1), dtype=np.float32)
        # self.rewards = np.zeros((self.num_high_level_steps, 1), dtype=np.float32)

        self.importance_weights = np.zeros((self.args.num_steps_IT, 1), dtype=np.float32)
        self.behavior_policy_probs = np.zeros((self.args.num_steps_IT, 1), dtype=np.float32)
        self.current_policy_probs = np.zeros((self.args.num_steps_IT, 1), dtype=np.float32)
        self.rewards = np.zeros((self.args.num_steps_IT, 1), dtype=np.float32)
        self.values = []
        self.entropies = []
        self.log_probs = []
        self.density = []


    def update_transitions(self, data):
        obs, share_obs, available_actions, rnn_states, rnn_obs = data
        self.obs = np.array(obs)
        self.share_obs = np.array(share_obs)
        self.available_actions = np.array(available_actions)
        self.rnn_states = rnn_states
        self.rnn_obs = rnn_obs

    def update_values_and_imporance_weights(self, step, data):
        importance_weight, behavior_policy_prob, current_policy_prob, values, entropies, log_prob, density = data
        self.importance_weights[step] = _t2n(importance_weight)
        self.behavior_policy_probs[step] = _t2n(behavior_policy_prob)
        self.current_policy_probs[step] = _t2n(current_policy_prob)
        self.values.append(values)
        self.entropies.append(entropies)
        self.log_probs.append(log_prob)
        self.density.append(density)

    def update_rewards(self, step, rewards):
        self.rewards[step] = rewards   

    def cut_off_residuals(self, step):
        self.importance_weights = self.importance_weights[:step+1]
        self.behavior_policy_probs = self.behavior_policy_probs[:step+1]
        self.current_policy_probs = self.current_policy_probs[:step+1]
        self.rewards = self.rewards[:step+1]
        
class TotalReplayBuffer(object):
    """
    Buffer to store training data.
    :param args: (argparse.Namespace) arguments containing relevant model, policy, and env information.
    :param num_agents: (int) number of agents in the env.
    :param obs_space: (gym.Space) observation space of agents.
    :param cent_obs_space: (gym.Space) centralized observation space of agents.
    :param act_space: (gym.Space) action space for agents.
    """

    def __init__(self, args, batch_size, num_agents, obs_space, cent_obs_space, act_space, exp_obs_space=None, num_threads=1):

        self.args = args
        self.batch_size = batch_size
        self.hidden_size = args.hidden_size
        self.recurrent_N = args.recurrent_N
        self.n_rollout_threads = args.n_rollout_threads
        
        # self.action_have_vision = ('Ocean' in args.env_name)
        self.action_have_vision = ('Ocean' in args.env_name or 'Fire' in self.args.env_name) # FC action agent actually does not have vison, but place holder data would be processed for simplicity 
        
        # print("Buffer, action_have_vision", self.action_have_vision)
        self.obs_shape = get_shape_from_obs_space(obs_space)
        self.share_obs_shape = get_shape_from_obs_space(cent_obs_space)
        # print('obs_shape, share_obs_shape', obs_shape, share_obs_shape) # [2] [13] in 10x10 3P2A

        if type(self.obs_shape[-1]) == list:
            self.obs_shape = self.obs_shape[:1]

        if type(self.share_obs_shape[-1]) == list:
            self.share_obs_shape = self.share_obs_shape[:1]
        
        self.num_agents = num_agents
        self.act_space = act_space
        self.num_threads = num_threads
        
        assert self.batch_size % self.num_threads == 0
        self.sub_batch_size = self.batch_size // self.num_threads
        
        self.exp_obs_space = exp_obs_space
   
        self.initialization()
            
    def initialization(self):        
        ### TODOs: Must change here
        # share_obs_shape = [8]
        ###
        # print('share_obs_shape', share_obs_shape)
        self.share_obs = np.zeros((self.batch_size, self.n_rollout_threads, self.num_agents, *self.share_obs_shape),
                                   dtype=np.float32)
        # print('self.share_obs.shape', self.share_obs.shape) # (101, 1, num_agents, 2*num_agents+1)
        # print('obs_shape, share_obs_space', obs_shape, share_obs_shape) # [2] [15]
        
        self.graphs = np.zeros((self.batch_size, 1), dtype=np.int32)

        if self.args.tensor_obs:
            self.obs = np.zeros((self.batch_size, self.n_rollout_threads, self.num_agents, *self.obs_shape), dtype=object)
            # print('self.obs.shape', self.obs.shape) # (101, 1, 7, 2)
            ### TODOs: currently hard coded
            # self.obs = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, 2), dtype=object)
        else:
            # self.obs = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, *obs_shape), dtype=np.float32)
            self.obs = np.zeros((self.batch_size, self.n_rollout_threads, self.num_agents, 2*self.args.vision+1, 2*self.args.vision+1, *self.obs_shape), dtype=np.float32)


        if self.args.tensor_obs:
            # hidden size of state hidden vectors: 128
            # hidden size of obs hidden vectors: 16
            self.rnn_states = np.zeros((self.batch_size + 1, self.n_rollout_threads, self.num_agents * 2,
                                        self.recurrent_N, 128), dtype=np.float32)

            if self.action_have_vision:
                # action agents also have vision
                self.rnn_obs = np.zeros((self.batch_size + 1, self.n_rollout_threads, self.num_agents * 2,
                                            self.recurrent_N, 16), dtype=np.float32)
            else:
                self.rnn_obs = np.zeros((self.batch_size + 1, self.n_rollout_threads, self.args.num_P * 2,
                                            self.recurrent_N, 16), dtype=np.float32)
        else:
            self.rnn_states = np.zeros((self.batch_size + 1, self.n_rollout_threads, self.num_agents * 2,
                                        self.recurrent_N, self.hidden_size), dtype=np.float32)
            if self.action_have_vision:
                # action agents also have vision
                self.rnn_obs = np.zeros((self.batch_size + 1, self.n_rollout_threads, self.num_agents * 2,
                                        self.recurrent_N, 16), dtype=np.float32)
            else:
                self.rnn_obs = np.zeros((self.batch_size + 1, self.n_rollout_threads, self.args.num_P * 2,
                                            self.recurrent_N, 16), dtype=np.float32)


        if self.act_space.__class__.__name__ == 'Discrete':
            self.available_actions = np.ones((self.batch_size + 1, self.n_rollout_threads, self.num_agents, self.act_space.n),
                                              dtype=np.float32)
        else:
            self.available_actions = None

        act_shape = get_shape_from_act_space(self.act_space)
        
        self.actions = np.zeros(
            (self.batch_size, self.n_rollout_threads, self.num_agents, act_shape), dtype=np.float32)
        
        self.action_log_probs = np.zeros(
            (self.batch_size, self.n_rollout_threads, self.num_agents, act_shape), dtype=np.float32)
        
        self.all_action_log_probs = np.zeros(
            (self.batch_size, self.n_rollout_threads, self.num_agents, self.act_space.n), dtype=np.float32)
        
        if self.args.use_MARWIL and "Ocean" in self.args.env_name:
            self.exp_nrouting, self.exp_n_target_routing, self.exp_state_dim_routing = self.exp_obs_space[0].shape
            self.exp_nlogis, self.exp_n_target_logis, self.exp_state_dim_logis = self.exp_obs_space[1].shape
            
            self.exp_state_routing = np.zeros((self.batch_size, self.exp_nrouting, self.exp_n_target_routing, self.exp_state_dim_routing), dtype=np.float32)
            self.exp_n_step_next_state_routing = np.zeros((self.batch_size, self.exp_nrouting, self.exp_n_target_routing, self.exp_state_dim_routing), dtype=np.float32)

            self.exp_state_logis = np.zeros((self.batch_size, self.exp_nlogis, self.exp_n_target_logis, self.exp_state_dim_logis), dtype=np.float32)
            self.exp_n_step_next_state_logis = np.zeros((self.batch_size,  self.exp_nlogis, self.exp_n_target_logis, self.exp_state_dim_logis), dtype=np.float32)
            
            self.exp_n_step_rewards = [None for _ in range(self.batch_size)]

        if self.args.filter_exp_query:
            self.exp_success = np.zeros(self.batch_size, dtype=bool)
            
        self.masks = np.ones((self.batch_size + 1, self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        self.bad_masks = np.ones_like(self.masks)
        self.active_masks = np.ones_like(self.masks)

        self.flags = np.ones(self.batch_size, dtype=bool)
        

        self.step = 0

        
    def insert_sub_buffer(self, sub_buffer, sub_buffer_id):
        self.share_obs[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.share_obs[:].copy()
        self.obs[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.obs[:].copy()
        
        
        self.rnn_states[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.rnn_states[:-1].copy()
        self.rnn_obs[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.rnn_obs[:-1].copy()

        self.available_actions[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.available_actions[:-1].copy()
        self.actions[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.actions[:].copy()
        
        if self.args.filter_exp_query:
            self.exp_success[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_success[:].copy()
        
        
        self.masks[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.masks[:-1].copy()
        self.bad_masks[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.bad_masks[:-1].copy()
        self.active_masks[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.active_masks[:-1].copy()
        
        self.graphs[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.graphs
        
        if self.args.use_MARWIL and "Ocean" in self.args.env_name:
            self.exp_state_routing[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_state_routing[:].copy()
            self.exp_n_step_next_state_routing[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_n_step_next_state_routing[:].copy()
            self.exp_state_logis[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_state_logis[:].copy()
            self.exp_n_step_next_state_logis[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_n_step_next_state_logis[:].copy()
            
            self.exp_n_step_rewards[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_n_step_rewards
        
        
    
    # def insert_sub_buffer(self, sub_buffer, sub_buffer_id):
    #     self.share_obs[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.share_obs[:]
    #     self.obs[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.obs[:]
        
    #     if self.args.use_LSTM:
    #         self.rnn_states[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.rnn_states[:-1]
    #         self.rnn_obs[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.rnn_obs[:-1]

    #     self.available_actions[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.available_actions[:-1]
    #     self.actions[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.actions[:]
        
    #     if self.args.filter_exp_query:
    #         self.exp_success[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_success[:]
        
        
    #     self.masks[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.masks[:-1]
    #     self.bad_masks[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.bad_masks[:-1]
    #     self.active_masks[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.active_masks[:-1]
        
    #     if self.args.use_MARWIL:
    #         self.exp_state[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_state[:]
    #         self.exp_n_step_next_state[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_n_step_next_state[:]
    #         self.exp_n_step_rewards[sub_buffer_id * self.sub_batch_size:(sub_buffer_id+1) * self.sub_batch_size] = sub_buffer.exp_n_step_rewards
        
            
    

    def random_sample_generator(self, num_mini_batch=None, mini_batch_size=None):
        """
        Yield training data for MLP policies.
        :param advantages: (np.ndarray) advantage estimates.
        :param num_mini_batch: (int) number of minibatches to split the batch into.
        :param mini_batch_size: (int) number of samples in each minibatch.
        """
        # episode_length, n_rollout_threads, num_agents = self.rewards.shape[0:3]
        batch_size = self.batch_size
        mini_batch_size = batch_size // num_mini_batch

        rand = torch.randperm(batch_size).numpy()
        sampler = [rand[i * mini_batch_size:(i + 1) * mini_batch_size] for i in range(num_mini_batch)]

        share_obs = self.share_obs[:].reshape(-1, *self.share_obs.shape[2:])
        obs = self.obs[:].reshape(-1, *self.obs.shape[2:])
        rnn_states = self.rnn_states[:-1].reshape(-1, 2 * (self.args.num_A + self.args.num_P), 128)
        if self.action_have_vision:
            # action agents also have vision
            rnn_obs = self.rnn_obs[:-1].reshape(-1, 2 * (self.args.num_A + self.args.num_P), 16)
        else:
            rnn_obs = self.rnn_obs[:-1].reshape(-1, 2 * (self.args.num_P), 16)
            
        actions = self.actions.reshape(-1, *self.actions.shape[2:])

        if self.available_actions is not None:
            available_actions = self.available_actions[:-1].reshape(-1, *self.available_actions.shape[2:])
        else:
            available_actions = None

        masks = self.masks[:-1].reshape(-1, *self.masks.shape[2:])
        active_masks = self.active_masks[:-1].reshape(-1, *self.active_masks.shape[2:])
        
        graphs = self.graphs

        if self.args.use_MARWIL and "Ocean" in self.args.env_name:
            exp_n_step_rewards = self.exp_n_step_rewards.copy()
            exp_n_step_next_state = self.exp_n_step_next_state.copy()
            exp_state = self.exp_state.copy()

        if self.args.filter_exp_query:
            exp_success = self.exp_success.copy()  

        for indices in sampler:
            # obs size [T+1 N M Dim]-->[T N M Dim]-->[T*N*M,Dim]-->[index,Dim]
            share_obs_batch = share_obs[indices].reshape(-1, share_obs.shape[2])
            obs_batch = obs[indices]
            rnn_states_batch = rnn_states[indices]
            rnn_obs_batch = rnn_obs[indices]
            actions_batch = actions[indices].reshape(-1, 1)
            if self.available_actions is not None:
                available_actions_batch = available_actions[indices].reshape(-1, available_actions.shape[2])
            else:
                available_actions_batch = None
            masks_batch = masks[indices].reshape(-1, 1)
            active_masks_batch = active_masks[indices].reshape(-1, 1)
            
            graphs_batch = graphs[indices]

            if self.args.use_MARWIL and "Ocean" in self.args.env_name:
                # We couldn't process below like numpy, as these varaible contains variable length variable and dictionary
                exp_n_step_rewards_batch = [exp_n_step_rewards[i] for i in indices]
                exp_n_step_next_state_batch = exp_n_step_next_state[indices]
                exp_state_batch = exp_state[indices]
                
                if self.args.filter_exp_query:
                    exp_success_batch = exp_success[indices]

                    yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                        masks_batch, active_masks_batch, available_actions_batch,\
                        exp_n_step_rewards_batch, exp_n_step_next_state_batch, exp_state_batch, exp_success_batch, graphs_batch
                    
                else:
                    yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                        masks_batch, active_masks_batch, available_actions_batch,\
                        exp_n_step_rewards_batch, exp_n_step_next_state_batch, exp_state_batch, graphs_batch


            else:
                if self.args.filter_exp_query:
                    exp_success_batch = exp_success[indices]

                    yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                        masks_batch, active_masks_batch, available_actions_batch, exp_success_batch, graphs_batch

                else:
                    yield share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch, actions_batch,\
                        masks_batch, active_masks_batch, available_actions_batch, graphs_batch





                    