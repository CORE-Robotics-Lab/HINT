
import torch
import numpy as np
from ICHTDS.replaybuffer import OffPolicyBuffer
from HiTMAC.utils import check, _t2n, loadObject 
import itertools
import os
from torch.autograd import Variable
import joblib
import time
import pickle
from ICHTDS.build_graph import build_graph
from numba import njit
from HiTMAC.vae_model import GaussianVAE
from HiTMAC.utils import ensure_shared_grads

# @njit(fastmath=True)
# def fast_evaluate_density(scaled_dataset, scaled_points, weights, n, m):
#     result = np.zeros((m,), dtype=np.float32)
#     for i in range(m):  # Use prange for parallel execution
#         diff = scaled_dataset - scaled_points[:, i]
#         energy = np.sum(diff * diff, axis=0) / 2.0  # Use np.sum()
#         result[i] = np.sum(np.exp(-energy) * weights)  # Use np.exp()

#     return result

class Off_Policy_Direct_Player(object):
    def __init__(self, args, exp_shared_policy, exp_low_level_policy, exp_optimizer, exp_params, policy, exp_env, env, exp_indi_policy, KDE_dict, PCA_dict):
        self.args = args
        
        self.exp_low_level_policy = exp_low_level_policy
        self.exp_optimizer = exp_optimizer
        self.policy = policy
        self.exp_env = exp_env
        self.env = env
        self.off_buffer = OffPolicyBuffer(self.args, self.env.action_space[0])
        self.interval = self.args.keep_teacher
        self.done = True
        self.id = None
        self.dim_action = 1 # discrete actions
        self.exp_params = exp_params

        self.off_policy_rollout_mark_limit = self.args.off_policy_rollout_mark_limit
        
        if self.args.use_Async_Training:
            self.exp_shared_policy = exp_shared_policy
            self.exp_policy = exp_indi_policy
        else:
            self.exp_policy = exp_shared_policy

        self.clip_rho_threshold = self.args.clip_rho_threshold
        self.clip_pg_rho_threshold = self.args.clip_pg_rho_threshold
        self.gamma = self.args.gamma_off_policy

        ######
        self.gae_tau = 0.9
        ######

        self.info = {}
        self.prev_itraj = -1

        assert not (self.args.use_teacher_distribution_obs and self.args.use_teacher_distribution_state)
        self.KDE_dict = KDE_dict
        self.PCA_dict = PCA_dict

        # if args.use_context_filter:
        #     self.context_model = GaussianVAE(args.lstm_out, args.context_dim, args.device_cpu)
        #     saved_state = torch.load(
        #                 args.context_model_dir,
        #                 map_location=lambda storage, loc: storage)
        #     self.context_model.load_state_dict(saved_state, strict=False)
        # else:
        #     self.context_model = None

        # with open("evaluation_0210/latent/KDE.pkl", "rb") as f:
        #     self.KDE_dict = pickle.load(f)
        # with open("evaluation_0210/latent/PCA.pkl", "rb") as f:
        #     self.PCA_dict = pickle.load(f)
        # with open("evaluation_0210/latent/KDE_fast.pkl", "rb") as f:
        #     self.KDE_fast_dict = pickle.load(f)


        ###########
        # self.reducer_P = joblib.load(os.path.join("evaluation_0210", "pca_reducer_P.pkl"))
        # self.reducer_A = joblib.load(os.path.join("evaluation_0210", "pca_reducer_A.pkl"))
        # if self.args.off_policy_debug: 
        #     # with open("evaluation_0210/latent/KDE.pkl", "rb") as f:
        #     #     self.KDE_dict = pickle.load(f)
        #     # with open("evaluation_0210/latent/PCA.pkl", "rb") as f:
        #     #     self.PCA_dict = pickle.load(f)

        #     with open("evaluation_0210/raw/KDE.pkl", "rb") as f:
        #         self.KDE_raw_dict = pickle.load(f)
        #     with open("evaluation_0210/raw/PCA.pkl", "rb") as f:
        #         self.PCA_raw_dict = pickle.load(f)
        ###########

    def reset_direct(self, sub_optimal_traj, sub_optimal_step):
        self.exp_policy.train()
        self.policy.actor.eval()

        self.exp_current_step = 0

        if sub_optimal_traj != self.prev_itraj:
            self.tau = self.load_trajectory(sub_optimal_traj)
            if "Ocean" in self.args.env_name:
                self.get_initiation_info()
            self.prev_itraj = sub_optimal_traj   

        _, _ = self.exp_env.reset()
        if "Ocean" in self.args.env_name:
            off_obs, off_share_obs, off_available_actions = self.env.reset_with_initiation_prior(self.info)
            self.env.out_of_fuel_end = self.args.out_of_fuel_episode_end # It might be false
        elif "Fire" in self.args.env_name:
            off_obs, off_share_obs, off_available_actions = self.env.reset()

        self.exp_env.keep = self.args.keep_teacher
        

        # self.off_mark_low, self.off_mark_high = self.get_off_policy_remark(self.args.off_policy_rollout_mark_limit)
        self.off_mark_low = sub_optimal_step
        # self.off_mark_low = 0
        self.off_buffer.reset_rollout_setup(off_obs, off_share_obs, off_available_actions)
        self.off_buffer.reset_training_setup()

        self.exp_state, self.exp_info, _ = self.env.convert_to_expert_env_info()
    
    def reset(self):
        self.exp_policy.train()
        self.policy.actor.eval()

        self.exp_current_step = 0

        _, _ = self.exp_env.reset()
        off_obs, off_share_obs, off_available_actions = self.env.reset()
        self.exp_env.keep = self.args.keep_teacher

        if "Ocean" in self.args.env_name:
            self.env.out_of_fuel_end = self.args.out_of_fuel_episode_end # It might be false

        self.off_mark_low, self.off_mark_high = self.get_off_policy_remark(self.off_policy_rollout_mark_limit)
        # self.off_mark_low = 0
        self.off_buffer.reset_rollout_setup(off_obs, off_share_obs, off_available_actions)
        self.off_buffer.reset_training_setup()

        self.exp_state, self.exp_info, _ = self.env.convert_to_expert_env_info()
    
    def load_trajectory(self, itraj):
        fname = '{}/trajectory_{}.pkl'.format(self.args.data_collect_dir, itraj)
        tau = loadObject(fname)
        return tau

    def get_initiation_info(self):
        self.info['Wave_init_info'] = self.tau["Wave_Init_Info"]
        self.info["Routing_Locs"] = self.tau["Routing_Locs"][0]
        self.info["Logistic_Locs"] = self.tau["Logistic_Locs"][0]
        
        self.info['Dest_pos'] = self.tau["Dest_Pos"]
        self.info['Agentwise_dest_id'] = self.tau["Agentwise_Dest_Id"]

    def run(self):
        if self.args.use_Async_Training:
            self.exp_policy.train()
            self.policy.actor.eval()
            self.exp_policy.load_state_dict(self.exp_shared_policy.state_dict())
        else:
            self.exp_policy.train()
            self.policy.actor.eval()

        #################
        if self.args.off_policy_debug: 
            self.env.log_dir = self.args.log_dir + f"/pseudo_off_policy/thread_{self.id}"
            if not os.path.exists(self.env.log_dir):
                os.makedirs(self.env.log_dir) 
            self.env.render_save = True

            self.exp_env.log_dir = self.args.log_dir + f"/pseudo_off_policy/thread_{self.id}"
            if not os.path.exists(self.exp_env.log_dir):
                os.makedirs(self.exp_env.log_dir) 
            self.exp_env.render_save = True
        #################

        # perform pseudo off-policy rollouts
        for h_i in range(self.args.num_steps_IT):
            off_policy_flag = self.check_off_policy_rollout()

            rewards = 0
            if off_policy_flag:
                for l_i in range(self.args.keep_teacher):
                    off_actions, off_action_log_probs, rnn_states, rnn_obs, off_all_action_log_probs, *others \
                        = self.policy.get_actions_bc(self.off_buffer.share_obs,
                                                     self.off_buffer.obs,
                                                     self.off_buffer.rnn_states,
                                                     self.off_buffer.rnn_obs,
                                                     self.off_buffer.masks,
                                                     self.off_buffer.available_actions,
                                                     deterministic=True)
                    
                    off_action_probs = torch.exp(off_action_log_probs)

                    if l_i == 0:
                        data = self.get_importance_weights(off_actions, off_action_probs)
                        self.off_buffer.update_values_and_imporance_weights(h_i, data)
                    
                    off_actions = np.array(_t2n(off_actions))
                    off_action_log_probs = np.array(_t2n(off_action_log_probs))
                    rnn_states = np.array(_t2n(rnn_states))
                    rnn_obs = np.array(_t2n(rnn_obs))
                    off_all_action_log_probs = np.array(_t2n(off_all_action_log_probs))

                    ######
                    # self.env.render_save = True
                    ######

                    obs, share_obs, available_actions, reward, self.done, success, fr_rewards = self.env.step(off_actions)
                    rewards += reward

                    data = obs, share_obs, available_actions, rnn_states, rnn_obs
                    self.off_buffer.update_transitions(data)

                    self.exp_current_step += 1

                    if not self.check_off_policy_rollout():
                        break
                    
                    if self.done:  
                        break

                self.exp_state, self.exp_info, current_step = self.env.convert_to_expert_env_info()
                self.exp_env.take_env_info(self.exp_info)
                assert current_step == self.exp_current_step    

                self.off_buffer.update_rewards(h_i, rewards)                   
            else:
                # if self.previous_step_off_policy:
                #     self.exp_state, exp_info, current_step = self.env.convert_to_expert_env_info()
                #     self.exp_env.take_env_info(exp_info)
                #     assert current_step == self.exp_current_step

                if isinstance(self.exp_state, list):
                    self.exp_state = [torch.from_numpy(np.array(self.exp_state[0])).float().to(self.args.device_cpu),
                                      torch.from_numpy(np.array(self.exp_state[1])).float().to(self.args.device_cpu)]            
                else:
                    self.exp_state = check(self.exp_state).to(dtype=torch.float32, device=self.args.device_cpu)
                    
                
                values, actions, entropies, log_probs, all_log_probs = self.exp_policy(self.exp_state)
                # values, actions, entropies, log_probs, all_log_probs = self.exp_policy(self.exp_state, True)
                
                #####################################
                # if self.args.off_policy_debug:
                #     self.log_debug(log_probs, actions, values) 
                #####################################
                    
                if "Ocean" in self.args.env_name and self.args.use_teacher_distribution_obs:
                    feat_P_1 = self.PCA_dict["P_1"].transform(self.exp_policy.exp_features_P_1)
                    feat_P_2 = self.PCA_dict["P_2"].transform(self.exp_policy.exp_features_P_2)
                    feat_A = self.PCA_dict["A"].transform(self.exp_policy.exp_features_A)

                    # t0 = time.time()
                    # d_P_1 = self.KDE_dict["P_1"](feat_P_1.T).reshape(self.exp_policy.num_agents_P,self.exp_policy.num_agents_A,1)
                    # # t1 = time.time() - t0
                    # t2 = time.time()
                    # a = np.exp(self.KDE_fast_dict["P_1"].score_samples(feat_P_1))
                    # # d_p_1_ = self.evaluate_density(self.KDE_dict["P_1"], feat_P_1.T)
                    
                    # t3 = time.time() - t2

                    d_P_1 = self.KDE_dict["P_1"](feat_P_1.T).reshape(self.exp_policy.num_agents_P,self.exp_policy.num_agents_A,1)
                    d_P_2 = self.KDE_dict["P_2"](feat_P_2.T).reshape(self.exp_policy.num_agents_P,self.args.num_dest,1)
                    d_P = np.concatenate((d_P_1, d_P_2), axis=1)
                    d_P = d_P.reshape(self.exp_policy.num_agents_P*(self.exp_policy.num_agents_A+self.args.num_dest), -1)
                    d_A = self.KDE_dict["A"](feat_A.T).reshape(-1,1)

                    density = np.vstack((d_P,d_A))

                    density = check(density).to(dtype=torch.float32, device=self.args.device_cpu)
                elif "Ocean" in self.args.env_name and self.args.use_teacher_distribution_state:
                    feat_global= self.PCA_dict["global"].transform(self.exp_policy.exp_global_feature)
                    density = self.KDE_dict["global"](feat_global.T)
                    density = check(density).to(dtype=torch.float32, device=self.args.device_cpu)
                else:
                    density = None

                self.off_buffer.update_values_and_imporance_weights(h_i, (torch.tensor(1), torch.tensor(1), torch.tensor(1), 
                                                                          values, entropies, log_probs, density))
                
                # should check for debugging 
                assert self.exp_env.keep == self.args.keep_teacher

                ######
                # self.exp_env.render_save = True
                ######

                if self.args.use_augmented_reward_with_student:
                    with torch.no_grad():
                        reward_student_sum = 0
                        num_agents = self.args.num_A + self.args.num_P
                        act_space = self.env.action_space[0]
                        graph = build_graph(self.args, self.args.device_cpu)
                        
                        obs, share_obs, available_actions = self.env.take_env_info(self.exp_info)
                        rnn_states = np.zeros((num_agents * 2, self.args.recurrent_N, 128), dtype=np.float32)
                        rnn_obs = np.zeros((num_agents * 2, self.args.recurrent_N, 16), dtype=np.float32)
                        masks = np.ones((num_agents, 1), dtype=np.float32)
                        available_actions = np.ones((num_agents, act_space.n), dtype=np.float32)

                        for step in range(self.exp_env.keep):
                            self.policy.actor.eval()
                            g = graph.build_hetgraph(share_obs)
                            student_actions, _, rnn_states, rnn_obs, _, *others = self.policy.actor(obs, None, rnn_states, 
                                                           rnn_obs, masks, available_actions, 
                                                           deterministic=True, graph=g)

                            rnn_states = np.array(_t2n(rnn_states))
                            rnn_obs = np.array(_t2n(rnn_obs))
                            student_actions = np.array(_t2n(student_actions))
                            
                            obs, share_obs, _, reward_student, done_student, success, _ = self.env.step(student_actions)
                            reward_student_sum += reward_student

                            if done_student:
                                break
                        
                        reward_student_sum = reward_student_sum * self.args.student_reward_coefficient

                self.exp_state, rewards, self.done, self.exp_info, _ = self.exp_env.step(actions)

                self.exp_current_step = self.exp_info['Current_steps']
                if self.args.use_augmented_reward_with_student:
                    rewards += reward_student_sum
                self.off_buffer.update_rewards(h_i, rewards)

                # self.previous_step_off_policy = False
                # self.previous_step_on_policy = True

            if self.done:  
                break

        self.off_buffer.cut_off_residuals(h_i)

    def evaluate_density(self, KDE, points):
        points = np.atleast_2d(np.asarray(points))

        d, m = points.shape
        if d != KDE.d:
            if d == 1 and m == KDE.d:
                # points was passed in as a row vector
                points = np.reshape(points, (KDE.d, 1))
                m = 1
            else:
                msg = "points have dimension %s, dataset has dimension %s" % (d,KDE.d)
                raise ValueError(msg)

        result = np.zeros((m,), dtype=float)

        whitening = np.linalg.cholesky(KDE.inv_cov)
        scaled_dataset = np.dot(whitening, KDE.dataset)
        scaled_points = np.dot(whitening, points)

        if m >= KDE.n:
            # there are more points than data, so loop over data
            for i in range(KDE.n):
                diff = scaled_dataset[:, i, np.newaxis] - scaled_points
                energy = sum(diff * diff, axis=0) / 2.0
                result += KDE.weights[i]*np.exp(-energy)
        else:
            # t0 = time.time()
            # loop over points
            for i in range(m):
                diff = scaled_dataset - scaled_points[:, i, np.newaxis]
                energy = np.sum(diff * diff, axis=0) / 2.0
                result[i] = np.sum(np.exp(-energy)*KDE.weights, axis=0)

            # t1 = time.time() - t0
            # t2 = time.time()
            # result_1 = fast_evaluate_density(scaled_dataset, scaled_points.reshape(scaled_points.shape[0], scaled_points.shape[1], 1), KDE.weights, KDE.n, m)
            # t3 = time.time() - t2
        result = result / KDE._norm_factor

        return result

    def train(self):    
        loss_dict = self.optimize()
        self.off_buffer.reset_training_setup()

        return loss_dict
    
    def optimize(self):
        bootstrap_value = torch.zeros(len(self.off_buffer.rewards[0])).to(self.args.device_cpu)
        if not self.done:
            # predict value
            if isinstance(self.exp_state, list):
                state = [torch.from_numpy(np.array(self.exp_state[0])).float().to(self.args.device_cpu),
                         torch.from_numpy(np.array(self.exp_state[1])).float().to(self.args.device_cpu)]            
            else:
                state = check(self.exp_state).to(dtype=torch.float32, device=self.args.device_cpu)
            
            value_multi, *others = self.exp_policy(state)
            for i in range(len(self.off_buffer.rewards[0])):  # num_agent
                bootstrap_value = value_multi.data

        batch_size = len(self.off_buffer.entropies[0][0])
        policy_loss = torch.zeros(batch_size, 1).to(self.args.device_cpu)
        value_loss = torch.zeros(1, 1).to(self.args.device_cpu)
        entropies = torch.zeros(batch_size, self.dim_action).to(self.args.device_cpu)
        w_entropies = float(self.args.pseudo_off_policy_entropy)

        rhos = check(self.off_buffer.importance_weights).to(dtype=torch.float32, device=self.args.device_cpu)
        clipped_rhos = torch.clamp_max(rhos, self.clip_rho_threshold)
        cs = torch.clamp_max(rhos, 1.0)
        rewards = check(self.off_buffer.rewards).to(dtype=torch.float32, device=self.args.device_cpu)
        values = torch.stack(self.off_buffer.values).to(dtype=torch.float32, device=self.args.device_cpu)
        bootstrap_value = check(bootstrap_value).to(dtype=torch.float32, device=self.args.device_cpu)

        values_t_plus_1 = torch.cat(
            [values[1:], torch.unsqueeze(bootstrap_value, 0)], dim=0
            )
        
        deltas = clipped_rhos * (rewards + self.gamma * values_t_plus_1 - values)

        vs_minus_v_xs = [torch.zeros_like(bootstrap_value)]

        for i in reversed(range(len(rewards))):
            discount_t, c_t, delta_t = self.gamma, cs[i], deltas[i]
            vs_minus_v_xs.append(delta_t + discount_t * c_t * vs_minus_v_xs[-1])
        vs_minus_v_xs = torch.stack(vs_minus_v_xs[1:])
        # Reverse the results back to original order.
        vs_minus_v_xs = torch.flip(vs_minus_v_xs, dims=[0])
        # Add V(x_s) to get v_s.
        vs = vs_minus_v_xs + values

        # Advantage for policy gradient.
        vs_t_plus_1 = torch.cat([vs[1:], torch.unsqueeze(bootstrap_value, 0)], dim=0)
        
        clipped_pg_rhos = torch.clamp_max(rhos, self.clip_pg_rho_threshold)
        pg_advantages = clipped_pg_rhos * (rewards + self.gamma * vs_t_plus_1 - values)


        vs = vs.detach()
        pg_advantages = pg_advantages.detach()


        ############
        advantages = rewards + self.gamma * vs_t_plus_1 - values
        gae = torch.zeros_like(advantages)
        gae_sum = 0
        for t in reversed(range(len(advantages))):
            gae_sum = advantages[t] + self.gamma * self.gae_tau * gae_sum
            gae[t] = gae_sum
        gae = clipped_pg_rhos * gae
        gae = gae.detach()
        
        pg_advantages = gae
        ############

        # The baseline loss.
        delta = (values - vs) 
        value_loss = 0.5 * torch.sum(torch.pow(delta, 2.0))

        if self.args.use_teacher_distribution_obs or self.args.use_teacher_distribution_state:
            for i in range(len(self.off_buffer.rewards)):
                scale = torch.exp(-self.off_buffer.density[i]/self.args.density_boundary)
                policy_loss = policy_loss - \
                    (self.off_buffer.log_probs[i] * scale * pg_advantages[i]) - \
                    (w_entropies * self.off_buffer.entropies[i])
                entropies += self.off_buffer.entropies[i].mean()
        else:
            for i in range(len(self.off_buffer.rewards)):
                policy_loss = policy_loss - \
                    (self.off_buffer.log_probs[i] * pg_advantages[i]) - \
                    (w_entropies * self.off_buffer.entropies[i])
                entropies += self.off_buffer.entropies[i].mean()

        # a = len(self.rewards)
        policy_loss = policy_loss / len(self.off_buffer.rewards)    
        value_loss = value_loss / len(self.off_buffer.rewards)

        ############
        # policy_loss = policy_loss * 0.5
        # value_loss = value_loss * 0.5
        ############


        self.exp_policy.zero_grad()

        loss = policy_loss.sum() + 0.5 * value_loss.sum()

        if loss.requires_grad:
            if self.args.use_Async_Training:
                loss.backward(retain_graph=True)
                torch.nn.utils.clip_grad_norm_(self.exp_params, self.args.teacher_max_norm)        
                ensure_shared_grads(self.exp_policy, self.exp_shared_policy, self.args.device_cpu, self.args.device_cpu)    
                self.exp_optimizer.step()  
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.exp_params, self.args.teacher_max_norm)  

        loss_dict = {
                "exp_policy_loss": policy_loss.sum().detach().item(),
                "exp_value_loss": value_loss.sum().detach().item(),
                "exp_entropies":entropies.detach().item()
            }

        return loss_dict
         

    def get_off_policy_remark(self, mark):
        step_size = self.interval
        max = mark
        min = 0

        num_steps = (max- min) // step_size # exclude final steps
        random_step = np.random.randint(1, num_steps)
        random_integer = min + random_step * step_size

        return random_integer, random_step
    
    
    def check_off_policy_rollout(self):
        if self.exp_current_step < self.off_mark_low:
            return True
        else:
            return False
        
        
   
    def get_importance_weights(self, off_actions, off_action_probs):

        off_policy_prob = torch.prod(off_action_probs)
        dummy_exp_state, dummy_exp_info, dummy_current_step = self.env.convert_to_expert_env_info()
        assert dummy_current_step == self.exp_current_step

        if self.args.reward_structure == 'sparse':
            dummy_exp_state_P = check(dummy_exp_state).to(dtype=torch.float32, device=self.args.device_cpu)
            values, on_actions, entropies, log_probs, on_all_log_probs_P = self.exp_policy(dummy_exp_state_P)

            num_agents_P, num_targets_P, _ = on_actions.shape
            num_agents_A, num_targets_A = num_targets_P - 1, num_agents_P

            action_probabilities = {key: [] for key in range(num_agents_P + num_agents_A)}

            on_all_log_probs_A = on_all_log_probs_P.reshape(num_agents_P, num_targets_P, -1).transpose(0, 1)[:-1,:,:].reshape(num_agents_A * num_targets_A, -1)
            dummy_exp_state_A = dummy_exp_state_P.transpose(0, 1)[:-1,:,:]

            for i in range(num_agents_P):
                on_all_log_probs_agent_i = on_all_log_probs_P[i*num_targets_P:(i+1)*num_targets_P,:]
                for agent_goal_i in itertools.product([0, 1], repeat = num_targets_P):
                    
                    agent_goal_tensor = torch.tensor(agent_goal_i).unsqueeze(1).to(device=self.args.device_cpu)
                    on_log_prob_agent_i = on_all_log_probs_agent_i.gather(1, agent_goal_tensor)

                    on_policy_prob_agent_i = torch.exp(on_log_prob_agent_i)

                    dummy_exp_state_agent_i = dummy_exp_state_P[i,:,:]

                    tmp = []
                    for goal_ij, goal in enumerate(agent_goal_i):
                        if goal:
                            tmp.append(dummy_exp_state_agent_i[goal_ij].tolist())
                    
                    target = np.zeros((1, num_targets_P, dummy_exp_state_P.shape[2]))
                    if len(tmp) != 0:
                        target[0, :len(tmp)] = tmp

                    null_target = np.zeros((1, num_targets_A, dummy_exp_state_A.shape[2])) # place holder

                    _, _, _, _, all_action_log_probs_agent = self.exp_low_level_policy([torch.from_numpy(target).float().to(self.args.device_cpu),
                                                                                      torch.from_numpy(null_target).float().to(self.args.device_cpu)],
                                                                                      test=True)
                    
                    all_action_log_probs_agent_i = all_action_log_probs_agent[0]
                    
                    low_level_log_prob_agent_i = all_action_log_probs_agent_i.gather(1, off_actions[i].unsqueeze(1))
                    low_level_prob_agent_i = torch.exp(low_level_log_prob_agent_i)

                    action_probabilities[i].append(low_level_prob_agent_i * torch.prod(on_policy_prob_agent_i))

            for i in range(num_agents_A):
                on_all_log_probs_agent_i = on_all_log_probs_A[i*num_targets_A:(i+1)*num_targets_A,:]
                
                for agent_goal_i in itertools.product([0, 1], repeat = num_targets_A):                    
                    agent_goal_tensor = torch.tensor(agent_goal_i).unsqueeze(1).to(device=self.args.device_cpu)
                    on_log_prob_agent_i = on_all_log_probs_agent_i.gather(1, agent_goal_tensor)

                    on_policy_prob_agent_i = torch.exp(on_log_prob_agent_i)

                    dummy_exp_state_agent_i = dummy_exp_state_A[i,:,:]

                    tmp = []
                    for goal_ij, goal in enumerate(agent_goal_i):
                        if goal:
                            tmp.append(dummy_exp_state_agent_i[goal_ij].tolist())
                    
                    target = np.zeros((1, num_targets_A, dummy_exp_state_A.shape[2]))
                    if len(tmp) != 0:
                        target[0, :len(tmp)] = tmp

                    null_target = np.zeros((1, num_targets_P, dummy_exp_state_P.shape[2])) # place holder

                    _, _, _, _, all_action_log_probs_agent = self.exp_low_level_policy([torch.from_numpy(null_target).float().to(self.args.device_cpu),
                                                                                      torch.from_numpy(target).float().to(self.args.device_cpu)],
                                                                                      test=True)
                    
                    all_action_log_probs_agent_i = all_action_log_probs_agent[1]
                    
                    low_level_log_prob_agent_i = all_action_log_probs_agent_i.gather(1, off_actions[num_agents_P + i].unsqueeze(1))
                    low_level_prob_agent_i = torch.exp(low_level_log_prob_agent_i)

                    action_probabilities[num_agents_P + i].append(low_level_prob_agent_i * torch.prod(on_policy_prob_agent_i))

            on_policy_probs = [torch.sum(torch.tensor(action_probabilities[key])) for key in range(num_agents_P + num_agents_A)]
            on_policy_prob = torch.prod(torch.tensor(on_policy_probs))

            importance_weight = on_policy_prob / off_policy_prob

        elif self.args.reward_structure == 'frequent':
            dummy_exp_state = [torch.from_numpy(np.array(dummy_exp_state[0])).float().to(self.args.device_cpu), 
                               torch.from_numpy(np.array(dummy_exp_state[1])).float().to(self.args.device_cpu)]            
        
            values, on_actions, entropies, log_probs, on_all_log_probs = self.exp_policy(dummy_exp_state)
            
            
            if "Ocean" in self.args.env_name and self.args.use_teacher_distribution_obs:
                feat_P_1 = self.PCA_dict["P_1"].transform(self.exp_policy.exp_features_P_1)
                feat_P_2 = self.PCA_dict["P_2"].transform(self.exp_policy.exp_features_P_2)
                feat_A = self.PCA_dict["A"].transform(self.exp_policy.exp_features_A)

                d_P_1 = self.KDE_dict["P_1"](feat_P_1.T).reshape(self.exp_policy.num_agents_P,self.exp_policy.num_agents_A,1)
                d_P_2 = self.KDE_dict["P_2"](feat_P_2.T).reshape(self.exp_policy.num_agents_P,self.args.num_dest,1)
                d_P = np.concatenate((d_P_1, d_P_2), axis=1)
                d_P = d_P.reshape(self.exp_policy.num_agents_P*(self.exp_policy.num_agents_A+self.args.num_dest), -1)
                d_A = self.KDE_dict["A"](feat_A.T).reshape(-1,1)

                density = np.vstack((d_P,d_A))

                density = check(density).to(dtype=torch.float32, device=self.args.device_cpu)
            elif "Ocean" in self.args.env_name and self.args.use_teacher_distribution_state:
                feat_global= self.PCA_dict["global"].transform(self.exp_policy.exp_global_feature)
                density = self.KDE_dict["global"](feat_global.T)
                density = check(density).to(dtype=torch.float32, device=self.args.device_cpu)
            else:
                density = None
            
            num_agents_P, num_targets_P = on_actions[0].shape
            num_agents_A, num_targets_A = on_actions[1].shape

            action_probabilities = {key: [] for key in range(num_agents_P + num_agents_A)}

            on_all_log_probs_P = on_all_log_probs[:num_agents_P*num_targets_P]
            on_all_log_probs_A = on_all_log_probs[num_agents_P*num_targets_P:]
            
            dummy_exp_state_P = dummy_exp_state[0]
            dummy_exp_state_A = dummy_exp_state[1]

            for i in range(num_agents_P):
                on_all_log_probs_agent_i = on_all_log_probs_P[i*num_targets_P:(i+1)*num_targets_P,:]
                
                if "Fire" in self.args.env_name:
                    if off_actions[i] == 5:
                            off_actions[i] = 4
                    # if off_actions[i] == 4:
                    #     off_actions[i] = 3

                for agent_goal_i in itertools.product([0, 1], repeat = num_targets_P):
                    
                    agent_goal_tensor = torch.tensor(agent_goal_i).unsqueeze(1).to(device=self.args.device_cpu)
                    on_log_prob_agent_i = on_all_log_probs_agent_i.gather(1, agent_goal_tensor)

                    on_policy_prob_agent_i = torch.exp(on_log_prob_agent_i)

                    dummy_exp_state_agent_i = dummy_exp_state_P[i,:,:]

                    tmp = []
                    for goal_ij, goal in enumerate(agent_goal_i):
                        if goal:
                            tmp.append(dummy_exp_state_agent_i[goal_ij].tolist())
                    
                    target = np.zeros((1, num_targets_P, dummy_exp_state_P.shape[2]))
                    
                    if "Fire" in self.args.env_name:
                        target.fill(-1)
                    
                    if len(tmp) != 0:
                        target[0, :len(tmp)] = tmp

                    null_target = np.zeros((1, num_targets_A, dummy_exp_state_A.shape[2])) # place holder

                    if "Fire" in self.args.env_name:
                        null_target.fill(-1)    

                    _, _, _, _, all_action_log_probs_agent = self.exp_low_level_policy([torch.from_numpy(target).float().to(self.args.device_cpu),
                                                                                      torch.from_numpy(null_target).float().to(self.args.device_cpu)],
                                                                                      test=True)
                    
                    all_action_log_probs_agent_i = all_action_log_probs_agent[0]
                    
                    low_level_log_prob_agent_i = all_action_log_probs_agent_i.gather(1, off_actions[i].unsqueeze(1))
                    low_level_prob_agent_i = torch.exp(low_level_log_prob_agent_i)

                    action_probabilities[i].append(low_level_prob_agent_i * torch.prod(on_policy_prob_agent_i))

            for i in range(num_agents_A):
                on_all_log_probs_agent_i = on_all_log_probs_A[i*num_targets_A:(i+1)*num_targets_A,:]
                
                for agent_goal_i in itertools.product([0, 1], repeat = num_targets_A):                    
                    agent_goal_tensor = torch.tensor(agent_goal_i).unsqueeze(1).to(device=self.args.device_cpu)
                    on_log_prob_agent_i = on_all_log_probs_agent_i.gather(1, agent_goal_tensor)

                    on_policy_prob_agent_i = torch.exp(on_log_prob_agent_i)

                    dummy_exp_state_agent_i = dummy_exp_state_A[i,:,:]

                    tmp = []
                    for goal_ij, goal in enumerate(agent_goal_i):
                        if goal:
                            tmp.append(dummy_exp_state_agent_i[goal_ij].tolist())
                    
                    target = np.zeros((1, num_targets_A, dummy_exp_state_A.shape[2]))

                    if "Fire" in self.args.env_name:
                        target.fill(-1)

                    if len(tmp) != 0:
                        target[0, :len(tmp)] = tmp

                    null_target = np.zeros((1, num_targets_P, dummy_exp_state_P.shape[2])) # place holder

                    if "Fire" in self.args.env_name:
                        null_target.fill(-1)

                    _, _, _, _, all_action_log_probs_agent = self.exp_low_level_policy([torch.from_numpy(null_target).float().to(self.args.device_cpu),
                                                                                      torch.from_numpy(target).float().to(self.args.device_cpu)],
                                                                                      test=True)
                    
                    all_action_log_probs_agent_i = all_action_log_probs_agent[1]
                    
                    low_level_log_prob_agent_i = all_action_log_probs_agent_i.gather(1, off_actions[num_agents_P + i].unsqueeze(1))
                    low_level_prob_agent_i = torch.exp(low_level_log_prob_agent_i)

                    action_probabilities[num_agents_P + i].append(low_level_prob_agent_i * torch.prod(on_policy_prob_agent_i))

            on_policy_probs = [torch.sum(torch.tensor(action_probabilities[key])) for key in range(num_agents_P + num_agents_A)]
            on_policy_prob = torch.prod(torch.tensor(on_policy_probs))

            importance_weight = on_policy_prob / off_policy_prob

        return importance_weight, off_policy_prob, on_policy_prob, values, entropies, log_probs, density
    
    def log_debug(self, log_probs, actions, values):
        # feat_P_1 = self.PCA_dict["P_1"].transform(self.exp_policy.exp_features_P_1)
        # feat_P_2 = self.PCA_dict["P_2"].transform(self.exp_policy.exp_features_P_2)
        # feat_A = self.PCA_dict["A"].transform(self.exp_policy.exp_features_A)

        # prob_P_1 = self.KDE_dict["P_1"](feat_P_1.T)
        # prob_P_2 = self.KDE_dict["P_2"](feat_P_2.T)
        # prob_A = self.KDE_dict["A"](feat_A.T)


        # feat_raw_P_1 = self.PCA_raw_dict["P_1"].transform(self.exp_policy.exp_features_raw_P_1)
        # feat_raw_P_2 = self.PCA_raw_dict["P_2"].transform(self.exp_policy.exp_features_raw_P_2)
        # feat_raw_A = self.PCA_raw_dict["A"].transform(self.exp_policy.exp_features_raw_A)

        # prob_raw_P_1 = self.KDE_raw_dict["P_1"](feat_raw_P_1.T)
        # prob_raw_P_2 = self.KDE_raw_dict["P_2"](feat_raw_P_2.T)
        # prob_raw_A = self.KDE_raw_dict["A"](feat_raw_A.T)


        # feat_global = self.PCA_dict["global"].transform(self.exp_policy.exp_global_feature)
        # prob_global = self.KDE_dict["global"](feat_global.T)

        # feat_P_1 = feat_P_1.reshape(6,4,2)
        # feat_P_2 = feat_P_2.reshape(6,1,2)
        # feat_A = feat_A.reshape(4,6,2)

        # prob_P_1 =  prob_P_1.reshape(6,4,1)
        # prob_P_2 = prob_P_2.reshape(6,1,1)
        # prob_A = prob_A.reshape(4,6,1)


        # prob_raw_P_1 =  prob_raw_P_1.reshape(6,4,1)
        # prob_raw_P_2 = prob_raw_P_2.reshape(6,1,1)
        # prob_raw_A = prob_raw_A.reshape(4,6,1)

        # x, z_mu, z_logvar, x_z = self.context_model(check(self.exp_policy.exp_global_feature))
        # recon, _ = self.context_model.loss(x, z_mu, z_logvar, x_z)
        # p_x_z = self.context_model.p_x_given_z(x, z_mu)
        # recon = recon.item()

        probs = torch.exp(log_probs)

        # routing_probs = probs[:len(actions[0].flatten())].view(-1,5)
        # logis_probs = probs[len(actions[0].flatten()):].view(-1,6)
        routing_probs = probs[:len(actions[0].flatten())]
        logis_probs = probs[len(actions[0].flatten()):]

        combined_file_path = os.path.join(self.exp_env.log_dir, 'videos/thread1000', f'episode{self.exp_env.episode_num - 1}', 'probs_log.txt')
        os.makedirs(os.path.dirname(combined_file_path), exist_ok=True)

        def save_tensor_with_step(tensor, step, label, file_path):
            with open(file_path, 'a') as f:
                for row in tensor:
                    row_str = ' '.join(f'{val.item():.3f}' for val in row)
                    # row_str = '\n'.join(' '.join(f'{val.item():.3f}' for val in sub_row) for sub_row in row)
                    f.write(f"Step {step} [{label}]: {row_str}\n")

        def save_tensor_with_step_multi(tensor, step, label, file_path):
            with open(file_path, 'a') as f:
                for row in tensor:
                    # row_str = ' '.join(f'{val.item():.3f}' for val in row)
                    row_str = '\n'.join(' '.join(f'{val.item():.3f}' for val in sub_row) for sub_row in row)
                    f.write(f"Step {step} [{label}]: {row_str}\n")
        
        save_tensor_with_step(routing_probs, self.exp_current_step +1, 'Routing', combined_file_path)
        save_tensor_with_step(logis_probs, self.exp_current_step +1, 'Logis', combined_file_path)
        save_tensor_with_step(values.view(-1,1), self.exp_current_step +1, 'Value', combined_file_path)

        # save_tensor_with_step_multi(feat_global, self.exp_current_step +1, 'global Feat', combined_file_path)
        # save_tensor_with_step_multi(prob_global, self.exp_current_step +1, 'global prob', combined_file_path)
        # with open(combined_file_path, 'a') as f:
        #     f.write(f"Step {self.exp_current_step +1} [{'global Feat'}]: {feat_global}\n")
        # with open(combined_file_path, 'a') as f:
        #     f.write(f"Step {self.exp_current_step +1} [{'global prob'}]: {prob_global}\n")
        
        # with open(combined_file_path, 'a') as f:
        #     f.write(f"Step {self.exp_current_step +1} [{'reconstruction error'}]: {recon}\n")
        # with open(combined_file_path, 'a') as f:
        #     f.write(f"Step {self.exp_current_step +1} [{'p_x_z'}]: {p_x_z}\n")
        # with open(combined_file_path, 'a') as f:
        #     f.write(f"Step {self.exp_current_step +1} [{'z_mu'}]: {z_mu}\n")

        # save_tensor_with_step_multi(feat_P_1, self.exp_current_step +1, 'Routing Feat 1', combined_file_path)
        # save_tensor_with_step_multi(feat_P_2, self.exp_current_step +1, 'Routing Feat 2', combined_file_path)
        # save_tensor_with_step_multi(feat_A, self.exp_current_step +1, 'Logistic Feat', combined_file_path)
        # save_tensor_with_step_multi(prob_P_1, self.exp_current_step +1, 'Routing Feat 1 Prob', combined_file_path)
        # save_tensor_with_step_multi(prob_P_2, self.exp_current_step +1, 'Routing Feat 2 Prob', combined_file_path)
        # save_tensor_with_step_multi(prob_A, self.exp_current_step +1, 'Logistic Feat Prob', combined_file_path)

        # save_tensor_with_step(feat_raw_P_1, self.exp_current_step +1, 'Routing Feat raw_1', combined_file_path)
        # save_tensor_with_step(feat_raw_P_2, self.exp_current_step +1, 'Routing Feat raw_2', combined_file_path)
        # save_tensor_with_step(feat_raw_A, self.exp_current_step +1, 'Logistic Feat raw', combined_file_path)
        # save_tensor_with_step(prob_raw_P_1, self.exp_current_step +1, 'Routing Feat raw_1 Prob', combined_file_path)
        # save_tensor_with_step(prob_raw_P_2, self.exp_current_step +1, 'Routing Feat raw_2 Prob', combined_file_path)
        # save_tensor_with_step(prob_raw_A, self.exp_current_step +1, 'Logistic Feat raw Prob', combined_file_path)  


    # def log_debug(self, log_probs, actions, values):
    #     feat_P_1 = self.PCA_dict["P_1"].transform(self.exp_policy.exp_features_P_1)
    #     feat_P_2 = self.PCA_dict["P_2"].transform(self.exp_policy.exp_features_P_2)
    #     feat_A = self.PCA_dict["A"].transform(self.exp_policy.exp_features_A)

    #     prob_P_1 = self.KDE_dict["P_1"](feat_P_1.T)
    #     prob_P_2 = self.KDE_dict["P_2"](feat_P_2.T)
    #     prob_A = self.KDE_dict["A"](feat_A.T)


    #     # feat_raw_P_1 = self.PCA_raw_dict["P_1"].transform(self.exp_policy.exp_features_raw_P_1)
    #     # feat_raw_P_2 = self.PCA_raw_dict["P_2"].transform(self.exp_policy.exp_features_raw_P_2)
    #     # feat_raw_A = self.PCA_raw_dict["A"].transform(self.exp_policy.exp_features_raw_A)

    #     # prob_raw_P_1 = self.KDE_raw_dict["P_1"](feat_raw_P_1.T)
    #     # prob_raw_P_2 = self.KDE_raw_dict["P_2"](feat_raw_P_2.T)
    #     # prob_raw_A = self.KDE_raw_dict["A"](feat_raw_A.T)


    #     feat_global = self.PCA_dict["global"].transform(self.exp_policy.exp_global_feature)
    #     prob_global = self.KDE_dict["global"](feat_global.T)

    #     feat_P_1 = feat_P_1.reshape(6,4,2)
    #     feat_P_2 = feat_P_2.reshape(6,1,2)
    #     feat_A = feat_A.reshape(4,6,2)

    #     prob_P_1 =  prob_P_1.reshape(6,4,1)
    #     prob_P_2 = prob_P_2.reshape(6,1,1)
    #     prob_A = prob_A.reshape(4,6,1)


    #     # prob_raw_P_1 =  prob_raw_P_1.reshape(6,4,1)
    #     # prob_raw_P_2 = prob_raw_P_2.reshape(6,1,1)
    #     # prob_raw_A = prob_raw_A.reshape(4,6,1)

    #     # x, z_mu, z_logvar, x_z = self.context_model(check(self.exp_policy.exp_global_feature))
    #     # recon, _ = self.context_model.loss(x, z_mu, z_logvar, x_z)
    #     # p_x_z = self.context_model.p_x_given_z(x, z_mu)
    #     # recon = recon.item()

    #     probs = torch.exp(log_probs)

    #     routing_probs = probs[:len(actions[0].flatten())].view(-1,5)
    #     logis_probs = probs[len(actions[0].flatten()):].view(-1,6)

    #     combined_file_path = os.path.join(self.exp_env.log_dir, 'videos/thread1000', f'episode{self.exp_env.episode_num - 1}', 'probs_log.txt')
    #     os.makedirs(os.path.dirname(combined_file_path), exist_ok=True)

    #     def save_tensor_with_step(tensor, step, label, file_path):
    #         with open(file_path, 'a') as f:
    #             for row in tensor:
    #                 row_str = ' '.join(f'{val.item():.3f}' for val in row)
    #                 # row_str = '\n'.join(' '.join(f'{val.item():.3f}' for val in sub_row) for sub_row in row)
    #                 f.write(f"Step {step} [{label}]: {row_str}\n")

    #     def save_tensor_with_step_multi(tensor, step, label, file_path):
    #         with open(file_path, 'a') as f:
    #             for row in tensor:
    #                 # row_str = ' '.join(f'{val.item():.3f}' for val in row)
    #                 row_str = '\n'.join(' '.join(f'{val.item():.3f}' for val in sub_row) for sub_row in row)
    #                 f.write(f"Step {step} [{label}]: {row_str}\n")
        
    #     save_tensor_with_step(routing_probs, self.exp_current_step +1, 'Routing', combined_file_path)
    #     save_tensor_with_step(logis_probs, self.exp_current_step +1, 'Logis', combined_file_path)
    #     save_tensor_with_step(values.view(-1,1), self.exp_current_step +1, 'Value', combined_file_path)

    #     # save_tensor_with_step_multi(feat_global, self.exp_current_step +1, 'global Feat', combined_file_path)
    #     # save_tensor_with_step_multi(prob_global, self.exp_current_step +1, 'global prob', combined_file_path)
    #     with open(combined_file_path, 'a') as f:
    #         f.write(f"Step {self.exp_current_step +1} [{'global Feat'}]: {feat_global}\n")
    #     with open(combined_file_path, 'a') as f:
    #         f.write(f"Step {self.exp_current_step +1} [{'global prob'}]: {prob_global}\n")
        
    #     # with open(combined_file_path, 'a') as f:
    #     #     f.write(f"Step {self.exp_current_step +1} [{'reconstruction error'}]: {recon}\n")
    #     # with open(combined_file_path, 'a') as f:
    #     #     f.write(f"Step {self.exp_current_step +1} [{'p_x_z'}]: {p_x_z}\n")
    #     # with open(combined_file_path, 'a') as f:
    #     #     f.write(f"Step {self.exp_current_step +1} [{'z_mu'}]: {z_mu}\n")

    #     save_tensor_with_step_multi(feat_P_1, self.exp_current_step +1, 'Routing Feat 1', combined_file_path)
    #     save_tensor_with_step_multi(feat_P_2, self.exp_current_step +1, 'Routing Feat 2', combined_file_path)
    #     save_tensor_with_step_multi(feat_A, self.exp_current_step +1, 'Logistic Feat', combined_file_path)
    #     save_tensor_with_step_multi(prob_P_1, self.exp_current_step +1, 'Routing Feat 1 Prob', combined_file_path)
    #     save_tensor_with_step_multi(prob_P_2, self.exp_current_step +1, 'Routing Feat 2 Prob', combined_file_path)
    #     save_tensor_with_step_multi(prob_A, self.exp_current_step +1, 'Logistic Feat Prob', combined_file_path)

    #     # save_tensor_with_step(feat_raw_P_1, self.exp_current_step +1, 'Routing Feat raw_1', combined_file_path)
    #     # save_tensor_with_step(feat_raw_P_2, self.exp_current_step +1, 'Routing Feat raw_2', combined_file_path)
    #     # save_tensor_with_step(feat_raw_A, self.exp_current_step +1, 'Logistic Feat raw', combined_file_path)
    #     # save_tensor_with_step(prob_raw_P_1, self.exp_current_step +1, 'Routing Feat raw_1 Prob', combined_file_path)
    #     # save_tensor_with_step(prob_raw_P_2, self.exp_current_step +1, 'Routing Feat raw_2 Prob', combined_file_path)
    #     # save_tensor_with_step(prob_raw_A, self.exp_current_step +1, 'Logistic Feat raw Prob', combined_file_path)    

