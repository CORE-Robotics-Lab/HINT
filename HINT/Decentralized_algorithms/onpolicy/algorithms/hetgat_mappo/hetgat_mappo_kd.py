from functools import total_ordering
from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO
import torch
import torch.nn as nn
from onpolicy.utils.util import get_gard_norm, huber_loss, mse_loss
from onpolicy.utils.valuenorm import ValueNorm
from onpolicy.algorithms.utils.util import check
import numpy as np

class HetGAT_MAPPO(R_MAPPO):
    
    def __init__(self, args, policy, device=torch.device("cpu")):
        super(HetGAT_MAPPO, self).__init__(args, policy, device)
        # self.loss_fn_kd_policy = nn.KLDivLoss(log_target=True)
        # self.loss_fn_kd_policy = nn.MSELoss(reduction='none')
        self.loss_fn_kd_policy = nn.MSELoss()
        # self.loss_fn_kd_value = nn.MSELoss()
    def kd_update(self, sample, update_actor=True):
        """
        Update actor and critic networks.
        :param sample: (Tuple) contains data batch with which to update networks.
        :update_actor: (bool) whether to update actor network.
        :return value_loss: (torch.Tensor) value function loss.
        :return critic_grad_norm: (torch.Tensor) gradient norm from critic up9date.
        ;return policy_loss: (torch.Tensor) actor(policy) loss value.
        :return dist_entropy: (torch.Tensor) action entropies.
        :return actor_grad_norm: (torch.Tensor) gradient norm from actor update.
        :return imp_weights: (torch.Tensor) importance sampling weights.
        """
        share_obs_batch, obs_batch, rnn_states_batch, rnn_obs_batch,  rnn_states_critic_batch, actions_batch, \
        value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
        adv_targ, available_actions_batch, all_action_log_probs_batch, pretrained_action_log_probs_batch = sample #, magic_value_preds_batch = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)
        all_action_log_probs_batch = check(all_action_log_probs_batch).to(**self.tpdv)
        pretrained_action_log_probs_batch = check(pretrained_action_log_probs_batch).to(**self.tpdv)
        # magic_value_preds_batch = check(magic_value_preds_batch).to(**self.tpdv)
        # print('length of magic_value_preds_batch, magic_action_log_probs_batch, all_action_log_probs_batch, actions_batch, value_preds_batch', len(magic_value_preds_batch), len(magic_action_log_probs_batch), len(all_action_log_probs_batch), len(actions_batch), len(value_preds_batch)) 500
        # print(
        #     'shape of magic_value_preds_batch, magic_action_log_probs_batch, all_action_log_probs_batch, actions_batch, value_preds_batch', magic_value_preds_batch.shape, magic_action_log_probs_batch.shape, all_action_log_probs_batch.shape, actions_batch.shape, value_preds_batch.shape) 500,1 500,5 500,5 500,1 500,1
        # print('is_gradient, magic, hetnet', magic_action_log_probs_batch.requires_grad, magic_value_preds_batch.requires_grad, all_action_log_probs_batch.requires_grad, value_preds_batch.requires_grad) False
        # print('is_gradient, old_action_log, active_masks, return, adv_targ', old_action_log_probs_batch.requires_grad, active_masks_batch.requires_grad, return_batch.requires_grad, adv_targ.requires_grad) False
        # actions_batch.requires_grad, obs_batch.requires_grad, rnn_obs_batch.requires_grad,

        ## Why magic_value_preds_batch.shape = [505, 1] when value_preds_batch.shape = [500, 1]??
        # Reshape to do in a single forward pass for all steps
        values, action_log_probs, dist_entropy, all_action_log_probs = self.policy.evaluate_actions(share_obs_batch,
                                                                              obs_batch, 
                                                                              rnn_states_batch,
                                                                              rnn_obs_batch,
                                                                              rnn_states_critic_batch, 
                                                                              actions_batch, 
                                                                              masks_batch, 
                                                                              available_actions_batch,
                                                                              active_masks_batch)
        # print('is_gradient, values, action_log_probs, all_action_log_probs ', values.requires_grad, action_log_probs.requires_grad, all_action_log_probs.requires_grad) True

        # print('values.shape, action_log_probs.shape, all_action_log_probs.shape', values.shape, action_log_probs.shape, all_action_log_probs.shape)

        # actor update
        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)
        # imp_weights = torch.mean(torch.exp(all_action_log_probs - all_action_log_probs_batch), 1, True)
        # print('prev_imp_weights.shape, imp_weights.shape', prev_imp_weights.shape, imp_weights.shape)

        # surr1 = imp_weights * adv_targ
        # surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ
        #
        # if self._use_policy_active_masks:
        #     policy_action_loss = (-torch.sum(torch.min(surr1, surr2),
        #                                      dim=-1,
        #                                      keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum()
        # else:
        #     policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        # print('all_action_log_probs.shape, pretrained_action_log_probs_batch.shape', all_action_log_probs.shape, pretrained_action_log_probs_batch.shape)

        policy_kd_loss = self.loss_fn_kd_policy(all_action_log_probs, pretrained_action_log_probs_batch)
        # policy_kd_loss = torch.sum(policy_kd_loss, 1, True)
        # policy_kd_loss = torch.mean(torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * policy_kd_loss)
        # print('policy_kd_loss', policy_kd_loss)
        # policy_loss = policy_action_loss
        policy_loss = policy_kd_loss / len(value_preds_batch)
        # print('policy_loss requires_grad', policy_loss.requires_grad) True
        # policy_loss = policy_kd_loss
        self.policy.actor_optimizer.zero_grad()
        self.policy.actor_kd_optimizer.zero_grad()
        self.policy.critic_optimizer.zero_grad()
        # self.policy.optimizer.zero_grad()
        
        # critic update
        # value_loss = self.cal_value_loss(values, value_preds_batch, return_batch, active_masks_batch)
        # print('value_preds_batch', value_preds_batch)
        # print('magic_value_preds_batch', magic_value_preds_batch)
        # value_kd_loss = self.loss_fn_kd_value(values, magic_value_preds_batch)
        # value_loss = value_kd_loss
        # print('value_loss requires_grad', value_loss.requires_grad) True
        # TODO: might need to play around with these coefficients
        # total_loss = (policy_loss - dist_entropy * self.entropy_coef)*50 + (value_loss * self.value_loss_coef)
        # total_loss = policy_loss * 50 + value_loss * self.value_loss_coef
        total_loss = policy_loss# * 50
        total_loss.backward()
        
        if self._use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
            # critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm = get_gard_norm(self.policy.actor.parameters())
            # critic_grad_norm = get_gard_norm(self.policy.actor.parameters())
        self.policy.actor_kd_optimizer.step()
        # self.policy.actor_optimizer.step()
        # self.policy.optimizer.step()

        # if self._use_max_grad_norm:
        #     critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
        # else:
        #     critic_grad_norm = get_gard_norm(self.policy.critic.parameters())
        #
        # self.policy.critic_optimizer.step()

        # return value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights

        return policy_loss, actor_grad_norm, imp_weights

    def train(self, buffer, update_actor=True):
        """
        Perform a training update using minibatch GD.
        :param buffer: (SharedReplayBuffer) buffer containing training data.
        :param update_actor: (bool) whether to update actor network.
        :return train_info: (dict) contains information regarding training update (e.g. loss, grad norms, etc).
        """
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        train_info = {}

        # train_info['value_loss'] = 0
        train_info['policy_loss'] = 0
        # train_info['dist_entropy'] = 0
        # train_info['actor_grad_norm'] = 0
        # train_info['critic_grad_norm'] = 0
        # train_info['ratio'] = 0

        for _ in range(self.ppo_epoch):
            # if self._use_recurrent_policy:
            #     data_generator = buffer.recurrent_generator(advantages, self.num_mini_batch, self.data_chunk_length)
            # elif self._use_naive_recurrent:
            #     data_generator = buffer.naive_recurrent_generator(advantages, self.num_mini_batch)
            # else:
            #     data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)
            # data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)
            data_generator = buffer.sample_generator(advantages, self.num_mini_batch)
            for sample in data_generator:
                policy_loss, actor_grad_norm, imp_weights \
                    = self.kd_update(sample, update_actor)

                # train_info['value_loss'] += value_loss.item()
                train_info['policy_loss'] += policy_loss.item()
                # train_info['dist_entropy'] += dist_entropy.item()
                # train_info['actor_grad_norm'] += actor_grad_norm.item()
                # train_info['critic_grad_norm'] += critic_grad_norm.item()
                # train_info['ratio'] += imp_weights.mean().item()

        num_updates = self.ppo_epoch * self.num_mini_batch

        for k in train_info.keys():
            train_info[k] /= num_updates

        return train_info
