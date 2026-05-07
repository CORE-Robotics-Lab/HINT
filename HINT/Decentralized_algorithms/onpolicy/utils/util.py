import numpy as np
import math
import torch

def check(input):
    if type(input) == np.ndarray:
        return torch.from_numpy(input)
        
def get_gard_norm(it):
    sum_grad = 0
    for x in it:
        if x.grad is None:
            continue
        sum_grad += x.grad.norm() ** 2
    return math.sqrt(sum_grad)

def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr):
    """Decreases the learning rate linearly"""
    lr = initial_lr - (initial_lr * (epoch / float(total_num_epochs)))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def huber_loss(e, d):
    a = (abs(e) <= d).float()
    b = (e > d).float()
    return a*e**2/2 + b*d*(abs(e)-d/2)

def mse_loss(e):
    return e**2/2

def get_shape_from_obs_space(obs_space):
    if obs_space.__class__.__name__ == 'Box':
        obs_shape = obs_space.shape
    elif obs_space.__class__.__name__ == 'list':
        obs_shape = obs_space
    else:
        raise NotImplementedError
    return obs_shape

def get_shape_from_act_space(act_space):
    if act_space.__class__.__name__ == 'Discrete':
        act_shape = 1
    elif act_space.__class__.__name__ == "MultiDiscrete":
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == "Box":
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == "MultiBinary":
        act_shape = act_space.shape[0]
    else:  # agar
        act_shape = act_space[0].shape[0] + 1  
    return act_shape


def tile_images(img_nhwc):
    """
    Tile N images into one big PxQ image
    (P,Q) are chosen to be as close as possible, and if N
    is square, then P=Q.
    input: img_nhwc, list or array of images, ndim=4 once turned into array
        n = batch index, h = height, w = width, c = channel
    returns:
        bigim_HWc, ndarray with ndim=3
    """
    img_nhwc = np.asarray(img_nhwc)
    N, h, w, c = img_nhwc.shape
    H = int(np.ceil(np.sqrt(N)))
    W = int(np.ceil(float(N)/H))
    img_nhwc = np.array(list(img_nhwc) + [img_nhwc[0]*0 for _ in range(N, H*W)])
    img_HWhwc = img_nhwc.reshape(H, W, h, w, c)
    img_HhWwc = img_HWhwc.transpose(0, 2, 1, 3, 4)
    img_Hh_Ww_c = img_HhWwc.reshape(H*h, W*w, c)
    return img_Hh_Ww_c

def ocean_get_schedules(self, position, dest, fuel_left):
    routing_agents_that_need_pairing = []
    distance_to_dest_of_routing_agents_that_need_pairing = []
    logistics_agents_that_can_be_paired = np.array(list(range(self.all_args.num_P, self.num_agents)))

    for i in range(self.all_args.num_P):
        agent_destination = dest[i]
        agent_position = position[i]
        distance_to_dest = self.get_taxi_distance(agent_destination, agent_position)
        agent_fuel = fuel_left[i]
        distance_to_dest_of_routing_agents_that_need_pairing.append(distance_to_dest)

        if distance_to_dest > agent_fuel:
            routing_agents_that_need_pairing.append(i)


    routing_agents_that_need_pairing.sort(key=lambda x: distance_to_dest_of_routing_agents_that_need_pairing[x], reverse=True) # descending, that means, the routing agents further from its destination will be paired first


    pairing = np.full((self.num_agents), -1)

    for r in routing_agents_that_need_pairing:
        agent_position = position[r]
        if len(logistics_agents_that_can_be_paired) == 0:
            break
        distance_to_remaining_logis = []
        for l in logistics_agents_that_can_be_paired:
            logis_position = position[l]
            distance_to_logis = self.get_taxi_distance(agent_position, logis_position)
            distance_to_remaining_logis.append(distance_to_logis)
        # print('logistics_agents_that_can_be_paired', logistics_agents_that_can_be_paired, 'distance_to_remaining_logis', distance_to_remaining_logis)
        sorted_index = np.argsort(distance_to_remaining_logis) # ascending
        logistics_agents_that_can_be_paired = logistics_agents_that_can_be_paired[sorted_index] # ascending, that means, the logis agent that is closest to the routing agent will be paired

        paired_logis = logistics_agents_that_can_be_paired[0]
        pairing[r] = paired_logis
        pairing[paired_logis] = r
        logistics_agents_that_can_be_paired = logistics_agents_that_can_be_paired[1:]

    return pairing

def pcp_get_schedules(self, predator_locs, capture_locs, observed_preys, reached_preys, observed_prey_locs, reached_captures):
    # pair observed but not reached preys to its nearest capture agents
    # pair unpaired capture agents to its nearest predators so that it can be near a prey whenever a predator observes a new prey
    # available_captures: remaining capture agents that can be paired with either observed preys or predator agents
    # available_predators = np.where(reached_predators == 0)[0]
    available_captures = np.where(reached_captures == 0)[0]
    pairing = np.full((self.num_agents), -1)
    for i, j in enumerate(observed_preys):
        # j is the idx of observed preys
        if reached_preys[j] == 1: # reached prey -- continue
            continue
        # not reached prey -- need to be paired
        # print('observed_preys', observed_preys, 'observed_prey_locs', observed_prey_locs)
        o_loc = observed_prey_locs[i]
        distance_to_available_captures = []
        for c in available_captures:
            c_loc = capture_locs[c]
            distance_from_o_to_c = self.get_taxi_distance(o_loc, c_loc)
            distance_to_available_captures.append(distance_from_o_to_c)
        sorted_index = np.argsort(distance_to_available_captures)  # ascending
        available_captures = available_captures[sorted_index] # ascending, that means, the capture agent that is closest to the observed prey will be paired
        paired_c = available_captures[0]
        pairing[paired_c+self.all_args.num_P] = j+self.num_agents # to denote jth prey, add num_agents
        available_captures = available_captures[1:]
    available_predators = np.arange(self.all_args.num_P)
    for c in available_captures:
        # now the remaining capture agents will be paired with its nearest predator agent (one predator agent can be paired with only one capture agent)
        c_loc = capture_locs[c]
        distance_to_available_predators = []
        for i in available_predators:
            p_loc = predator_locs[i]
            distance_from_c_to_p = self.get_taxi_distance(c_loc, p_loc)
            distance_to_available_predators.append(distance_from_c_to_p)
        sorted_index = np.argsort(distance_to_available_predators)  # ascending
        available_predators = available_predators[sorted_index]  # ascending, that means, the predator agent that is closest to the available capture agent will be paired
        paired_p = available_predators[0]
        pairing[c + self.all_args.num_P] = paired_p # predator and capture agents are paired to each other
        pairing[paired_p] = c + self.all_args.num_P # predator and capture agents are paired to each other
        available_predators = available_predators[1:]

    return pairing


def get_taxi_distance(self, pos_x, pos_y):
    return abs(pos_x[0] - pos_y[0]) + abs(pos_x[1] - pos_y[1])
