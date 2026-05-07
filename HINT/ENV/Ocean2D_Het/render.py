routing_info = [[[7,0],9,[4,9]],
                [[7,9],9,[4,9]],
                [[4,1],9,[4,9]]]

logis_info = [[[3,4],-1],
              [[1,4],-1]]

current_step = 0
dim = 10

wave_intensity = [[0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667],
                  [0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667],
                  [0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667],
                  [0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667],
                  [1, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667],
                  [1, 1, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.3333],
                  [1, 1, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.3333],
                  [1, 1, 1, 1, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.3333],
                  [1, 1, 1, 1, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.3333],
                  [1, 1, 1, 1, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.3333]]

Cam_Pose = [[-742, 706, -62.842588558231455], [-843, 69, -26.590794532324466], [510, 703, -135.84636503921902],
            [466, -609, 153.13035548432399]]
Target_Pose = [[407.90650859, -716.624028],
               [-64.83188835, -233.64760113],
               [-980.29575616, 201.18355808],
               [-493.24174167, 655.69319226],
               [-571.57383471, -673.35637078]]

team_reward = 0.4
routing_goal = [[1, 1, 0],
                 [1, 0, 1],
                 [1, 1, 1]]

logis_goal = [[1, 0, 1],
              [0, 0, 1]]

reward_info = dict(
            arrived_dest_reward = 0.05,
            refueled_reward = 0.05,
            non_arrived_reward = -0.05,
            empty_fuel_reward = 1.37,
            idle_penalty = -0.05
            )    

log_dir = None

import cv2
import math
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.patches as mpatches
from matplotlib.patches import Circle 
import sys

# Set the DISPLAY environment variable
# os.environ['DISPLAY'] = ':0'

# Set the QT_QPA_PLATFORM environment variable
# os.environ['QT_QPA_PLATFORM'] = 'offscreen'

# sys.path.append('/workspace/HiT-MAC/ENV/Ocean2D/')

print("Current Working Directory:", os.getcwd())

def render(log_dir, episode_num, routing_info, logis_info, routing_goal=None, logis_goal=None, intensity=None, current_step=0, dim=0, team_return = 0.0, team_reward=0, reward_info = None,  save=False, rank = 100):
    font = cv2.FONT_HERSHEY_COMPLEX
    fontscale = 1
    fontcolor = (0, 0, 0)
    thickness = 2
    
    routing_locs = np.array([agent_info[0] for agent_info in routing_info])
    logis_locs = np.array([agent_info[0] for agent_info in logis_info])
    
    routing_fuel = np.array([agent_info[1] for agent_info in routing_info])
    curr_step = current_step
    
    dest_pos_list = np.unique(np.array([agent_info[2] for agent_info in routing_info]), axis=0)
    
    canvas = np.ones((100 * dim + 200, 100 * dim + 700, 3)) * 255
    
    # Color the frame with intensity
    # Color interpolation between (60, 80, 200)(intensity=0) to (230, 245, 255)(intensity=1)
    for i in range(dim):
        for j in range(dim):
            intensity_pos = intensity[i][j]
            canvas[100*i+100:100*i+200, 100*j+100:100*j+200, 0] = intensity_pos*230 + (1-intensity_pos)*60
            canvas[100*i+100:100*i+200, 100*j+100:100*j+200, 1] = intensity_pos*245 + (1-intensity_pos)*80
            canvas[100*i+100:100*i+200, 100*j+100:100*j+200, 2] = intensity_pos*255 + (1-intensity_pos)*200

    # cv2.imwrite('video/frame_%d.png'%f_num, canvas)
    # return canvas

    current_file_dir = os.path.dirname(os.path.abspath(__file__))

    # Put routing agents and logistics agents
    # read the icon
    icon_size = 100
    routing_img_path = os.path.join(current_file_dir, 'routing.png')
    routing_img = cv2.imread(routing_img_path, cv2.IMREAD_UNCHANGED)
    
    logis_img_path = os.path.join(current_file_dir, 'logistics.png')
    logis_img = cv2.imread(logis_img_path, cv2.IMREAD_UNCHANGED)
    
    # routing_img = cv2.imread("routing.png", cv2.IMREAD_UNCHANGED)
    routing_icon_mask_orig = routing_img[:, :, 3]
    routing_icon_mask = cv2.resize(routing_icon_mask_orig, (icon_size, icon_size))
    routing_half_icon_mask = cv2.resize(routing_icon_mask_orig, (int(icon_size/2), icon_size))
    # logis_img = cv2.imread("logistics.png", cv2.IMREAD_UNCHANGED)
    logis_icon_mask_orig = logis_img[:, :, 3]
    logis_icon_mask = cv2.resize(logis_icon_mask_orig, (icon_size, icon_size))
    logis_half_icon_mask = cv2.resize(logis_icon_mask_orig, (int(icon_size/2), icon_size))
    
    all_locs = np.vstack([routing_locs, logis_locs])
    uniq_locs = np.unique(all_locs, axis=0)

    for loc in uniq_locs:
        original_patch = canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+200]
        routing_num = np.count_nonzero(np.all(routing_locs == loc, axis=1))
        logis_num = np.count_nonzero(np.all(logis_locs == loc, axis=1))
        if routing_num == 0: #only logistic agent is there so put logistic agent as orange and put the number of logistic agents
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+200, 0] = np.where(logis_icon_mask > 0, 255, original_patch[:, :, 0])
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+200, 1] = np.where(logis_icon_mask > 0, 215, original_patch[:, :, 1])
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+200, 2] = np.where(logis_icon_mask > 0, 0, original_patch[:, :, 2])
            canvas = cv2.putText(canvas, '%d'%logis_num, [100*loc[1]+150, 100*loc[0]+150], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)
            if logis_num == 1:
                index = np.where(np.all(logis_locs == loc, axis=1))[0][0]
                canvas = cv2.putText(canvas, f'L{index+1}', [100*loc[1]+120, 100*loc[0]+180], cv2.FONT_HERSHEY_SIMPLEX, fontscale * 0.5, (255, 255, 255), thickness, cv2.LINE_AA, False)    

        elif logis_num == 0: #only routing agent is there so put routing agent as dark purple and put the number of routing agents
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+200, 0] = np.where(routing_icon_mask > 0, 135, original_patch[:, :, 0])
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+200, 1] = np.where(routing_icon_mask > 0, 31, original_patch[:, :, 1])
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+200, 2] = np.where(routing_icon_mask > 0, 120, original_patch[:, :, 2])
            canvas = cv2.putText(canvas, '%d'%routing_num, [100*loc[1]+150, 100*loc[0]+150], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)
            if routing_num == 1:
                index = np.where(np.all(routing_locs == loc, axis=1))[0][0]
                canvas = cv2.putText(canvas, f'R{index+1}', [100*loc[1]+120, 100*loc[0]+180], cv2.FONT_HERSHEY_SIMPLEX, fontscale * 0.5, (255, 255, 255), thickness, cv2.LINE_AA, False)    

        else: #routing agent and logistics agent are together so put both
            # print(logis_half_icon_mask.shape, canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+150, 0].shape, original_patch[:, :50, 0].shape)
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+150, 0] = np.where(logis_half_icon_mask > 0, 255, original_patch[:, :50, 0])
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+150, 1] = np.where(logis_half_icon_mask > 0, 215, original_patch[:, :50, 1])
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+100:100*loc[1]+150, 2] = np.where(logis_half_icon_mask > 0, 0, original_patch[:, :50, 2])
            canvas = cv2.putText(canvas, '%d'%logis_num, [100*loc[1]+125, 100*loc[0]+150], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+150:100*loc[1]+200, 0] = np.where(routing_half_icon_mask > 0, 135, original_patch[:, 50:, 0])
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+150:100*loc[1]+200, 1] = np.where(routing_half_icon_mask > 0, 31, original_patch[:, 50:, 1])
            canvas[100*loc[0]+100:100*loc[0]+200, 100*loc[1]+150:100*loc[1]+200, 2] = np.where(routing_half_icon_mask > 0, 120, original_patch[:, 50:, 2])
            canvas = cv2.putText(canvas, '%d'%routing_num, [100*loc[1]+175, 100*loc[0]+150], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)
            
    # unique_elements, indices = np.unique(routing_locs, return_index=True, axis=0)
    
    # unique_rows, counts = np.unique(routing_locs, axis=0, return_counts=True)
    # unique_rows_filtered = unique_rows[counts == 1]
    
    # for row in unique_rows_filtered:
    #     r_index = np.where((routing_locs[:,0]==row[0]) & (routing_locs[:,1]==row[1]))[0]
    #     r_loc = routing_locs[r_index][0]
    #     canvas = cv2.putText(canvas, f'R{r_index[0]+1}', [100*r_loc[1]+125, 100*r_loc[0]+168], cv2.FONT_HERSHEY_SIMPLEX, fontscale * 0.5, (255, 255, 255), thickness, cv2.LINE_AA, False)
        
    # unique_rows, counts = np.unique(logis_locs, axis=0, return_counts=True)
    # unique_rows_filtered = unique_rows[counts == 1]
    
    # for row in unique_rows_filtered:
    #     l_index = np.where((logis_locs[:,0]==row[0]) & (logis_locs[:,1]==row[1]))[0]
    #     l_loc = logis_locs[l_index][0]
    #     canvas = cv2.putText(canvas, f'L{l_index[0]+1}', [100*l_loc[1]+120, 100*l_loc[0]+180], cv2.FONT_HERSHEY_SIMPLEX, fontscale * 0.5, (255, 255, 255), thickness, cv2.LINE_AA, False)    


    # Draw grid
    # draw vertical lines
    for x in range(dim + 1):
        canvas = cv2.line(canvas, (100*x+100, 100), (100*x+100, 100*dim+100), color=(180, 180, 180), thickness=1)
        canvas = cv2.line(canvas, (100, 100*x+100), (100*dim+100, 100*x+100), color=(180, 180, 180), thickness=1)


    # Color the destination position as red
    for dest_pos in dest_pos_list:
        canvas_dest_pos = [100 * dest_pos[0], 100 * dest_pos[1]]  # (x, y)
        canvas[canvas_dest_pos[0]+100: canvas_dest_pos[0]+200, canvas_dest_pos[1]+100:canvas_dest_pos[1]+200, 0] = 255
        canvas[canvas_dest_pos[0]+100: canvas_dest_pos[0]+200, canvas_dest_pos[1]+100:canvas_dest_pos[1]+200, 1] = 0
        canvas[canvas_dest_pos[0]+100: canvas_dest_pos[0]+200, canvas_dest_pos[1]+100:canvas_dest_pos[1]+200, 2] = 0

    # cv2.imwrite('video/frame_%d.png' % f_num, canvas[:, :, ::-1])
    # img = Image.fromarray(canvas, "RGB")
    # img.save('video/frame_%d.png'%f_num)
    # return canvas

    # Write down the current step number and whether success or not
    info_str = f'Current Step: {curr_step}, Fuel: {", ".join(map(str, routing_fuel))}, Cumulative Reward: {np.round(team_return,decimals=2)}, Reward: {np.round(team_reward,decimals=2)}'
    canvas = cv2.putText(canvas, info_str, [50, 50], font, fontscale, (1,1,1), thickness, cv2.LINE_AA, False)
    
    # rows = map(lambda row: ' '.join(map(str, row)), routing_goal)

    # # Join the rows with newlines
    # routing_goal_str = '\n'.join(rows)


    # goal map
    R_y = 205
    # L_y = 2 * R_y
    index_l_x = 1205
    index_r_x = 1212
    
    
    row_r_x = 100*(dim-1)+200+50
    row_l_x = 100*(dim-1)+200+55
    
    # row_r_x = 1150
    # row_l_x = 1155
     
    # canvas = cv2.putText(canvas, f'L1 L2 D', (index_r_x, R_y), font, fontscale * 0.6, (1, 1, 1), thickness, cv2.LINE_AA, False)
    if routing_goal is not None:
        routing_goal = np.array(routing_goal)
        for i in range(len(routing_goal)):
            row_str = np.array2string(routing_goal[i])
            row_str = f'R{i+1}: {row_str}'
            canvas = cv2.putText(canvas, row_str, (row_r_x, R_y + (i+1) * 40), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
    
    L_y = R_y + (i+1) * 40
    if logis_goal is not None:        
        # canvas = cv2.putText(canvas, f'R1 R2 R3', (index_l_x, L_y), font, fontscale * 0.6, (1, 1, 1), thickness, cv2.LINE_AA, False)
        logis_goal = np.array(logis_goal)
        for i in range(len(logis_goal)):
            row_str = np.array2string(logis_goal[i])
            row_str = f'L{i+1}: {row_str}'
            canvas = cv2.putText(canvas, row_str, (row_l_x, L_y + (i+1) * 40), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
            
    
    # reward info 
    if reward_info is not None:
        arrival_reward = np.round(reward_info['arrived_dest_reward'], decimals=2)
        empty_fuel_reward = np.round(reward_info['empty_fuel_reward'], decimals=2)
         
        # if reward_info['arrived_dest_reward'] + reward_info['refueled_reward'] != team_reward:
        #     a = reward_info['arrived_dest_reward'] + reward_info['refueled_reward']
        #     b = team_reward
        #     raise RuntimeError("Incorrect Reward")

    else:
        arrival_reward = 0.00
        empty_fuel_reward = 0.00
        # refueled_reward = 0.00
        # 
    canvas = cv2.putText(canvas, f'Arrival: {arrival_reward}', (row_r_x, 125), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
    canvas = cv2.putText(canvas, f'No Fuel: {empty_fuel_reward}', (row_r_x, 165), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
    
    
    # canvas = cv2.putText(canvas, f'Arrival: {arrival_reward}', (1150, 125), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
    # canvas = cv2.putText(canvas, f'Refueling: {refueled_reward}', (1150, 165), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
    
    
    if log_dir != None:
        scenario = os.path.join(log_dir, f"videos/thread{rank}/episode{episode_num}")
        if not os.path.exists(scenario):
            os.makedirs(scenario)
        
    else:
        scenario = f"{os.getcwd()}/videos/thread{rank}/episode{episode_num}/"
        if not os.path.exists(scenario):
            os.makedirs(scenario)

    # Save image
    if save:
        # file_path = '../demo/img'
        # file_name = '{}.jpg'.format(datetime.now())
        # if not os.path.exists(file_path):
            # os.makedirs(file_path)
        # plt.savefig(os.path.join(file_path, file_name))
        cv2.imwrite('%s/frame_%d.png'%(scenario, curr_step), canvas[:,:,::-1])

if __name__ == '__main__':
    render(log_dir, 0, routing_info, logis_info, routing_goal, logis_goal, wave_intensity, current_step, dim, team_reward, reward_info,  save=True, rank = 100)