import cv2
import math
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.patches as mpatches
from matplotlib.patches import Circle 
import sys

# Drone image source
#<a href="https://www.flaticon.com/free-icons/smart-drone" title="smart drone icons">Smart drone icons created by Luvdat - Flaticon</a>
# <a href="https://www.flaticon.com/free-icons/drone" title="drone icons">Drone icons created by Freepik - Flaticon</a>

# Fire figher robot image source
# <a href="https://www.flaticon.com/free-icons/firefighting" title="firefighting icons">Firefighting icons created by Freepik - Flaticon</a>

# Fire image source
# <a href="https://www.flaticon.com/free-icons/fire" title="fire icons">Fire icons created by kosonicon - Flaticon</a>
# <a href="https://www.flaticon.com/free-icons/fire" title="fire icons">Fire icons created by alkhalifi design - Flaticon</a>

# Set the DISPLAY environment variable
# os.environ['DISPLAY'] = ':0'

# Set the QT_QPA_PLATFORM environment variable
# os.environ['QT_QPA_PLATFORM'] = 'offscreen'

# sys.path

def render(log_dir, episode_num, perception_locs, action_locs, vision, perception_goal=None, action_goal=None, fire_locs = None, 
           dis_fire_map = None, ign_points_locs = None, fire_prob = None, entropies = None, current_step=0, dim=0, team_return = 0.0, team_reward=0, save=False, rank = 100):

    font = cv2.FONT_HERSHEY_COMPLEX
    fontscale = 1
    fontcolor = (0, 0, 0)
    thickness = 2

    curr_step = current_step    
    canvas = np.ones((100 * dim + 200, 100 * dim + 700, 3)) * 255
    
    # Color the frame with intensity
    # Color interpolation between (60, 80, 200)(intensity=0) to (230, 245, 255)(intensity=1)
    for i in range(dim):
        for j in range(dim):
            canvas[100*i+100:100*i+200, 100*j+100:100*j+200, 0] = 220
            canvas[100*i+100:100*i+200, 100*j+100:100*j+200, 1] = 255 
            canvas[100*i+100:100*i+200, 100*j+100:100*j+200, 2] = 220 

    # return canvas

    current_file_dir = os.path.dirname(os.path.abspath(__file__))

    # Put perception agents and actiontics agents
    # read the icon
    icon_size = 80
    perception_img_path = os.path.join(current_file_dir, 'drone.png')
    perception_img = cv2.imread(perception_img_path, cv2.IMREAD_UNCHANGED)
    
    action_img_path = os.path.join(current_file_dir, 'firefighter.png')
    action_img = cv2.imread(action_img_path, cv2.IMREAD_UNCHANGED)

    fire_img_path = os.path.join(current_file_dir, 'fire.png')
    fire_img = cv2.imread(fire_img_path, cv2.IMREAD_UNCHANGED)
    fire_img_rgb = cv2.cvtColor(fire_img, cv2.COLOR_BGR2RGB)[:, :, :3]
    alpha_channel = fire_img[:, :, 3]
    _, mask = cv2.threshold(alpha_channel, 1, 255, cv2.THRESH_BINARY)
    fire_img_rgb[mask == 0] = [242, 126, 36]

    # perception_img = cv2.imread("perception.png", cv2.IMREAD_UNCHANGED)
    perception_icon_mask_orig = perception_img[:, :, 3]
    perception_icon_mask = cv2.resize(perception_icon_mask_orig, (icon_size, icon_size))
    perception_half_icon_mask = cv2.resize(perception_icon_mask_orig, (int(icon_size/2), icon_size))
    # action_img = cv2.imread("actiontics.png", cv2.IMREAD_UNCHANGED)
    action_icon_mask_orig = action_img[:, :, 3]
    action_icon_mask = cv2.resize(action_icon_mask_orig, (icon_size, icon_size))
    action_half_icon_mask = cv2.resize(action_icon_mask_orig, (int(icon_size/2), icon_size))

    fire_icon_mask_orig = fire_img_rgb[:, :, :3]
    fire_icon_mask = cv2.resize(fire_icon_mask_orig, (icon_size, icon_size))
    
    all_locs = np.vstack([perception_locs, action_locs])
    uniq_locs = np.unique(all_locs, axis=0)

    light_blue_color = np.array([233, 190, 247], dtype=np.uint8)  # Light Blue in BGR
    
    for loc in uniq_locs:
        # Adjust the region to 80x80 to match the resized icon size
        original_patch = canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 
                                100*loc[1]+100+50-int(icon_size/2):100*loc[1]+100+50+int(icon_size/2)]
        
        perception_num = np.count_nonzero(np.all(perception_locs == loc, axis=1))
        
        if perception_num >= 1:  # only perception agent is there, so render the perception agent
            vision_range = vision * 100  # Convert vision radius to pixel units (each cell is 100x100 pixels)
            start_x = max(100 * loc[0] + 100 - vision_range, 100)  # Limit to at least 100
            end_x = min(100 * loc[0] + 200 + vision_range, 100 * dim + 100)  # Limit to maximum X range
            start_y = max(100 * loc[1] + 100 - vision_range, 100)  # Limit to at least 100
            end_y = min(100 * loc[1] + 200 + vision_range, 100 * dim + 100)  # Limit to maximum Y range
            # Fill the vision area with light blue
            canvas[int(start_x):int(end_x), int(start_y):int(end_y)] = light_blue_color
            
    
    # Color the fireination position as red
    for fire_pos in ign_points_locs[:,:2].astype(np.int):
        canvas_fire_pos = [100 * fire_pos[0], 100 * fire_pos[1]]  # (x, y)
        canvas[canvas_fire_pos[0]+100: canvas_fire_pos[0]+200, canvas_fire_pos[1]+100:canvas_fire_pos[1]+200, 0] = 255
        canvas[canvas_fire_pos[0]+100: canvas_fire_pos[0]+200, canvas_fire_pos[1]+100:canvas_fire_pos[1]+200, 1] = 0
        canvas[canvas_fire_pos[0]+100: canvas_fire_pos[0]+200, canvas_fire_pos[1]+100:canvas_fire_pos[1]+200, 2] = 0

    for fire_pos in fire_locs:
        canvas_fire_pos = [100 * fire_pos[0], 100 * fire_pos[1]]  # Scaling for canvas
        canvas[canvas_fire_pos[0]+100+50-int(icon_size/2): canvas_fire_pos[0]+100+50+int(icon_size/2), 
               canvas_fire_pos[1]+100+50-int(icon_size/2):canvas_fire_pos[1]+100+50+int(icon_size/2)] = fire_icon_mask
        
        if dis_fire_map[fire_pos[0], fire_pos[1]]:
            canvas = cv2.putText(canvas, 'D', [100*fire_pos[1]+110, 100*fire_pos[0]+130], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)

    for loc in uniq_locs:
        # Adjust the region to 80x80 to match the resized icon size
        original_patch = canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 
                                100*loc[1]+100+50-int(icon_size/2):100*loc[1]+100+50+int(icon_size/2)]
        
        perception_num = np.count_nonzero(np.all(perception_locs == loc, axis=1))
        action_num = np.count_nonzero(np.all(action_locs == loc, axis=1))
        
        if action_num == 0:  # only perception agent is there, so render the perception agent  
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+100+50+int(icon_size/2), 0] = np.where(perception_icon_mask > 0, 135, original_patch[:, :, 0])
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+100+50+int(icon_size/2), 1] = np.where(perception_icon_mask > 0, 31, original_patch[:, :, 1])
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+100+50+int(icon_size/2), 2] = np.where(perception_icon_mask > 0, 120, original_patch[:, :, 2])

            canvas = cv2.putText(canvas, '%d' % perception_num, [100*loc[1]+150, 100*loc[0]+150], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)
            
            if perception_num == 1:
                index = np.where(np.all(perception_locs == loc, axis=1))[0][0]
                canvas = cv2.putText(canvas, f'P{index+1}', [100*loc[1]+110, 100*loc[0]+180], cv2.FONT_HERSHEY_SIMPLEX, fontscale * 0.5, (255, 255, 255), thickness, cv2.LINE_AA, False)
        
        elif perception_num == 0:  # only action agent is there, so render the action agent
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+100+50+int(icon_size/2), 0] = np.where(action_icon_mask > 0, 255, original_patch[:, :, 0])
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+100+50+int(icon_size/2), 1] = np.where(action_icon_mask > 0, 215, original_patch[:, :, 1])
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+100+50+int(icon_size/2), 2] = np.where(action_icon_mask > 0, 0, original_patch[:, :, 2])
            
            # Adjust the text position to fit the new icon size
            canvas = cv2.putText(canvas, '%d' % action_num, [100*loc[1]+150, 100*loc[0]+150], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)
            
            if action_num == 1:
                index = np.where(np.all(action_locs == loc, axis=1))[0][0]
                canvas = cv2.putText(canvas, f'A{index+1}', [100*loc[1]+110, 100*loc[0]+180], cv2.FONT_HERSHEY_SIMPLEX, fontscale * 0.5, (255, 255, 255), thickness, cv2.LINE_AA, False)
        
    
        else:  # both perception and action agents are together, so render both
            # Check ignition points within the vision range
            for ign_point in ign_points_locs[:, :2].astype(np.int):
                ign_x = 100 * ign_point[0]
                ign_y = 100 * ign_point[1]

                if start_x <= ign_x <= end_x and start_y <= ign_y <= end_y:
                    # Ignition point is within vision range, render it with the fire icon
                    canvas_fire_pos = [ign_x, ign_y]  # (x, y)
                    canvas[canvas_fire_pos[0]+100+50-int(icon_size/2): canvas_fire_pos[0]+100+50+int(icon_size/2), 
                           canvas_fire_pos[1]+100+50-int(icon_size/2): canvas_fire_pos[1]+100+50+int(icon_size/2)] = fire_icon_mask
            
            # Action agent takes the left half
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+150, 0] = np.where(action_half_icon_mask > 0, 255, original_patch[:, :int(icon_size/2), 0])
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+150, 1] = np.where(action_half_icon_mask > 0, 215, original_patch[:, :int(icon_size/2), 1])
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+100+50-int(icon_size/2):100*loc[1]+150, 2] = np.where(action_half_icon_mask > 0, 0, original_patch[:, :int(icon_size/2), 2])
            
            canvas = cv2.putText(canvas, '%d' % action_num, [100*loc[1]+125, 100*loc[0]+150], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)
            
            # Perception agent takes the right half
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+150:100*loc[1]+150+int(icon_size/2), 0] = np.where(perception_half_icon_mask > 0, 135, original_patch[:, int(icon_size/2):int(icon_size), 0])
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+150:100*loc[1]+150+int(icon_size/2), 1] = np.where(perception_half_icon_mask > 0, 31, original_patch[:, int(icon_size/2):int(icon_size), 1])
            canvas[100*loc[0]+100+50-int(icon_size/2):100*loc[0]+100+50+int(icon_size/2), 100*loc[1]+150:100*loc[1]+150+int(icon_size/2), 2] = np.where(perception_half_icon_mask > 0, 120, original_patch[:, int(icon_size/2):int(icon_size), 2])

            canvas = cv2.putText(canvas, '%d' % perception_num, [100*loc[1]+175, 100*loc[0]+150], font, fontscale, fontcolor, thickness, cv2.LINE_AA, False)


    # Draw grid
    # draw vertical lines
    for x in range(dim + 1):
        canvas = cv2.line(canvas, (100*x+100, 100), (100*x+100, 100*dim+100), color=(180, 180, 180), thickness=1)
        canvas = cv2.line(canvas, (100, 100*x+100), (100*dim+100, 100*x+100), color=(180, 180, 180), thickness=1)


    
    # cv2.imwrite('video/frame_%d.png' % f_num, canvas[:, :, ::-1])
    # img = Image.fromarray(canvas, "RGB")
    # img.save('video/frame_%d.png'%f_num)
    # return canvas

    # Write down the current step number and whether success or not
    info_str = f'Current Step: {curr_step}, Cumulative Reward: {np.round(team_return,decimals=2)}, Reward: {np.round(team_reward,decimals=2)}'
    canvas = cv2.putText(canvas, info_str, [50, 50], font, fontscale, (1,1,1), thickness, cv2.LINE_AA, False)
    
    # rows = map(lambda row: ' '.join(map(str, row)), perception_goal)

    # # Join the rows with newlines
    # perception_goal_str = '\n'.join(rows)


    # goal map
    R_y = 205
    L_y = 485
    index_l_x = 1205
    index_r_x = 1212
    
    
    row_r_x = 100*(dim-1)+200+50
    row_l_x = 100*(dim-1)+200+55
    
    # row_r_x = 1150
    # row_l_x = 1155
     
    # canvas = cv2.putText(canvas, f'L1 L2 D', (index_r_x, R_y), font, fontscale * 0.6, (1, 1, 1), thickness, cv2.LINE_AA, False)
    if perception_goal is not None:
        perception_goal = np.array(perception_goal)
        for i in range(len(perception_goal)):
            row_str = np.array2string(perception_goal[i])
            row_str = f'P{i+1}: {row_str}'
            canvas = cv2.putText(canvas, row_str, (row_r_x, R_y + (i+1) * 40), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
    if action_goal is not None:        
        # canvas = cv2.putText(canvas, f'R1 R2 R3', (index_l_x, L_y), font, fontscale * 0.6, (1, 1, 1), thickness, cv2.LINE_AA, False)
        action_goal = np.array(action_goal)

        if action_goal.ndim == 0:
            action_goal = [action_goal]  # Make it iterable
        for i in range(len(action_goal)):
            row_str = np.array2string(action_goal[i])
            row_str = f'A{i+1}: {row_str}'
            canvas = cv2.putText(canvas, row_str, (row_l_x, L_y + (i+1) * 40), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
            
    
    # canvas = cv2.putText(canvas, f'Arrival: {arrival_reward}', (1150, 125), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
    # canvas = cv2.putText(canvas, f'Refueling: {refueled_reward}', (1150, 165), font, fontscale * 0.8, (1, 1, 1), thickness, cv2.LINE_AA, False)
    
    
    if log_dir != None:
        scenario = os.path.join(log_dir, f"videos/thread{rank}/DT/episode{episode_num}")
        if not os.path.exists(scenario):
            os.makedirs(scenario)
        
    else:
        scenario = f"{os.getcwd()}/videos/thread{rank}/DT/episode{episode_num}/"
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

    # fire_prob_palette = None
    # if fire_prob is not None:
    #     fire_prob_map = (np.clip(fire_prob, 0, 1) * 255).astype(np.uint8)
    #     fire_prob_img = cv2.applyColorMap(fire_prob_map, cv2.COLORMAP_JET)
    #     fire_prob_palette = cv2.resize(fire_prob_img, (dim * 40, dim * 40), interpolation=cv2.INTER_NEAREST)
    #     fire_prob_palette = cv2.putText(fire_prob_palette, 'Fire Probability Map', (10, 30), font, fontscale * 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    #     if save:
    #         fire_prob_path = os.path.join(scenario, f'fire_prob_{curr_step}.png')
    #         cv2.imwrite(fire_prob_path, fire_prob_palette)

    # # ----- Create separate palette for Entropies -----
    # entropy_palette = None
    # if entropies is not None:
    #     entropies_norm = entropies - np.min(entropies)
    #     if np.max(entropies_norm) > 0:
    #         entropies_norm /= np.max(entropies_norm)
    #     entropies_map = (entropies_norm * 255).astype(np.uint8)
    #     entropy_img = cv2.applyColorMap(entropies_map, cv2.COLORMAP_VIRIDIS)
    #     entropy_palette = cv2.resize(entropy_img, (dim * 40, dim * 40), interpolation=cv2.INTER_NEAREST)
    #     entropy_palette = cv2.putText(entropy_palette, 'Entropy Map', (10, 30), font, fontscale * 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    #     if save:
    #         entropy_path = os.path.join(scenario, f'entropy_{curr_step}.png')
    #         cv2.imwrite(entropy_path, entropy_palette)
    

