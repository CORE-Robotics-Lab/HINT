import argparse


def get_config():
    # setting for whole pipeline
    parser = argparse.ArgumentParser(description='ocean config')
    parser.add_argument('--algorithm_name', default='ICHTDS_DAgger_IT_MF_Het')
    parser.add_argument('--epochs', default=200000, type=int, help='max epochs number for training')
    parser.add_argument('--gpu-ids', type=int, default=3, nargs='+', help='GPUs to use')
    parser.add_argument('--seed', type=int, default=20, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--test_seed', type=int, default=1500, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--exp_seed', type=int, default=1000, metavar='S', help='random seed (default: 1)')
    parser.add_argument("--seed_on_test_env", default = True)
    parser.add_argument("--seed_on_exp_env", default = True)
    parser.add_argument('--log-dir', default='/logs/', metavar='LG', help='folder to save logs')
    parser.add_argument('--student_eval_frequency', default=5000, metavar='LG', help='student_eval_frequency')
    parser.add_argument('--fix_the_number_of_dataset', default=True, metavar='LG', help='fix_the_number_of_dataset')
    parser.add_argument('--fast_training', default=True, help='prestore graph object before training, only possible when communication_range is full.')
    parser.add_argument('--cuda_deterministic', default=False, help='setting for cuda_deterministic, increase efficiency and reproducibility, but performance can decrease')
    
    # HiTMAC parameters (Teacher Policy, Pretrained Model)
    parser.add_argument('--model', default='multi-att-shap-het', metavar='M', help='multi-shapleyV|')
    parser.add_argument('--load-coordinator-dir', default='HiTMAC/trainedModel/fc_coordinator_21x21_nfire1_5keep_3hstep.pth', metavar='LMD', help='folder to load trained models from')
    # parser.add_argument('--load-coordinator-dir', default='HiTMAC/trainedModel/fc_coordinator_21x21_nfire2_5keep_3hstep.pth', metavar='LMD', help='folder to load trained models from')
    parser.add_argument('--load-executor-dir', default='HiTMAC/trainedModel/fc_executor_21x21.pth', metavar='LMD', help='folder to load trained models from')
    parser.add_argument('--lstm-out', type=int, default=128, metavar='LO', help='lstm output size')
    parser.add_argument('--include_time_feature', default=False, help='parameter which decide whether we use time feature in state')

    # setting for multi processing
    parser.add_argument('--num_threads', default=20, type=int, help='number of total assigned threads')
    parser.add_argument('--num_eval_threads', default=3, type=int, help='number of threads that will be also employed duing evaluation alongside training')
    parser.add_argument('--num_threads_interactive_training', default=20, type=int, help='number of threads for interactive training of teacher policy')
    parser.add_argument('--num_episode_interactive_training', default=40, type=int, help='num_episode_interactive_training')
    parser.add_argument('--num_expert_query', default=100, type=int, help='expert query number for dataset aggregation')


    # setting for imitation learning
    parser.add_argument('--demo-directory', type=str, default='/demos_21x21_fc_nfire1_5keep_3hstep')
    parser.add_argument('--batch_size', default=200, type=int, help='batch learning size')
    parser.add_argument("--n_rollout_threads", type=int, default=1, help="It is a place holder for replay buffer of HetNet, it should be one")
    parser.add_argument('--trajs_Buffer', default=4000, type=int, help='initial number of demonstrations')
    parser.add_argument('--num_mini_batch', default=10, type=int, help='number of mini batch, it means we collet num_mini_batch times dataset and randomly divide in to mini batches')

    # DAgger parameters
    parser.add_argument('--use_Dataset_Aggregation', default=True, help = 'True or False, it decides whether we collect labels for student actions from expert')
    parser.add_argument('--query_every_step', default=False, help = 'True or False, it decides whether we use teacher policy for query of actions for every step')
    parser.add_argument('--keep', default=1, metavar='KP', help='high-level policy interval parameter, it is set to 1 to label actions for student policy every step')
    parser.add_argument('--keep_teacher', default=5, metavar='KP', help='high-level policy interval parameter for HiTMAC')
    parser.add_argument('--student_entropy', type=float, default=0.01, metavar='T', help='parameter for entropy (default: 0.01)')
    parser.add_argument('--rollout_additional_steps', default=True, metavar='KP', help='collect_additional_steps to get te success or failure of exper query')
    parser.add_argument('--num_additional_steps', default=50, metavar='KP', help='collect_additional_steps to get te success or failure of exper query')

    # pseudo off policy training (interactive training)
    parser.add_argument('--use_Interactive_Training', default=True, help = 'True or False, it decides whether we train teacher policy')
    parser.add_argument('--use_augmented_reward_with_student', default=False, help = 'True or False, it decides whether we augment teacher reward with student reward')
    parser.add_argument('--student_reward_coefficient', type=float, default=0.1, help = 'coefficient of student reward')
    parser.add_argument('--use_Async_Training', default=True, help = 'True or False, it decides whether we train teacher policy')
    parser.add_argument('--use_teacher_distribution_obs', default=False, help = 'True or False, it decides whether we train teacher policy')
    parser.add_argument('--use_teacher_distribution_state', default=False, help = 'True or False, it decides whether we train teacher policy')
    parser.add_argument('--density_boundary', default=0.5, help = 'True or False, it decides whether we train teacher policy')
    parser.add_argument('--use_suboptimal_point', default=False, help = 'True or False, it decides whether we train teacher policy directly by using suboptimal points in dagger')
    parser.add_argument('--exp_lr', type=float, default=0.005, metavar='LR', help='learning rate (default: 0.0001)')
    parser.add_argument('--exp_amsgrad', default=True, metavar='AM', help='Adam optimizer amsgrad parameter')
    parser.add_argument('--exp_weight_decay', default=0.0, metavar='AM', help='Adam optimizer weight decazy parameter')
    parser.add_argument('--pseudo_off_policy_entropy', type=float, default=0.01, metavar='T', help='parameter for entropy (default: 0.01)')
    parser.add_argument('--clip_rho_threshold', type=float, default=1.0, metavar='T', help='parameter for clipping rho threshold (v-trace)')
    parser.add_argument('--clip_pg_rho_threshold', type=float, default=1.0, metavar='T', help='parameter for clipping rho pg threshold (v-trace)')
    parser.add_argument('--gamma_off_policy', type=float, default=0.9, metavar='G', help='discount factor for rewards (default: 0.99)')
    parser.add_argument('--off_policy_rollout_mark_limit', default=210, type=int, help='maximum step for rollout trajectories using student policy')
    parser.add_argument('--num_steps_IT', type=int, default=3, metavar='NS', help='number of forward steps in A3C for interactive training')
    parser.add_argument('--interactive_training_threshold', type=float, default=-0.5, help='threshold for starting interactive training')
    parser.add_argument('--freeze_exp_encoder', default=False, help = 'decide whether we train encoder part of expert model')
    parser.add_argument('--freeze_exp_attention', default=False, help = "decide whether we train a attention layer of expert model's encoder")
    
    # Manusal Filtering
    parser.add_argument('--filter_exp_query', default=True, help = 'True or False, it decides whether we use track the success or failure from expert queries')
    # parser.add_argument('--filter_exp_query', default=False, help = 'True or False, it decides whether we use track the success or failure from expert queries')

    # MARWIL parameters
    parser.add_argument('--use_MARWIL', default=False, help = 'True or False, it decides whether we use MARWIL for training target policy')
    parser.add_argument('--teacher_max_norm', default = 50, help = 'clip grad norm for expert model')
    parser.add_argument('--student_max_norm', default = 10, help = 'clip grad norm for target model')
    parser.add_argument('--beta_MARWIL', default=0.0, help = 'From 0 T0 1, it decides how much we apply the advantage value when training target policy')
    parser.add_argument('--gamma_MARWIL', type=float, default=0.9, metavar='G', help='discount factor for rewards (default: 0.99)')
    parser.add_argument('--num_steps_MARWIL', type=int, default=50, metavar='NS', help='number of forward steps in A3C (default: 300)')
    parser.add_argument('--moving_average_sqd_adv_norm_start', default=30, help='start value of c^2, we need to calculate it manually')
    parser.add_argument('--moving_average_sqd_adv_norm_update_rate', default=1e-08, help='moving_average_sqd_adv_norm_update_rate')
    parser.add_argument('--bc_logstd_coeff', default = 0.01, help='scaled logstd loss term encourages stochasticity')

    # Firecommander Env parameters
    parser.add_argument('--teacher_env', default='firecommander-het-v1', help='environment to train on (default: Ocean-v0|Ocean-v1), teacher environment')
    parser.add_argument('--student_env', default="firecommander-bc", help="student environement")

    parser.add_argument("--use_obs_instead_of_state", action='store_true', default=False, help="Whether to use global state or concatenated obs")
    parser.add_argument("--num_P", type=int, default=6, help="number of perception agents for PP/PCP")
    parser.add_argument("--num_A", type=int, default=4, help="number of action agents for PP/PCP")
    parser.add_argument("--num_X", type=int, default=0, help="number of X agents for 3-class problems")
    parser.add_argument('--vision', type=int, default=2, help="Vision of agents") # routing
    parser.add_argument("--dim", type=int, default=21, help="size of grid dimension")
    parser.add_argument('--mode', default='mixed', type=str, help='cooperative|competitive|mixed (default: mixed)')
    parser.add_argument("--episode_limit", type=int, default=210, help="max steps in a single episode before timing out")
    parser.add_argument('--reward_type', type=int, default=3, help="Reward type to use (0 -> negative timestep, 1 -> positive capture, 2 -> water dump penalty)")
    parser.add_argument('--nfires', type=int, default=1, help="Original number of fires")
    parser.add_argument('--fire_spread_off', action="store_true", default=False, help="Turn off fire spread")
    parser.add_argument('--no_stay', action="store_true", default=False, help="Whether predators have an action to stay in place")
    parser.add_argument('--max_wind_speed', type=float, default=None, help="Maximum speed of wind (default: grid size / 5)")
    parser.add_argument('--num_monitoring_area', type=int, default=9, help="number of monitoring_areas")
    parser.add_argument('--reward_structure', default='frequent', help = 'sparse or freqeunt, it decides the reward structure of the environment')
    
    parser.add_argument("--env_name", type=str, default='FireCommanderMulti', help="specify the name of environment")
    parser.add_argument('--tensor_obs', action="store_true", default=True, help="Do you want a tensorized observation?")
    parser.add_argument('--behavior_cloning', default=True, help="behavior cloning signal")
    parser.add_argument('--render_save', default=False, dest='render_save', action='store_true', help='render save')
    parser.add_argument('--simple_action_obs', default = True)
    parser.add_argument('--simple_perception_obs', default = True)

    # HetNet Actor parameters (Student Policy, Our Target for Training)
    parser.add_argument("--student_model", default="HetGAT",help="student model type")
    parser.add_argument("--num_comm_layers", type=int, default=2, help="number of communication layers")
    parser.add_argument("--hidden_size", type=int, default=128,help="Dimension of hidden layers for actor/critic networks")
    parser.add_argument("--hetnet_hidden_dim", type=int, default=16, help="Dimension of hidden layers for hetgat layers")
    parser.add_argument("--hetnet_num_heads", type=int, default=2, help="Dimension of prediction heads for hetnet") 
    parser.add_argument("--gain", type=float, default=0.01, help="The gain # of last action layer")
    parser.add_argument("--use_orthogonal", action='store_false', default=True, help="Whether to use Orthogonal initialization for weights and 0 initialization for biases")
    parser.add_argument("--use_policy_active_masks", action='store_false', default=True, help="by default True, whether to mask useless data in policy loss.")
    parser.add_argument("--use_naive_recurrent_policy", action='store_true', default=False, help='Whether to use a naive recurrent policy')
    parser.add_argument("--use_recurrent_policy", action='store_true', default=True, help='use a recurrent policy')
    parser.add_argument("--recurrent_N", type=int, default=1, help="The number of recurrent layers.")
    parser.add_argument("--use_LSTM", action='store_true',default=True, help="use LSTM instead of GRU, this not supported")
    parser.add_argument("--use_RNN", action='store_true',default=False, help="use RNN")
    parser.add_argument("--n_types", type=int, default=2, help="Number of agent classes")
    parser.add_argument("--with_state", type=bool, default=False, help="whether or not to add state in the graph composition")
    parser.add_argument("--with_two_state", type=bool, default=False, help="include two state nodes in the graph, ignored if --with_state is False")
    parser.add_argument("--lr", type=float, default=0.0001, help='learning rate (default: 5e-4)')
    parser.add_argument("--opti_eps", type=float, default=1e-5, help='RMSprop optimizer epsilon (default: 1e-5)')
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--bc_amsgrad", default=False)
    parser.add_argument("--communication_range", default="full",help="choose between half and full")
    # parser.add_argument("--communication_range", default="half",help="choose between half and full")

    # expert data distibution
    parser.add_argument('--exp_data_distribution', type=str, default='/ocean_expert_states.pkl', help='address for expert data distribution')
    parser.add_argument('--max_sample', default=50000, type=int, help='sample number for pca and kde')
    parser.add_argument('--latent_dim_pca', default=2, help='latent_dim for pca')
    
    # Utilities & Visualization
    parser.add_argument('--transfer-model', default = False)
    parser.add_argument('--load-model-dir', default=None, metavar='LMD', help='folder to load trained models from')
    parser.add_argument('--eval_plot', default=False, help='decide whether we visualize scenes in evaluation')
    parser.add_argument('--DAgger_plot', default=False, help ='decide whether we visualize scenes in DAgger')
    parser.add_argument('--off_policy_debug', default=False, help = 'True or False, it decides whether we debug off policy training')

    return parser