import os
import torch
from datetime import datetime
import numpy as np
import logging
import dgl
import torch.multiprocessing as mp
from gym.spaces import Discrete
import time

from HiTMAC.utils import saveObject, loadObject, setup_logger
from HiTMAC.model import A3C_Single_Het
from HiTMAC.shared_optim import SharedAdam

from ENV.environment_ocean import create_env

from ICHTDS.trainer_ocean_test import Trainer
from ICHTDS.multi_processing_ocean_test import MultiProcessTrainer
from ICHTDS.model import build_teacher_model, build_student_model
from ICHTDS.share_array import make_shared_array
from ICHTDS.config.RAS_config_10x10_IT_DAgger_MF_Het import get_config
from ICHTDS.build_graph import build_graph
import warnings

warnings.simplefilter(action='ignore', category=np.VisibleDeprecationWarning)
NUM_WORKERS = mp.cpu_count()

class Interactive_Runner(object):
    def __init__(self, args):
        # Training procedure requires both CPU and GPU for training
        # assert torch.cuda.is_available()
        print("CPU and GPU are available...")
        self.args = args

        # CPU Setting
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        self.device_cpu = torch.device('cpu')
        self.args.device_cpu = self.device_cpu
        
        # GPU Setting
        torch.cuda.manual_seed(args.seed)
        self.device_gpu = torch.device('cuda:' + str(args.gpu_ids))
        # self.device_gpu = torch.device('cpu')
        self.args.device_gpu = self.device_gpu
        if self.args.cuda_deterministic: 
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        # Set log directory
        current_time = datetime.now().strftime('%b%d_%H-%M')
        self.args.log_dir = os.path.join(args.log_dir, args.env_name, args.algorithm_name, str(args.seed), current_time)       

        # Set Student Model for imitation learning (gpu is device for training student policy, cpu will be used for collecting data and filling out buffer)
        self.st_env = create_env(args.student_env, args)
        self.st_training_policy = build_student_model(args, self.st_env.observation_space, self.st_env.action_space, self.device_gpu)
        self.st_collecting_policy = build_student_model(args, self.st_env.observation_space, self.st_env.action_space, self.device_cpu)
        self.st_collecting_policy.actor.load_state_dict(self.st_training_policy.actor.state_dict()) # Copy the parameters from GPU model to CPU model

        print(self.st_training_policy.actor)

        # Share wave information across whole threads
        make_shared_array(self.st_env.whole_intensity_data, name='wave_info')

        # Calculate batch size per each thread (demonstraions might be divided with remainder, and then discard this.)
        self.num_threads = self.args.num_threads
        self.batch_size = args.batch_size * args.num_mini_batch
        self.batch_size_per_thread = self.batch_size // self.num_threads
        
        self.args.batch_size_per_thread_batch = self.batch_size_per_thread // args.num_mini_batch
        self.args.batch_size_per_thread = self.args.batch_size_per_thread_batch * args.num_mini_batch

        # Set number of total expert queries across threads
        self.num_expert_query = args.num_expert_query

        # Interactive training setup
        self.args.num_threads_interactive_training = args.num_threads_interactive_training
        # self.args.num_episode_interactive_training_per_thread = args.num_episode_interactive_training // args.num_threads_interactive_training
        self.args.off_policy_rollout_mark_limit = args.off_policy_rollout_mark_limit
        
        # Set-up and Bring Expert Model (coordinator:high-level policy, executor:low-level policy) (cpu is only main device for expert policy)
        ############################################################################
        if self.args.load_executor_dir is not None:
            # base_env = create_env('Ocean-het-v1', args, rank = 1000)
            base_env = create_env(args.teacher_env, args, rank = 1000)
            self.exp_low_level_policy = A3C_Single_Het([np.zeros((1, 1, base_env.state_dim)), np.zeros((1, 1, base_env.state_dim))], 
                                        [[Discrete(base_env.naction)],[Discrete(base_env.naction)]], args)
            
            self.exp_low_level_policy = self.exp_low_level_policy.to(self.device_cpu)
            
            exp_low_saved_state = torch.load(
                self.args.load_executor_dir,  # 'trainedModel/best_executor.pth',
                map_location=lambda storage, loc: storage)
            
            self.exp_low_level_policy.load_state_dict(exp_low_saved_state['model'], strict=False)
            self.exp_low_level_policy.eval()
            self.exp_low_level_policy.share_memory()
        ###########################################################################
            
        # If we use MARWIL, we need to make teacher model on gpu
        self.exp_env = create_env(args.teacher_env, args, rank = 1000) # "rank = 1000" will not create wave information.
        self.exp_policy = build_teacher_model(self.exp_env.observation_space, self.exp_env.action_space, self.args, device=self.device_cpu)

        assert not self.args.use_MARWIL or self.args.use_Interactive_Training, "use_Interactive_Training must be True when use_MARWIL is True"

        if self.args.use_Interactive_Training and not self.args.use_Async_Training:
            if self.args.freeze_exp_encoder:
                for name, p in self.exp_policy.named_parameters():  # share parameters among threads, but not gradients
                    if self.args.freeze_exp_attention:
                        if name.startswith('encoder') or name.startswith('attention'):
                            p.requires_grad = False
                    else:
                        if name.startswith('encoder'):
                            p.requires_grad = False 
        
                    print(f"Layer: {name}, Parameter: {p}")
                for p in self.exp_policy.parameters(): # share prameters among threads, but not gradients
                    p.data.share_memory_() 
                        
            else:    
                for p in self.exp_policy.parameters(): # share prameters among threads, but not gradients
                    p.data.share_memory_()
        elif self.args.use_Interactive_Training and self.args.use_Async_Training: # share prameters and gradients among threads
            self.exp_policy.share_memory()
        else:
            self.exp_policy.share_memory()

        # transfer expert policy and optimizer
        assert self.args.load_coordinator_dir is not None

        exp_saved_state = torch.load(self.args.load_coordinator_dir, map_location=lambda storage, loc: storage)
        self.exp_policy.load_state_dict(exp_saved_state['model'], strict=False)

        if self.args.use_Async_Training:
            self.exp_optimizer = SharedAdam(self.exp_policy.parameters(), lr=self.args.exp_lr, amsgrad=self.args.exp_amsgrad)
            self.exp_optimizer.load_state_dict(exp_saved_state['optimizer'])
            self.exp_optimizer.share_memory()
        else:
            self.exp_optimizer = torch.optim.Adam(self.exp_policy.parameters(), lr=self.args.exp_lr, amsgrad=self.args.exp_amsgrad, weight_decay=self.args.exp_weight_decay)
            self.exp_optimizer.load_state_dict(exp_saved_state['optimizer'])

        self.exp_policy_MARWIL = build_teacher_model(self.exp_env.observation_space, self.exp_env.action_space, self.args, device=self.device_gpu)

        # Data collection directory (create a new directory for storing demonstraions used for training and aggregated dataset later)
        self.args.data_collect_dir = self.args.log_dir + "/data_collect"
        if not os.path.exists(self.args.data_collect_dir):
            os.makedirs(self.args.data_collect_dir)

        # setup multithread manager
        self.manager = mp.Manager()
        self.teacher_training_iters = self.manager.list()

        # Load dataset (for efficient memory usage, we construct data for each timestep from trajectory info rather than stroing whole information)
        self.load_demo(args.trajs_Buffer)

        # set up directory for storing suboptimal demo
        if self.args.use_suboptimal_point:
            self.sub_optimal_demo_traj_step = self.manager.list()
        else:
            self.sub_optimal_demo_traj_step = None

        # Setting for multi-thread processing (share expert policy models and student policy models)
        self.st_collecting_policy.actor.share_memory()

        # Transfer student model
        if self.args.transfer_model:
            if self.args.load_model_dir is not None:
                if not os.path.exists(self.args.load_model_dir):
                    raise FileNotFoundError(f"The directory {self.args.load_model_dir} does not exist.")
                fname = '{}/student_model_{}.pth'.format(self.args.load_model_dir, int(1750000))
                if not os.path.exists(fname):
                    raise FileNotFoundError(f"The file {fname} does not exist.")
                saved_state = torch.load(
                    fname,
                    map_location=lambda storage, loc: storage)
            self.st_training_policy.actor.load_state_dict(saved_state['model'], strict=False)
            self.st_collecting_policy.actor.load_state_dict(saved_state['model'], strict=False)
            self.st_training_policy.actor_optimizer.load_state_dict(saved_state['optimizer'])
            self.st_collecting_policy.actor_optimizer.load_state_dict(saved_state['optimizer'])
            # self.bc_policy.actor_optimizer.load_state_dict(saved_state['optimizer'])    

        # Logger Setting
        log = {}
        setup_logger('{}_log'.format(self.args.teacher_env), r'{0}/logger'.format(self.args.log_dir))
        log['{}_log'.format(self.args.teacher_env)] = logging.getLogger(
            '{}_log'.format(self.args.teacher_env))
        d_args = vars(self.args)
        for k in d_args.keys():
            log['{}_log'.format(self.args.teacher_env)].info('{0}: {1}'.format(k, d_args[k]))
            
        # Store pre-deficned graphs when fast_training is true and communication_range is full (since the graph structure will be same)
        if (self.args.fast_training):
            assert (self.args.communication_range == "full")
        if (self.args.fast_training) and (self.args.communication_range == "full"):
            self.args.pre_stored_graphs = True
            self.construct_pre_defined_graphs()
        else:
            self.args.pre_stored_graphs = False

        # set up for using expert data distribution
        if args.use_teacher_distribution_obs:
            self.expert_data = loadObject(self.args.exp_data_distribution)['exp_input_list']
        else:
            self.expert_data = None
        self.exp_feats = dict({key: self.manager.Queue() for key in ['gt_P_1', 'gt_P_2',  'gt_A', 'gt_global']})
        self.KDE_dict = self.manager.dict({key: None for key in ['P_1', 'P_2',  'A', 'global']})
        self.PCA_dict = self.manager.dict({key: None for key in ['P_1', 'P_2',  'A', 'global']})
        
    def construct_pre_defined_graphs(self):
        graph = build_graph(self.args, self.device_cpu)
        # place holder share_obs
        share_obs = [np.zeros((2*(self.args.num_P + self.args.num_A), 1))]
        # construct a batch graph
        self.graphs = []  # Store graphs in a persistent list attribute
        for i in range(self.args.batch_size_per_thread_batch * self.args.num_threads):
            self.graphs.append(graph.build_hetgraph(share_obs))
        batch_graph = dgl.batch(self.graphs)
        self.batch_graph = batch_graph.shared_memory(f"{self.args.seed}_batch_graph")
        # construct a individual graph
        individual_graph = graph.build_hetgraph(share_obs)
        self.individual_graph = individual_graph.shared_memory(f"{self.args.seed}_individual_graph")
             
    def shuffle_dataset(self):
        traj_keys = list(self.traj_step_dict.keys())

        if self.args.fix_the_number_of_dataset:
            # If there are more than 2*N keys, take the first N and the last N
            if len(traj_keys) > 2 * self.args.trajs_Buffer:
                first_N = traj_keys[:self.args.trajs_Buffer]
                last_N = traj_keys[-self.args.trajs_Buffer:]
                traj_keys = first_N + last_N
            # If there are not enough keys to take first N and last N separately, take all available keys
            else:
                traj_keys = traj_keys[:]

        np.random.shuffle(traj_keys)
        sublist_size, remainder = divmod(len(traj_keys), self.num_threads)

        # divide keys into sublists
        start = 0
        for i in range(self.num_threads):
            end = start + sublist_size + (1 if i < remainder else 0)
            self.traj_step_keys[f'thread_{i}'] = traj_keys[start:end]
            start = end

    def calculate_iterations(self):
        total_steps_per_thread = []
        for i in range(self.num_threads):
            traj_keys = self.traj_step_keys[f'thread_{i}']

            traj_steps = 0
            for key in traj_keys:
                count_flags = np.array(self.traj_step_dict[key])[:,2] & np.array(self.traj_step_dict[key])[:,3]
                num_flag_true = np.count_nonzero(count_flags == True)
                traj_steps += num_flag_true
            
            total_steps_per_thread.append(traj_steps)

        num_iters_per_thread = np.array(total_steps_per_thread) / self.batch_size_per_thread
        num_iters_per_thread = np.floor(np.array(total_steps_per_thread) / self.batch_size_per_thread)
        iters = min(num_iters_per_thread)
        return int(iters)

    # @profile
    def student_training(self, epoch):
        if epoch > 0:
            self.shuffle_dataset()
        iters = self.calculate_iterations()
        trainer.train_batch_student(epoch, iters)    

    def load_demo(self, trajs_Buffer=None):
        # Initial Imitation Learning Dataset
        trajs = len(os.listdir(self.args.demo_directory))
        # assert trajs >= trajs_Buffer
        if trajs_Buffer is not None:
            self.trajs = min(trajs, trajs_Buffer)

        self.traj_step_dict = self.manager.dict()
        # self.traj_step_dict = dict()

        for itraj in range(self.trajs):
            fname = '{}/trajectory_{}.pkl'.format(self.args.demo_directory, itraj)
            if os.path.exists(fname):
                tau = loadObject(fname)
            
            sample_count = len(tau["Act_List"])
            traj_step_list = []
            
            for step in range(sample_count):
                traj_step_list.append([itraj, step, True, True])

            self.traj_step_dict[itraj] = traj_step_list    
        
            fname = '{}/trajectory_{}.pkl'.format(self.args.data_collect_dir, itraj)
            saveObject(tau, fname)
        
        self.traj_step_keys = self.manager.dict()
        self.shuffle_dataset()

    def dataset_aggregation(self, epoch):
        trainer.dataset_aggregation(epoch)

    def update_PCA_KDE(self):
        data_size_per_thread = len(self.expert_data)//self.num_threads
        trainer.update_PCA_KDE(data_size_per_thread)
        # trainer.update_PCA_KDE(30)

    def teacher_training(self, epoch):
        trainer.train_batch_teacher_async(epoch)

    def eval_student(self, epoch):
        trainer.eval_student(epoch)
    
    def eval_teacher(self, epoch):
        trainer.eval_teacher(epoch)   


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = get_config()
    args = parser.parse_args()
    mp.set_start_method('spawn')
    Runner = Interactive_Runner(args)
    print("runner is created")  
    trainer = MultiProcessTrainer(Runner.args, Runner.st_training_policy, Runner.teacher_training_iters, Runner.exp_feats, Runner.expert_data, Runner.KDE_dict, Runner.PCA_dict,
                                  lambda: Trainer(Runner.args, Runner.st_collecting_policy, Runner.exp_policy, Runner.exp_policy_MARWIL, 
                                                  Runner.exp_optimizer, Runner.exp_low_level_policy, Runner.traj_step_dict, Runner.traj_step_keys, Runner.teacher_training_iters,
                                                  Runner.sub_optimal_demo_traj_step, Runner.exp_feats, Runner.expert_data, Runner.KDE_dict, Runner.PCA_dict))
    
    for epoch in range(args.epochs):
        Runner.student_training(epoch)

        Runner.eval_teacher(epoch)
        if args.use_Interactive_Training:
            if args.use_teacher_distribution_obs and (epoch % 5 == 0):
                Runner.update_PCA_KDE()
            Runner.teacher_training(epoch)

        if args.use_Dataset_Aggregation:    
            Runner.dataset_aggregation(epoch)


    print("Training is done")  
    
    
