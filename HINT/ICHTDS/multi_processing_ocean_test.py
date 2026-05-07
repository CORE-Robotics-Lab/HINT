import os
import time
from HiTMAC.utils import *
import psutil
import torch
import torch.multiprocessing as mp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
# from sklearn.decomposition import PCA
from tensorboardX import SummaryWriter
from scipy.stats import gaussian_kde
import random
import itertools
import seaborn as sns

class MultiProcessWorker(mp.Process):
    # TODO: Make environment init threadsafe
    def __init__(self, id, trainer_maker, comm, seed, *args, **kwargs):
        self.id = id
        self.seed = seed
        
        super(MultiProcessWorker, self).__init__()
        self.trainer = trainer_maker()
        self.comm = comm

        # allocate trainer id for accessing demo data
        self.trainer.id = id + 1
        self.trainer.set_up_seed()
        # self.set_cpu_affinity(self.trainer.id)

    def run(self):
        # self.set_cpu_affinity(self.trainer.id)
        torch.manual_seed(self.seed + self.id + 1)
        np.random.seed(self.seed + self.id + 1)

        while True:
            task = self.comm.recv()
            if type(task) == list:
                task, msg = task
                if task == 'run_batch':
                    iter_epoch = msg
                elif task == 'dataset_aggregation':
                    epoch = msg
                elif task == 'update_adv_sqrd_norm':
                    updated_adv_sqrd_norm = msg
                elif task == 'run_train_teacher':
                    first_run, use_suboptimal_point = msg
                elif task == 'run_train_teacher_async':
                    num_episode_per_thread, use_suboptimal_point = msg
                elif task == "collect_exp_state":
                    data_size = msg    
 
            if len(task) == 3:
                task, epoch, query_info = task
                        
            if task == 'quit':
                return
            
            elif task == 'initiation':
                self.trainer.initiation()

            elif task == 'initiation_teacher':
                self.trainer.initiation_teacher()     

            elif task == 'run_batch':
                buffer = self.trainer.run_batch(iter_epoch)
                self.comm.send((buffer, self.trainer.id))
                # self.trainer.run_batch(iter_epoch)
            
            elif task == "collect_exp_state":
                done = self.trainer.collect_exp_state(data_size)  
                self.comm.send(done)

            # elif task == 'train_sample':
            #     # temporary
            #     self.trainer.policy.actor.to(self.trainer.args.training_device)
            #     self.trainer.policy.actor.tpdv = dict(dtype=torch.float32, device=self.trainer.args.training_device)
            #     self.trainer.policy.actor.gat.device = self.trainer.args.training_device
            #     # self.trainer.policy.actor.hetgcn.device = self.trainer.args.training_device
            #     self.trainer.exp_policy.to(self.trainer.args.training_device)
            #     self.trainer.exp_policy.ShapleyVcritic.device = self.trainer.args.training_device
                
            #     loss = self.trainer.train_sample()
            #     self.comm.send(loss)

            elif task == "change_device":
                # temporary
                self.trainer.policy.actor.to(self.trainer.args.device)
                self.trainer.policy.actor.tpdv = dict(dtype=torch.float32, device=self.trainer.args.device)
                self.trainer.policy.actor.gat.device = self.trainer.args.device
                self.trainer.exp_policy.to(self.trainer.args.device)
                self.trainer.exp_policy.ShapleyVcritic.device = self.trainer.args.device          

            elif task == 'send_grads':
                grads = []
                for p in self.trainer.params:
                    if p._grad is not None:
                        grads.append(p._grad.data)       

                self.comm.send(grads)

            elif task == 'get_adv_sqrd_norm':
                adv_sqrd_norm = self.trainer.moving_average_sqd_adv_norm    
                self.comm.send(adv_sqrd_norm) 

            elif task == 'update_adv_sqrd_norm':
                self.trainer.moving_average_sqd_adv_norm = updated_adv_sqrd_norm        

            elif task == 'send_exp_grads':
                exp_grads = []
                for p in self.trainer.exp_params:
                    if p._grad is not None:
                        exp_grads.append(p._grad.data)        

                self.comm.send(exp_grads)

            elif task == 'dataset_aggregation':
                itraj, suboptimal_demo_rate = self.trainer.dataset_aggregation(epoch)
                self.comm.send((itraj, suboptimal_demo_rate))

            elif task == 'teacher_policy_evaluation':
                results = self.trainer.teacher_policy_evaluation()
                self.comm.send(results)

            elif task == 'student_policy_evaluation':
                results = self.trainer.student_policy_evaluation()
                self.comm.send(results)

            elif task == 'run_train_teacher':
                loss, done, demo_count = self.trainer.run_train_teacher(first_run, use_suboptimal_point)
                self.comm.send((loss, done, demo_count))

            elif task == 'run_train_teacher_async':
                loss, done, demo_count = self.trainer.run_train_teacher_async(num_episode_per_thread, use_suboptimal_point)
                self.comm.send((loss, done, demo_count))   

            elif task == 'train_sample_teacher':
                self.trainer.train_sample_teacher()


class MultiProcessTrainer(object):
    def __init__(self, args, training_policy, teacher_training_iters, exp_feats, expert_data, KDE_dict, PCA_dict,  trainer_maker):
        os.environ["OMP_NUM_THREADS"] = "1"
        self.args = args
        self.comms = []
        self.trainer = trainer_maker()
        self.trainer.id = 0
        self.trainer.set_up_seed()
        self.trainer.training_policy = training_policy
        # itself will do the same job as workers
        self.nworkers = args.num_threads - 1

        for i in range(self.nworkers):
            comm, comm_remote = mp.Pipe()
            self.comms.append(comm)
            worker = MultiProcessWorker(i, trainer_maker, comm_remote, seed=args.seed)
            worker.start()

        self.grads = None
        self.worker_grads = None

        self.exp_grads = None
        self.worker_exp_grads = None

        self.adv_sqrd_norms = None

        self.current_iter = 0
        self.current_iter_teacher = 0
        self.current_epoch_teacher = 0

        self.writer= SummaryWriter(os.path.join(self.args.log_dir, 'Test')) # this line makes directory if it does not exist
        
        # evaluation for target policy
        self.iterations = []
        self.success_ratio_aggregates_mean = []
        self.success_ratio_aggregates_std = []
        self.avg_rewards_aggregates = []
        self.std_rewards_aggregates = []
        self.avg_steps_aggregates_mean = []
        self.avg_steps_aggregates_std = []

        # evaluation for expert policy
        self.exp_success_ratio_aggregates_mean = []
        self.exp_success_ratio_aggregates_std = []
        self.exp_avg_rewards_aggregates = []
        self.exp_std_rewards_aggregates = []
        self.exp_avg_steps_aggregates_mean = []
        self.exp_avg_steps_aggregates_std = []

        # suboptimal demo status from DAgger
        self.suboptimal_demo_status = []
        self.suboptimal_demo_status_std = []
        
        self.train_teacher_flag = False
        self.teacher_training_iters = teacher_training_iters

        # data queue for expert data distribution
        self.exp_feats = exp_feats
        self.expert_data = expert_data
        self.KDE_dict = KDE_dict
        self.PCA_dict = PCA_dict


    def quit(self):
        for comm in self.comms:
            comm.send('quit')

    def obtain_moving_adv_sqrd_norm(self):
        if self.adv_sqrd_norms is None:
            self.adv_sqrd_norms = []
            self.adv_sqrd_norms.append(self.trainer.moving_average_sqd_adv_norm)

            for comm in self.comms:
                comm.send('get_adv_sqrd_norm')

                adv_sqrd_norm = comm.recv()
                self.adv_sqrd_norms.append(adv_sqrd_norm)

    def obtain_grad_pointers(self):
        # only need perform this once
        if self.grads is None:
            self.grads = []
            for p in self.trainer.params:
                if p._grad is not None:
                    self.grads.append(p._grad.data)

        if self.worker_grads is None:
            self.worker_grads = []
            for comm in self.comms:
                comm.send('send_grads')

                grad = comm.recv()
                self.worker_grads.append(grad)

    def obtain_grad_pointers_teacher(self):
        # only need perform this once
        if self.exp_grads is None:
            self.exp_grads = []
            for p in self.trainer.exp_params:
                if p._grad is not None:
                    self.exp_grads.append(p._grad.data)


        if self.worker_exp_grads is None:
            self.worker_exp_grads = []
            for i, comm in enumerate(self.comms):
                if i < self.num_training_threads_teacher - 1:
                    comm.send('send_exp_grads')
                    
                    exp_grad = comm.recv()
                    self.worker_exp_grads.append(exp_grad)
                else:
                    continue
    
    def update_PCA_KDE(self, data_size):
        for comm in self.comms:
            comm.send(['collect_exp_state', data_size])
        done = self.trainer.collect_exp_state(data_size)
        for comm in self.comms:
            done = comm.recv()

        self.gt_exp_feat_P_1_list = self.get_data_from_queue(self.exp_feats['gt_P_1'])
        self.gt_exp_feat_P_2_list = self.get_data_from_queue(self.exp_feats['gt_P_2'])
        self.gt_exp_feat_A_list = self.get_data_from_queue(self.exp_feats['gt_A'])
        self.gt_exp_feat_global_list = self.get_data_from_queue(self.exp_feats['gt_global'])

        reducer_P_1 = PCA(n_components=self.args.latent_dim_pca)
        reducer_P_2 = PCA(n_components=self.args.latent_dim_pca)
        reducer_A = PCA(n_components=self.args.latent_dim_pca)
        reducer_global = PCA(n_components=self.args.latent_dim_pca)

        reducer_P_1.fit(self.gt_exp_feat_P_1_list)  # Fit only on ground truth data
        reducer_P_2.fit(self.gt_exp_feat_P_2_list)  # Fit only on ground truth data
        reducer_A.fit(self.gt_exp_feat_A_list)
        reducer_global.fit(self.gt_exp_feat_global_list) 

        reduced_data_gt_P_1 = reducer_P_1.transform(self.gt_exp_feat_P_1_list)
        reduced_data_gt_P_2 = reducer_P_2.transform(self.gt_exp_feat_P_2_list)
        reduced_data_gt_A = reducer_A.transform(self.gt_exp_feat_A_list)
        reduced_data_gt_global = reducer_global.transform(self.gt_exp_feat_global_list)

        kde_P_1 = gaussian_kde(reduced_data_gt_P_1.T, bw_method="scott")
        kde_P_2 = gaussian_kde(reduced_data_gt_P_2.T, bw_method="scott")
        kde_A = gaussian_kde(reduced_data_gt_A.T, bw_method="scott")
        kde_global = gaussian_kde(reduced_data_gt_global.T, bw_method="scott")

        self.KDE_dict["P_1"] = kde_P_1
        self.KDE_dict["P_2"] = kde_P_2
        self.KDE_dict["A"] = kde_A
        self.KDE_dict["global"] = kde_global

        self.PCA_dict["P_1"] = reducer_P_1
        self.PCA_dict["P_2"] = reducer_P_2
        self.PCA_dict["A"] = reducer_A
        self.PCA_dict["global"] = reducer_global

        if self.args.eval_plot:
            self.plot_PCA(reduced_data_gt_global, "exp_feat_global")


        print("pca and Kde are successfully constructed")
    
    def plot_PCA(self, gt, file_name):
        num_components = min(self.args.latent_dim_pca, gt.shape[1])
        combinations = list(itertools.combinations(range(num_components), 2))

        # Create separate figures for gt and cp
        fig_gt, axes_gt = plt.subplots(len(combinations), 1, figsize=(7, len(combinations) * 5))

        if len(combinations) == 1:
            axes_gt = [axes_gt]

        for i, (comp_x, comp_y) in enumerate(combinations):
            # Expert States figure (GT)
            ax_gt = axes_gt[i]
            kde_gt = sns.kdeplot(data=np.vstack([gt[:, comp_x], gt[:, comp_y]]).T, 
                                shade=True, kernel="gau", cmap="Blues", bw="scott", gridsize=100, cut=3, ax=ax_gt)

            # Manually add a color bar
            sm_gt = plt.cm.ScalarMappable(cmap="Blues")
            sm_gt.set_array([])
            cbar_gt = ax_gt.figure.colorbar(sm_gt, ax=ax_gt)
            cbar_gt.set_label('Density')

            ax_gt.set_xlabel(f'Principal Component {comp_x + 1}')
            ax_gt.set_ylabel(f'Principal Component {comp_y + 1}')
            ax_gt.set_title('Expert States (GT)')
            ax_gt.grid(True)

            # DAgger States figure (CP)
        plt.tight_layout()
        fig_gt.savefig('%s/%s_pca_pairwise_plots_gt.png' % (self.args.log_dir, file_name))
        plt.close(fig_gt)

    def get_data_from_queue(self, queue):
        data = []
        max_sample = self.args.max_sample
        while not queue.empty():
            data.append(queue.get())

        data = np.concatenate(data, axis = 0)

        if len(data) > max_sample:
            indices = np.random.choice(len(data), max_sample, replace=False)
            data = data[indices]

        return data
                          

    def train_batch_student(self, epoch, iters):
        # run workers in parallel
        for comm in self.comms:
            comm.send('initiation')
        self.trainer.initiation()    

        for iter in range(iters):
            t0= time.time()
            # run workers in paralleld
            for comm in self.comms:
                comm.send(['run_batch', (iter, epoch)])

            # store data from sub buffers to total buffer
            sub_buffer = self.trainer.run_batch((iter, epoch))
            self.trainer.total_buffer.insert_sub_buffer(sub_buffer, self.trainer.id)
            
            for comm in self.comms:
                sub_buffer, sub_buffer_id = comm.recv()
                self.trainer.total_buffer.insert_sub_buffer(sub_buffer, sub_buffer_id)
            
            # print(f"time taken for collecting data{time.time()-t0}")
            
            # mix buffer
            self.trainer.mix_buffer()     
                
            # check if workers are finished
            for _ in range(self.args.num_mini_batch):
                
                # test student policy every 5k steps
                if (self.current_iter % self.args.student_eval_frequency) == 0:
                    self.eval_student(epoch)
                
                # temporary
                # self.trainer.policy.actor.to(self.args.training_device)
                # self.trainer.policy.actor.tpdv = dict(dtype=torch.float32, device=self.args.training_device)
                # self.trainer.policy.actor.gat.device = self.args.training_device
                # self.trainer.exp_policy.to(self.args.training_device)
                # self.trainer.exp_policy.ShapleyVcritic.device = self.args.training_device

                # device = self.args.training_device

                # all_on_device = all(param.device == device for param in self.trainer.policy.actor.parameters())

                # if all_on_device:
                #     print(f"All parameters are on {device}")
                # else:
                #     print(f"Not all parameters are on {device}")
                
             
                # for comm in self.comms:
                #     comm.send('train_sample')

                # need to align models
                loss = self.trainer.train_sample()   
                
                if self.args.use_MARWIL:
                    policy_loss_list = []
                    adv_sqrd_mean_list = []
                    moving_avg_sqd_adv_list = []

                    policy_loss_list.append(loss["policy_loss"])
                    adv_sqrd_mean_list.append(loss["advantages_squared_mean"])
                    moving_avg_sqd_adv_list.append(loss["moving_average_sqd_adv_norm"])
                    
                    # for comm in self.comms:
                    #     loss = comm.recv() 
                    #     policy_loss_list.append(loss["policy_loss"])
                    #     adv_sqrd_mean_list.append(loss["advantages_squared_mean"])
                    #     moving_avg_sqd_adv_list.append(loss["moving_average_sqd_adv_norm"])
                    
                    print(f"Training Student/ Number of Training Thread: {len(policy_loss_list)}")

                    policy_avg_loss = sum(policy_loss_list)/len(policy_loss_list)
                    adv_sqrd_mean_avg = sum(adv_sqrd_mean_list)/len(adv_sqrd_mean_list)
                    moving_avg_sqd_adv = sum(moving_avg_sqd_adv_list)/len(moving_avg_sqd_adv_list)

                    self.writer.add_scalar('policy_training_loss', policy_avg_loss, self.current_iter)
                    self.writer.add_scalar('adv_sqrd_mean_avg', adv_sqrd_mean_avg, self.current_iter)
                    self.writer.add_scalar('moving_avg_sqd_adv', moving_avg_sqd_adv, self.current_iter)

                    self.current_iter += 1
                    
                else:    
                    policy_loss_list = []
                    policy_loss_list.append(loss["policy_loss"])
                    # for comm in self.comms:
                    #     loss = comm.recv() 
                    #     policy_loss_list.append(loss["policy_loss"])
                    
                    print(f"number of Training thread: {len(policy_loss_list)}")    
                    policy_avg_loss = sum(policy_loss_list)/len(policy_loss_list)
                    self.writer.add_scalar('policy_training_loss', policy_avg_loss, self.current_iter)
                    self.current_iter += 1

                # update the model
                self.trainer.training_policy.actor_optimizer.step()

                # add gradients of workers
                # self.obtain_grad_pointers()
                # if self.args.use_MARWIL:
                    
                #     for i in range(len(self.grads)):
                #         for g in self.worker_grads:
                #             self.grads[i] += g[i]
                #         self.grads[i] /= self.args.num_threads

                #     torch.nn.utils.clip_grad_norm_(self.trainer.params, self.args.student_max_norm)    

                #     # update the model
                #     self.trainer.policy.actor_optimizer.step()
                #     # self.trainer.exp_optimizer.step()

                #     # plot gradient flow for debugging    
                #     # self.plot_grad_flow(self.trainer.policy.actor.named_parameters())

                # else:    
                #     for i in range(len(self.grads)):
                #         for g in self.worker_grads:
                #             self.grads[i] += g[i]
                #         self.grads[i] /= self.args.num_threads

                #     # plot gradient flow for debugging    
                #     # self.plot_grad_flow(self.trainer.policy.actor.named_parameters())

                #     # update the model
                #     self.trainer.policy.actor_optimizer.step()

                # temporary
                # self.trainer.policy.device = self.args.device
                
                
                
                # self.trainer.policy.actor.to(self.args.device)
                # self.trainer.policy.actor.tpdv = dict(dtype=torch.float32, device=self.args.device)
                # self.trainer.policy.actor.gat.device = self.args.device
                # # self.trainer.policy.actor.hetgcn.device = self.args.device
                # self.trainer.exp_policy.to(self.args.device)
                # self.trainer.exp_policy.ShapleyVcritic.device = self.args.device




                # for comm in self.comms:
                #     comm.send('change_device')

                # temporary
                # print(f"time taken for only forward and backward{time.time()-t_1}")

            # Copy the parameters from GPU model to CPU model
            self.trainer.policy.actor.load_state_dict(self.trainer.training_policy.actor.state_dict())

            # progress info
            iter_info = 'Learning Progress_epoch_{}: {}/{}, Time: {}'.format(epoch, iter+1, iters, time.time()-t0)
            print(iter_info)
            if self.args.use_MARWIL:
                print(f"policy loss: {policy_avg_loss}")
            else:
                print(f"policy loss: {policy_avg_loss}")


    def train_batch_teacher(self, epoch):
        self.num_training_threads_teacher = self.args.num_threads_interactive_training
        self.num_episodes_teacher = self.args.num_episode_interactive_training_per_thread

        for i, comm in enumerate(self.comms):
            if i < self.num_training_threads_teacher-1:
                comm.send('initiation_teacher')
            else:
                continue    
        self.trainer.initiation_teacher()

        done_threads = np.zeros((self.num_training_threads_teacher,1))

        first_run = True

        while not np.sum(done_threads) > self.args.num_episode_interactive_training:
            # print(done_threads)
            t0 = time.time()
            exp_policy_loss_list = []
            exp_value_loss_list = []
            exp_entropies_list = []

            # roll out trajectories with student policy and teacher policy and then update parameters of teacher
            for i, comm in enumerate(self.comms):
                if i < self.num_training_threads_teacher-1:
                    comm.send(['run_train_teacher', first_run])
                else:
                    continue    
            loss, done = self.trainer.run_train_teacher(first_run)
            first_run = False

            if done:
                done_threads[0] += 1

            exp_policy_loss_list.append(loss["exp_policy_loss"])
            exp_value_loss_list.append(loss["exp_value_loss"])
            exp_entropies_list.append(loss["exp_entropies"])

            for i, comm in enumerate(self.comms):
                if i < self.num_training_threads_teacher-1:
                    loss, done = comm.recv() 
                
                    if done:
                        done_threads[i+1] += 1

                    exp_policy_loss_list.append(loss["exp_policy_loss"])
                    exp_value_loss_list.append(loss["exp_value_loss"])
                    exp_entropies_list.append(loss["exp_entropies"])
                else:
                    continue    
                
            print(f"Training Teacher/ Number of Working Thread: {len(exp_policy_loss_list)}")

            exp_policy_avg_loss = sum(exp_policy_loss_list)/len(exp_policy_loss_list)
            exp_value_avg_loss = sum(exp_value_loss_list)/len(exp_value_loss_list)
            exp_avg_entropies = sum(exp_entropies_list)/len(exp_entropies_list)

            self.writer.add_scalar('exp_policy_training_loss', exp_policy_avg_loss, self.current_iter_teacher)
            self.writer.add_scalar('exp_value_training_loss', exp_value_avg_loss, self.current_iter_teacher)
            self.writer.add_scalar('exp_avg_entropies', exp_avg_entropies, self.current_iter_teacher)

            self.current_iter_teacher += 1
            self.obtain_grad_pointers_teacher()

            for i in range(len(self.exp_grads)):
                for g in self.worker_exp_grads:
                    self.exp_grads[i] += g[i]
                # self.exp_grads[i] /= self.num_training_threads_teacher

            self.trainer.exp_optimizer.step()
            print(f"exp_policy_loss: {exp_policy_avg_loss}, exp_value_loss: {exp_value_avg_loss}, exp_entropies: {exp_avg_entropies}")
            print(f'Learning Teacher Progress_epoch_{epoch}: {np.sum(done_threads)}/{self.args.num_episode_interactive_training}, Time: {time.time()-t0}'
        )
            
    def train_batch_teacher_async(self, epoch):
        # settings 
        if self.args.use_suboptimal_point:
            self.num_training_threads_teacher = self.args.num_threads_interactive_training
            num_sub_optimal_points_per_thread = len(self.trainer.sub_optimal_demo_traj_step) // self.num_training_threads_teacher
            num_episode_per_thread = self.args.num_episode_interactive_training// self.num_training_threads_teacher

            if num_sub_optimal_points_per_thread < num_episode_per_thread:
                num_episode_per_thread = num_sub_optimal_points_per_thread
            random.shuffle(self.trainer.sub_optimal_demo_traj_step)
        else:
            self.num_training_threads_teacher = self.args.num_threads_interactive_training
            num_episode_per_thread = self.args.num_episode_interactive_training//self.num_training_threads_teacher

        exp_policy_loss_list = []
        exp_value_loss_list = []
        exp_entropies_list = []

        # initiate teacher
        for i, comm in enumerate(self.comms):
            if i < self.num_training_threads_teacher-1:
                comm.send('initiation_teacher')
            else:
                continue    
        self.trainer.initiation_teacher()

        # initialize teacher training iters (maange and monitor training iters in threads)
        del self.teacher_training_iters[:]
        self.teacher_training_iters[:] = [0] * self.num_training_threads_teacher

        # list = [i for i in self.teacher_training_iters]


        # start threads to train teacher
        train_flag = True
        t0 = time.time()
        for i, comm in enumerate(self.comms):
            if i < self.num_training_threads_teacher-1:   
                comm.send(['run_train_teacher_async', (num_episode_per_thread, self.args.use_suboptimal_point)])
            else:
                continue    
        loss, done, demo_count = self.trainer.run_train_teacher_async(num_episode_per_thread, self.args.use_suboptimal_point)
        assert demo_count == num_episode_per_thread
        exp_policy_loss_list.append(loss["exp_policy_loss"])
        exp_value_loss_list.append(loss["exp_value_loss"])
        exp_entropies_list.append(loss["exp_entropies"])

        # iterate distributed thread until they reach certain number of episodes
        while train_flag:
            if all(num_trained_episode >= num_episode_per_thread for num_trained_episode in self.teacher_training_iters):
                train_flag = False
                # list = [i for i in self.teacher_training_iters]
            else:
                # list = [i for i in self.teacher_training_iters]
                train_flag = True
            

        for i, comm in enumerate(self.comms):
            if i < self.num_training_threads_teacher-1:
                loss, done, demo_count = comm.recv()
                # print(demo_count)
                assert demo_count == num_episode_per_thread
                exp_policy_loss_list.append(loss["exp_policy_loss"])
                exp_value_loss_list.append(loss["exp_value_loss"])
                exp_entropies_list.append(loss["exp_entropies"])
            else:
                continue    
                
        print(f"Training Teacher Done, Number of Working Thread: {len(exp_policy_loss_list)}")


        exp_policy_avg_loss = np.mean(exp_policy_loss_list)
        exp_value_avg_loss = np.mean(exp_value_loss_list)
        exp_avg_entropies = np.mean(exp_entropies_list)

            
        self.writer.add_scalar('exp_policy_training_loss', exp_policy_avg_loss, self.current_epoch_teacher)
        self.writer.add_scalar('exp_value_training_loss', exp_value_avg_loss, self.current_epoch_teacher)
        self.writer.add_scalar('exp_avg_entropies', exp_avg_entropies, self.current_epoch_teacher)
        self.current_epoch_teacher += 1
            
        print(f"exp_policy_loss: {exp_policy_avg_loss}, exp_value_loss: {exp_value_avg_loss}, exp_entropies: {exp_avg_entropies}")
        print(f'Learning Teacher Progress_epoch_{epoch}: {np.sum(self.teacher_training_iters)}/{(num_episode_per_thread)*self.num_training_threads_teacher}, Time: {time.time()-t0}')

        # it will remove all contents in the shared dictionary
        if self.args.use_suboptimal_point:
            del self.trainer.sub_optimal_demo_traj_step[:]


    def train_batch_teacher_direct(self, epoch):
        self.num_training_threads_teacher = self.args.num_threads_interactive_training
        # self.sub_optimal_demo_traj_step = [[122, 70], [120, 60], [120, 120], [122, 110], [121, 180], [122, 100],
        #                                    [120, 190], [120, 180], [120, 70], [122, 60], [120, 130], [122, 80],
        #                                    [121, 40], [122, 50], [120, 40], [120, 150], [122, 120], [122, 0],
        #                                    [121, 140], [122, 90], [121, 160], [121, 90], [120, 50], [121, 130],
        #                                    [121, 70], [120, 140], [121, 60], [120, 20], [120, 80], [121, 80],
        #                                    [120, 160], [121, 50], [120, 170], [120, 110], [120, 100], [121, 190],
        #                                    [122, 130], [120, 30], [120, 90], [120, 10], [121, 150], [121, 170], [121, 30]]
        
        # self.sub_optimal_demo_traj_step = [[230, 0], [220, 10], [220, 20], [220, 30], [230, 50], [220, 40], [230, 60], [230, 70], 
        #                                    [220, 50], [230, 80], [220, 60], [230, 90], [220, 70], [230, 100], [220, 80], [230, 110], 
        #                                    [220, 90], [230, 120], [220, 100], [230, 130], [220, 110], [220, 120], [220, 130], [220, 140], 
        #                                    [220, 150], [220, 160], [220, 170], [220, 180], [220, 190], [221, 30], [221, 40], [221, 50], [221, 60], 
        #                                    [221, 70], [221, 80], [221, 90], [221, 130], [221, 140], [221, 150], [221, 160], [221, 170], [221, 180], 
        #                                    [221, 190], [234, 20], [234, 50], [223, 50], [224, 10], [224, 20], [224, 30], [224, 40], [225, 40], [235, 50], 
        #                                    [235, 60], [225, 50], [235, 70], [225, 60], [225, 70], [225, 80], [225, 90], [225, 100], [236, 30], [225, 110], 
        #                                    [225, 120], [225, 130], [225, 140], [225, 150], [225, 160], [225, 170], [225, 180], [225, 190], [226, 20], [237, 70], 
        #                                    [237, 80], [237, 90], [237, 110], [237, 120], [237, 130], [237, 140], [237, 150], [228, 20], [237, 160], [228, 30], 
        #                                    [237, 170], [237, 180], [228, 40], [237, 190], [238, 180], [238, 190], [239, 0]]

        # self.sub_optimal_demo_traj_step = [[225, 50], [225, 60], [225, 70], [225, 80], [225, 90], [225, 100], [225, 110], [225, 120], [225, 130], 
        #                                    [225, 140], [225, 150], [225, 160], [225, 170], [225, 180], [225, 190],
        #                                    [225, 50], [225, 60], [225, 70], [225, 80], [225, 90], [225, 100], [225, 110], [225, 120], [225, 130], 
        #                                    [225, 140], [225, 150], [225, 160], [225, 170], [225, 180], [225, 190],
        #                                    [225, 50], [225, 60], [225, 70], [225, 80], [225, 90], [225, 100], [225, 110], [225, 120], [225, 130], 
        #                                    [225, 140], [225, 150], [225, 160], [225, 170], [225, 180], [225, 190],
        #                                    [225, 50], [225, 60], [225, 70], [225, 80], [225, 90], [225, 100], [225, 110], [225, 120], [225, 130], 
        #                                    [225, 140], [225, 150], [225, 160], [225, 170], [225, 180], [225, 190]]

        # self.sub_optimal_demo_traj_step = [[225, 20], [225, 30], [225, 40], [225, 50], [225, 60], [225, 70], [225, 80], [225, 90], [225, 100], [225, 110], [225, 120], [225, 130], 
        #                                    [225, 140], [225, 150], [225, 160], [225, 170], [225, 180], [225, 190]]
        
        num_sub_optimal_points_per_thread = len(self.trainer.sub_optimal_demo_traj_step) // self.num_training_threads_teacher
        # num_sub_optimal_points_per_thread = len(self.sub_optimal_demo_traj_step) // self.num_training_threads_teacher
        num_episode_per_thread = self.args.num_episode_interactive_training// self.num_training_threads_teacher

        if num_sub_optimal_points_per_thread < num_episode_per_thread:
            num_episode_per_thread = num_sub_optimal_points_per_thread



        for i, comm in enumerate(self.comms):
            if i < self.num_training_threads_teacher-1:
                comm.send('initiation_teacher')
            else:
                continue    
        self.trainer.initiation_teacher()

        random.shuffle(self.trainer.sub_optimal_demo_traj_step)

        done_threads = np.zeros((self.num_training_threads_teacher,1))

        first_run = True

        # while not np.all(done_threads >= num_sub_optimal_points_per_thread + num_episode_per_thread):
        while not np.all(done_threads >= num_episode_per_thread):
            # print(done_threads)
            t0 = time.time()
            exp_policy_loss_list = []
            exp_value_loss_list = []
            exp_entropies_list = []

            # roll out trajectories with student policy and teacher policy and then update parameters of teacher
            for i, comm in enumerate(self.comms):
                if i < self.num_training_threads_teacher-1:
                    # pseudo off policy rollout based on suboptimal point in trajectory
                    if done_threads[i+1] < num_episode_per_thread:
                        comm.send(['run_train_teacher', (first_run, True)])
                    # if prepared suboptimal points are all consumed, then convert to normal pseudo off policy rollout
                    else:
                        comm.send(['run_train_teacher', (first_run, False)])
                else:
                    continue
            
            if done_threads[0] < num_episode_per_thread:    
                loss, done, demo_count = self.trainer.run_train_teacher(first_run, True)
            else:
                loss, done, demo_count = self.trainer.run_train_teacher(first_run, False)
            
            first_run = False

            if done:
                done_threads[0] = demo_count

            exp_policy_loss_list.append(loss["exp_policy_loss"])
            exp_value_loss_list.append(loss["exp_value_loss"])
            exp_entropies_list.append(loss["exp_entropies"])

            for i, comm in enumerate(self.comms):
                if i < self.num_training_threads_teacher-1:
                    loss, done, demo_count = comm.recv() 
                
                    if done:
                        done_threads[i+1] = demo_count

                    exp_policy_loss_list.append(loss["exp_policy_loss"])
                    exp_value_loss_list.append(loss["exp_value_loss"])
                    exp_entropies_list.append(loss["exp_entropies"])
                else:
                    continue    
                
            print(f"Training Teacher/ Number of Working Thread: {len(exp_policy_loss_list)}")

            # exp_policy_avg_loss = sum(exp_policy_loss_list)/len(exp_policy_loss_list)
            # exp_value_avg_loss = sum(exp_value_loss_list)/len(exp_value_loss_list)
            # exp_avg_entropies = sum(exp_entropies_list)/len(exp_entropies_list)

            exp_policy_avg_loss = sum(exp_policy_loss_list)
            exp_value_avg_loss = sum(exp_value_loss_list)
            exp_avg_entropies = sum(exp_entropies_list)

            
            self.writer.add_scalar('exp_policy_training_loss', exp_policy_avg_loss, self.current_iter_teacher)
            self.writer.add_scalar('exp_value_training_loss', exp_value_avg_loss, self.current_iter_teacher)
            self.writer.add_scalar('exp_avg_entropies', exp_avg_entropies, self.current_iter_teacher)

            self.current_iter_teacher += 1
            self.obtain_grad_pointers_teacher()

            for i in range(len(self.exp_grads)):
                for g in self.worker_exp_grads:
                    self.exp_grads[i] += g[i]
                # self.exp_grads[i] /= self.num_training_threads_teacher

            self.trainer.exp_optimizer.step()
            print(f"exp_policy_loss: {exp_policy_avg_loss}, exp_value_loss: {exp_value_avg_loss}, exp_entropies: {exp_avg_entropies}")
            print(f'Learning Teacher Progress_epoch_{epoch}: {np.sum(done_threads)}/{(num_episode_per_thread)*self.num_training_threads_teacher}, Time: {time.time()-t0}'
        )

        # it will remove all contents in the shared dictionary
        del self.trainer.sub_optimal_demo_traj_step[:]
        # list = [i for i in self.trainer.sub_optimal_demo_traj_step]

    def dataset_aggregation(self, epoch):
        t0= time.time()
        for comm in self.comms:
            comm.send(['dataset_aggregation', epoch])
        itraj, suboptimal_demo_rate = self.trainer.dataset_aggregation(epoch)

        itraj_list = []
        suboptimal_demo_status = []
        itraj_list.append(itraj)
        suboptimal_demo_status.append(suboptimal_demo_rate)
        for comm in self.comms:
            itraj, suboptimal_demo_rate = comm.recv()
            itraj_list.append(itraj)
            suboptimal_demo_status.append(suboptimal_demo_rate)

        iter_info = 'Dataset Aggregation_{}, Time: {}, suboptimal_demo:{}'.format(epoch, time.time()-t0, np.mean(suboptimal_demo_status))
        self.writer.add_scalar('eval/suboptimal_demo_mean', np.mean(suboptimal_demo_status), epoch)
        self.writer.add_scalar('eval/suboptimal_demo_std', np.std(suboptimal_demo_status), epoch)
        self.writer.add_scalar('eval/suboptimal_demo_mean_per_iter', np.mean(suboptimal_demo_status), self.current_iter)
        self.writer.add_scalar('eval/suboptimal_demo_std_per_iter', np.std(suboptimal_demo_status), self.current_iter)
        print(iter_info)
        print(itraj_list)

        print(self.trainer.sub_optimal_demo_traj_step)

        self.suboptimal_demo_status.append(np.mean(suboptimal_demo_status))
        self.suboptimal_demo_status_std.append(np.std(suboptimal_demo_status))

        self.suboptimal_demo_status_display(plot=True)

    def suboptimal_demo_status_display(self, plot):
        if plot:
            plt.figure(num=1, figsize=(10, 6), clear=True)
            
            mean_values = np.array(self.suboptimal_demo_status)
            std_values = np.array(self.suboptimal_demo_status_std)

            epochs = np.arange(len(mean_values))

            plt.plot(epochs, mean_values, label='Suboptimal Demo Rate Status', color='b')
            plt.fill_between(epochs, mean_values - std_values, mean_values + std_values, 
                             color='b', alpha=0.2, label='Standard Deviation')

            plt.xlabel('Epoch')
            plt.ylabel('Suboptimal Demo Rate')
            plt.title('Suboptimal Demo Rate Status with Standard Deviation')
            plt.legend()
            plt.grid(True)
            plt.savefig(f"{self.args.log_dir}/suboptimal_demo_rate_status.png")
            plt.close()


    def eval_student(self, epoch):
        num_eval_threads = self.args.num_eval_threads

        # Initialize result arrays
        interim_avg_rewards = np.zeros((num_eval_threads, 1))
        interim_std_rewards = np.zeros((num_eval_threads, 1))
        interim_success_ratio = np.zeros((num_eval_threads, 1))
        interim_avg_steps = np.zeros((num_eval_threads, 1))


        for i, comm in enumerate(self.comms):
            if i < num_eval_threads:
                comm.send('student_policy_evaluation')
            else:
                continue    

        for i, comm in enumerate(self.comms):
            if i < num_eval_threads:
                target_results = comm.recv()
                interim_avg_rewards[i] = target_results["avg_reward"]
                interim_std_rewards[i] = target_results["std_reward"]
                interim_success_ratio[i] = target_results["success_ratio"]
                interim_avg_steps[i] = target_results["avg_steps"]
            else:
                continue    
    
        self.iterations.append(self.current_iter)
        self.avg_rewards_aggregates.append(np.mean(interim_avg_rewards))
        self.std_rewards_aggregates.append(np.mean(interim_std_rewards))
        self.success_ratio_aggregates_mean.append(np.mean(interim_success_ratio))
        self.success_ratio_aggregates_std.append(np.std(interim_success_ratio))
        self.avg_steps_aggregates_mean.append(np.mean(interim_avg_steps))
        self.avg_steps_aggregates_std.append(np.std(interim_avg_steps))

        # log evaluatin for target policy
        self.writer.add_scalar('eval/avg_reward', np.mean(interim_avg_rewards), epoch)
        self.writer.add_scalar('eval/std_reward', np.mean(interim_std_rewards), epoch)
        self.writer.add_scalar('eval/success_ratio_mean', np.mean(interim_success_ratio), epoch)
        self.writer.add_scalar('eval/avg_steps_mean', np.mean(interim_avg_steps), epoch)
        self.writer.add_scalar('eval/success_ratio_std', np.std(interim_success_ratio), epoch)
        self.writer.add_scalar('eval/avg_steps_std', np.std(interim_avg_steps), epoch)

        self.writer.add_scalar('eval/avg_reward_per_iter', np.mean(interim_avg_rewards), self.current_iter)
        self.writer.add_scalar('eval/std_reward_per_iter', np.mean(interim_std_rewards), self.current_iter)
        self.writer.add_scalar('eval/success_ratio_per_iter', np.mean(interim_success_ratio), self.current_iter)
        self.writer.add_scalar('eval/avg_steps_mean_per_iter', np.mean(interim_avg_steps), self.current_iter)
        self.writer.add_scalar('eval/success_ratio_std_per_iter', np.std(interim_success_ratio), self.current_iter)
        self.writer.add_scalar('eval/avg_steps_std_per_iter', np.std(interim_avg_steps), self.current_iter)

        # Log individual thread results
        for i in range(num_eval_threads):
            self.writer.add_scalar(f'eval/thread_{i}/avg_reward', interim_avg_rewards[i].item(), epoch)
            self.writer.add_scalar(f'eval/thread_{i}/std_reward', interim_std_rewards[i].item(), epoch)
            self.writer.add_scalar(f'eval/thread_{i}/success_ratio', interim_success_ratio[i].item(), epoch)
            self.writer.add_scalar(f'eval/thread_{i}/avg_steps', interim_avg_steps[i].item(), epoch)

            self.writer.add_scalar(f'eval/thread_{i}/avg_reward_per_iter', interim_avg_rewards[i].item(), self.current_iter)
            self.writer.add_scalar(f'eval/thread_{i}/std_reward_per_iter', interim_std_rewards[i].item(), self.current_iter)
            self.writer.add_scalar(f'eval/thread_{i}/success_ratio_per_iter', interim_success_ratio[i].item(), self.current_iter)
            self.writer.add_scalar(f'eval/thread_{i}/avg_steps_per_iter', interim_avg_steps[i].item(), self.current_iter)

        self.eval_dispaly(plot=True)

        # model_dir = os.path.join(self.args.log_dir, f'student_model_{epoch}.pth')
        model_dir = os.path.join(self.args.log_dir, f'student_model_{self.current_iter}.pth')
        state_to_save = {"model":self.trainer.training_policy.actor.state_dict(),
                         "optimizer":self.trainer.training_policy.actor_optimizer.state_dict()}
        # state_to_save = {"model":self.trainer.policy.actor.state_dict(),
        #                  "optimizer": self.trainer.policy.actor_optimizer.state_dict()}
        if self.current_iter % (2*self.args.student_eval_frequency) == 0:
            torch.save(state_to_save, model_dir)
        
        print(interim_success_ratio)
        if np.mean(interim_success_ratio) > self.args.interactive_training_threshold:
            self.train_teacher_flag = True
        else:
            self.train_teacher_flag = False


    def eval_teacher(self, epoch):
        num_eval_threads = self.args.num_eval_threads

        # Initialize result arrays
        interim_exp_avg_rewards = np.zeros((num_eval_threads, 1))
        interim_exp_std_rewards = np.zeros((num_eval_threads, 1))
        interim_exp_success_ratio = np.zeros((num_eval_threads, 1))
        interim_exp_avg_steps = np.zeros((num_eval_threads, 1))

        for i, comm in enumerate(self.comms):
            if i < num_eval_threads:
                comm.send('teacher_policy_evaluation')
            else:
                continue    

        for i, comm in enumerate(self.comms):
            if i < num_eval_threads:
                exp_results = comm.recv()
                interim_exp_avg_rewards[i] = exp_results["exp_avg_reward"]
                interim_exp_std_rewards[i] = exp_results["exp_std_reward"]
                interim_exp_success_ratio[i] = exp_results["exp_success_ratio"]
                interim_exp_avg_steps[i] = exp_results["exp_avg_steps"]
            else:
                continue    
            

        self.exp_avg_rewards_aggregates.append(np.mean(interim_exp_avg_rewards))
        self.exp_std_rewards_aggregates.append(np.mean(interim_exp_std_rewards))
        self.exp_success_ratio_aggregates_mean.append(np.mean(interim_exp_success_ratio))
        self.exp_success_ratio_aggregates_std.append(np.std(interim_exp_success_ratio))
        self.exp_avg_steps_aggregates_mean.append(np.mean(interim_exp_avg_steps))
        self.exp_avg_steps_aggregates_std.append(np.std(interim_exp_avg_steps))

        # log evaluatin for expert policy
        self.writer.add_scalar('eval/exp_avg_reward', np.mean(interim_exp_avg_rewards), epoch)
        self.writer.add_scalar('eval/exp_std_reward', np.mean(interim_exp_std_rewards), epoch)
        self.writer.add_scalar('eval/exp_success_ratio_mean', np.mean(interim_exp_success_ratio), epoch)
        self.writer.add_scalar('eval/exp_avg_steps_mean', np.mean(interim_exp_avg_steps), epoch)
        self.writer.add_scalar('eval/exp_success_ratio_std', np.std(interim_exp_success_ratio), epoch)
        self.writer.add_scalar('eval/exp_avg_steps_std', np.std(interim_exp_avg_steps), epoch)

        self.writer.add_scalar('eval/exp_avg_reward_per_iter', np.mean(interim_exp_avg_rewards), self.current_iter)
        self.writer.add_scalar('eval/exp_std_reward_per_iter', np.mean(interim_exp_std_rewards), self.current_iter)
        self.writer.add_scalar('eval/exp_success_ratio_per_iter', np.mean(interim_exp_success_ratio), self.current_iter)
        self.writer.add_scalar('eval/exp_avg_steps_mean_per_iter', np.mean(interim_exp_avg_steps), self.current_iter)
        self.writer.add_scalar('eval/exp_success_ratio_std_per_iter', np.std(interim_exp_success_ratio), self.current_iter)
        self.writer.add_scalar('eval/exp_avg_steps_std_per_iter', np.std(interim_exp_avg_steps), self.current_iter)

        # Log per-thread results
        for i in range(num_eval_threads):
            self.writer.add_scalar(f'eval/teacher_thread_{i}/avg_reward', interim_exp_avg_rewards[i].item(), epoch)
            self.writer.add_scalar(f'eval/teacher_thread_{i}/std_reward', interim_exp_std_rewards[i].item(), epoch)
            self.writer.add_scalar(f'eval/teacher_thread_{i}/success_ratio', interim_exp_success_ratio[i].item(), epoch)
            self.writer.add_scalar(f'eval/teacher_thread_{i}/avg_steps', interim_exp_avg_steps[i].item(), epoch)

            self.writer.add_scalar(f'eval/teacher_thread_{i}/avg_reward_per_iter', interim_exp_avg_rewards[i].item(), self.current_iter)
            self.writer.add_scalar(f'eval/teacher_thread_{i}/std_reward_per_iter', interim_exp_std_rewards[i].item(), self.current_iter)
            self.writer.add_scalar(f'eval/teacher_thread_{i}/success_ratio_per_iter', interim_exp_success_ratio[i].item(), self.current_iter)
            self.writer.add_scalar(f'eval/teacher_thread_{i}/avg_steps_per_iter', interim_exp_avg_steps[i].item(), self.current_iter)
        self.eval_exp_dispaly(plot=True)

        model_dir = os.path.join(self.args.log_dir, f'teacher_model_{epoch}.pth')
        state_to_save = {"model":self.trainer.exp_policy.state_dict(),
                         "optimizer": self.trainer.exp_optimizer.state_dict()}
        if epoch % 4 == 0:
            torch.save(state_to_save, model_dir)    
            


    # plot utils code
    def training_curve_display(self, plot=False):
        if plot:
            plt.figure(num=1, figsize=(10, 6), clear=True)
            plt.plot(self.training_losses, label='Cross Entropy Loss')
            plt.xlabel('Iterations')
            plt.ylabel('Cross Entropy Loss')
            plt.title('Training Curve')
            plt.legend()
            plt.grid(True)
            plt.savefig('%s/training curve.png'%(self.args.log_dir))
            plt.close()

    def eval_exp_dispaly(self, plot=False):
        avg_rewards = np.array(self.exp_avg_rewards_aggregates)
        std_rewards = np.array(self.exp_std_rewards_aggregates)
        success_ratio = np.array(self.exp_success_ratio_aggregates_mean)
        avg_steps = np.array(self.exp_avg_steps_aggregates_mean)

        success_ratio_std = np.array(self.exp_success_ratio_aggregates_std)
        avg_steps_std = np.array(self.exp_avg_steps_aggregates_std)
        time_steps = np.arange(len(avg_rewards))
        

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 18), sharex=True)
        ax1.errorbar(time_steps, avg_rewards, yerr=std_rewards, fmt='-o', capsize=5, color='blue')
        ax1.set_ylabel('Episode Return')

        ax2.plot(time_steps, success_ratio, '-o', color='green')
        ax2.fill_between(time_steps, success_ratio-success_ratio_std, success_ratio+success_ratio_std, color='green', alpha=0.2)
        ax2.set_ylabel('Success Ratio')
        ax2.set_xlabel('Epochs')

        ax3.plot(time_steps, avg_steps, '-o', color='blue')
        ax3.fill_between(time_steps, avg_steps-avg_steps_std, avg_steps+avg_steps_std, color='blue', alpha=0.2)
        ax3.set_ylabel('Avg steps taken')
        ax3.set_xlabel('Epochs')

        ax1.grid(True)
        ax2.grid(True)
        ax3.grid(True)

        plt.grid(True)
        plt.savefig('%s/Eval Expert Results.png'%(self.args.log_dir))
        plt.close(fig)
            

    def eval_dispaly(self, plot=False):
        avg_rewards = np.array(self.avg_rewards_aggregates)
        std_rewards = np.array(self.std_rewards_aggregates)
        success_ratio = np.array(self.success_ratio_aggregates_mean)
        avg_steps = np.array(self.avg_steps_aggregates_mean)

        success_ratio_std = np.array(self.success_ratio_aggregates_std)
        avg_steps_std = np.array(self.avg_steps_aggregates_std)
        # time_steps = np.arange(len(avg_rewards))
        time_steps = np.array(self.iterations)
        

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 18), sharex=True)
        ax1.errorbar(time_steps, avg_rewards, yerr=std_rewards, fmt='-o', capsize=5, color='blue')
        ax1.set_ylabel('Episode Return')

        ax2.plot(time_steps, success_ratio, '-o', color='green')
        ax2.fill_between(time_steps, success_ratio-success_ratio_std, success_ratio+success_ratio_std, color='green', alpha=0.2)
        ax2.set_ylabel('Success Ratio')
        ax2.set_xlabel('Epochs')

        ax3.plot(time_steps, avg_steps, '-o', color='blue')
        ax3.fill_between(time_steps, avg_steps-avg_steps_std, avg_steps+avg_steps_std, color='blue', alpha=0.2)
        ax3.set_ylabel('Avg steps taken')
        ax3.set_xlabel('Epochs')

        ax1.grid(True)
        ax2.grid(True)
        ax3.grid(True)

        plt.grid(True)
        plt.savefig('%s/Eval Results.png'%(self.args.log_dir))
        plt.close(fig)

    def plot_grad_flow(self, named_parameters):
        '''Plots the gradients flowing through different layers in the net during training.
        Can be used for checking for possible gradient vanishing / exploding problems.
        
        Usage: Plug this function in Trainer class after loss.backwards() as 
        "plot_grad_flow(self.model.named_parameters())" to visualize the gradient flow'''
        plt.figure(figsize=(13, 8))
        plt.subplots_adjust(bottom=0.5)

        ave_grads = []
        max_grads= []
        layers = [] 
        for n, p in named_parameters:
            if(p.requires_grad) and ("weight" in n) and (p.grad is not None):
                layers.append(n)
                ave_grads.append(p.grad.abs().mean())
                max_grads.append(p.grad.abs().max())
        plt.bar(np.arange(len(max_grads)), max_grads, alpha=1.0, lw=1, color="c")
        plt.bar(np.arange(len(max_grads)), ave_grads, alpha=1.0, lw=1, color="b")
        plt.hlines(0, 0, len(ave_grads)+1, lw=2, color="k" )
        plt.xticks(range(0,len(ave_grads), 1), layers, rotation="vertical")
        plt.xlim(left=0, right=len(ave_grads))
        # plt.ylim(bottom = -0.001, top=0.01) # zoom in on the lower gradient regions
        plt.xlabel("Layers")
        plt.ylabel("average gradient")
        plt.title("Gradient flow")
        plt.grid(True)
        plt.legend([Line2D([0], [0], color="c", lw=4),
                    Line2D([0], [0], color="b", lw=4),
                    Line2D([0], [0], color="k", lw=4)], ['max-gradient', 'mean-gradient', 'zero-gradient'],
                    loc='upper right')
        
        gradient_flow_dir = self.args.log_dir + "/gradient_flow"
        if not os.path.exists(gradient_flow_dir):
            os.makedirs(gradient_flow_dir) 
        plt.savefig('%s/gradient_flow_step_%s.png'%(gradient_flow_dir, self.current_iter))                        