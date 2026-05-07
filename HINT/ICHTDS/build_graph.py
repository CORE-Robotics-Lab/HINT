import dgl
from Decentralized_algorithms.onpolicy.algorithms.hetgat.graphs.graph_utils import get_graph_connections_full, get_graph_connections 
import numpy as np

class build_graph:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        
        self.n_agents = args.num_P + args.num_A
        if self.args.communication_range == "half":
            self.comm_range_P = self.args.dim // 2 
            self.comm_range_A = self.args.dim // 2
        elif self.args.communication_range == "full":
            self.comm_range_P = -1
            self.comm_range_A = -1
            
        # graph basic setting
        if self.args.with_state:
            if self.args.with_two_state:
                # Not sure about the original code
                # num_nodes_dict = {'P': self.args.num_P, 'A': self.args.num_A, 'state': 3}
                self.num_nodes_dict = {'P': self.args.num_P, 'A': self.args.num_A, 'state': self.args.num_P + self.args.num_A}  # 3}
            else:
                # Not sure about the original code
                # num_nodes_dict = {'P': self.args.num_P, 'A': self.args.num_A, 'state': 1}
                self.num_nodes_dict = {'P': self.args.num_P, 'A': self.args.num_A, 'state': self.args.num_A}
        else:
            self.num_nodes_dict = {'P': self.args.num_P, 'A': self.args.num_A}   

    def build_hetgraph_3class(self, inputs):
        '''builds heterograph with 3 agent types'''
        if self.args.with_state:
            if self.args.with_two_state:
                num_nodes_dict = {'P': self.args.num_P, 'A': self.args.num_A, 'X': self.args.num_X, 'state': 3}
            else:
                num_nodes_dict = {'P': self.args.num_P, 'A': self.args.num_A, 'X': self.args.num_X, 'state': 1}
        else:
            num_nodes_dict = {'P': self.args.num_P, 'A': self.args.num_A,'X': self.args.num_X}
        
        PnP, PnA, AnP, AnA, PnX, AnX, XnX, XnP, XnA = [], [], [], [],[], [], [], [],[]
        P_i = range(self.args.num_P)
        A_i = range(self.args.num_P, self.args.num_P + self.args.num_A)
        X_i = range(self.args.num_P + self.args.num_A, self.args.num_P + self.args.num_A+self.args.num_X)
        
        for p1 in P_i:
            for x2 in range(self.args.num_P + self.args.num_A + self.args.num_X):
                if p1 != x2:
                    if x2 < self.args.num_P:
                        PnP.append([p1, x2]) 
                    elif x2 < self.args.num_P + self.args.num_A:
                        PnA.append([p1, x2])
                    else:
                        PnX.append([p1, x2])
            
        for a1 in A_i:
            for x2 in range(self.args.num_P + self.args.num_A + self.args.num_X):
                if a1 != x2:
                    if x2 < self.args.num_P:
                        AnP.append([a1, x2])
                    elif x2 < self.args.num_P + self.args.num_A:
                        AnA.append([a1, x2])
                    else:
                        AnX.append([a1, x2])
                        
        for x1 in X_i:
            for x2 in range(self.args.num_P + self.args.num_A + self.args.num_X):
                if x2 < self.args.num_P:
                    XnP.append([x1, x2])
                elif x2 < self.args.num_P + self.args.num_A:
                    XnA.append([x1, x2])
                else:
                    XnX.append([x1, x2])
                    
        data_dict = {}
        p2p_u, a2p_u, p2a_u, a2a_u = [], [], [], []
        p2p_v, a2p_v, p2a_v, a2a_v = [], [], [], []
        p2x_u, a2x_u, x2x_u, x2p_u, x2a_u = [], [], [], [], []
        p2x_v, a2x_v, x2x_v, x2p_v, x2a_v = [], [], [], [], []
        
        for i in range(len(PnP)):
            p2p_u.append(PnP[i][0])
            p2p_v.append(PnP[i][1])
        
        for i in range(len(PnA)):
            p2a_u.append(PnA[i][0])
            p2a_v.append(PnA[i][1] - self.args.num_P)

        for i in range(len(AnP)):
            a2p_u.append(AnP[i][0] - self.args.num_P)
            a2p_v.append(AnP[i][1])

        for i in range(len(AnA)):
            a2a_u.append(AnA[i][0] - self.args.num_P)
            a2a_v.append(AnA[i][1] - self.args.num_P)
        # X-related edges
        for i in range(len(PnX)):
            p2x_u.append(PnX[i][0])
            p2x_v.append(PnX[i][1] - self.args.num_P - self.args.num_A)        

        for i in range(len(AnX)):
            a2x_u.append(AnX[i][0] - self.args.num_P)
            a2x_v.append(AnX[i][1] - self.args.num_P - self.args.num_A)    

        for i in range(len(XnX)):
            x2x_u.append(XnX[i][0] - self.args.num_P - self.args.num_A)
            x2x_v.append(XnX[i][1] - self.args.num_P - self.args.num_A) 

        for i in range(len(XnP)):
            x2p_u.append(XnP[i][0] - self.args.num_P - self.args.num_A)
            x2p_v.append(XnP[i][1]) 

        for i in range(len(XnA)):
            x2a_u.append(XnA[i][0] - self.args.num_P - self.args.num_A)
            x2a_v.append(XnA[i][1] - self.args.num_P)
            
        if self.args.with_state:
            # state node #0 is P state node
            data_dict[('P','p2s','state')] = (list(range(self.args.num_P)),
                                            [0 for i in range(self.args.num_P)])
            # state node #1 is A state node
            data_dict[('A','a2s','state')] = (list(range(self.args.num_A)),
                                            [1 for i in range(self.args.num_A)])
            data_dict[('state', 'in', 'state')] = ([0, 1], [0, 1])
        
        data_dict[('P', 'p2p', 'P')] = (p2p_u, p2p_v)
        data_dict[('P', 'p2a', 'A')] = (p2a_u, p2a_v)
        data_dict[('A', 'a2p', 'P')] = (a2p_u, a2p_v)
        data_dict[('A', 'a2a', 'A')] = (a2a_u, a2a_v)
        
        data_dict[('P', 'p2x', 'X')] = (p2x_u, p2x_v)
        data_dict[('A', 'a2x', 'X')] = (a2x_u, a2x_v)
        data_dict[('X', 'x2x', 'X')] = (x2x_u, x2x_v)
        data_dict[('X', 'x2p', 'P')] = (x2p_u, x2p_v)
        data_dict[('X', 'x2a', 'A')] = (x2a_u, x2a_v)
        
        g = dgl.heterograph(data_dict, num_nodes_dict=num_nodes_dict, device=self.device)
        
        # TODO: generalize edge data update for more than 1 A nodes
        # g['p2p'].edata.update({'dist': inputs[:self.args.num_P]})
        # g['p2a'].edata.update({'dist': inputs[:self.args.num_P]})
        # g['a2p'].edata.update({'dist': inputs[self.args.num_P:].expand(g.num_edges('a2p'), -1)})
        # g['a2a'].edata.update({'dist': torch.Tensor(AnA_dist)})
        '''commented out the input stuff'''
        g.nodes['P'].data['input'] = inputs[:self.args.num_P]
        g.nodes['A'].data['input'] = inputs[self.args.num_P:self.args.num_P+self.args.num_A]
        g.nodes['X'].data['input'] = inputs[self.args.num_P+self.args.num_A:]
        return g
    
    def build_hetgraph_2class(self, inputs):
        '''builds heterograph with 2 agent types'''
        pos_coords = np.array(inputs[0][:2*self.n_agents], dtype=np.float32).reshape(self.n_agents, 2)
        pos_dist = {}
        data_dict = {}

        if self.args.communication_range == "half":
            p2p_u, a2p_u, p2a_u, a2a_u, \
            p2p_v, a2p_v, p2a_v, a2a_v  = get_graph_connections(self.args.num_P, self.args.num_A, self.comm_range_P, self.comm_range_A, pos_coords)
        elif self.args.communication_range == "full":
            p2p_u, a2p_u, p2a_u, a2a_u, \
            p2p_v, a2p_v, p2a_v, a2a_v = get_graph_connections_full(self.args.num_P, self.args.num_A, self.comm_range_P, self.comm_range_A)

            
        if self.args.with_state:
            # state node #0 is P state node
            data_dict[('P','p2s','state')] = (list(range(self.args.num_P)),
                                            [0 for i in range(self.args.num_P)])
            # state node #1 is A state node
            data_dict[('A','a2s','state')] = (list(range(self.args.num_A)),
                                            [1 for i in range(self.args.num_A)])
            data_dict[('state', 'in', 'state')] = ([0, 1], [0, 1])
        
        data_dict[('P', 'p2p', 'P')] = (p2p_u, p2p_v)
        data_dict[('P', 'p2a', 'A')] = (p2a_u, p2a_v)
        data_dict[('A', 'a2p', 'P')] = (a2p_u, a2p_v)
        data_dict[('A', 'a2a', 'A')] = (a2a_u, a2a_v)
        
        g = dgl.heterograph(data_dict, num_nodes_dict=self.num_nodes_dict, device=self.device)
        g.create_formats_()
        # print(f'time for graph: {time.time()-t1}')

        # g['p2p'].edata.update({'dist': torch.Tensor(PnP_dist)})
        # g['p2a'].edata.update({'dist': torch.Tensor(PnA_dist)})
        # g['a2p'].edata.update({'dist': torch.Tensor(AnP_dist)})
        # g['a2a'].edata.update({'dist': torch.Tensor(AnA_dist)})
        return g



    def build_hetgraph_1class(self, inputs):
        '''builds heterograph with 1 agent types, TODO: implement this with homogeneous graph'''
        if self.args.with_state:
            if self.args.with_two_state:
                num_nodes_dict = {'P': self.args.num_P, 'state': 3}
            else:
                num_nodes_dict = {'P': self.args.num_P, 'state': 1}
        else:
            num_nodes_dict = {'P': self.args.num_P}
        
        PnP = []
        P_i = range(self.args.num_P)
        
        for p1 in P_i:
            for x2 in range(self.args.num_P):
                if p1 != x2:
                    if x2 < self.args.num_P:
                        PnP.append([p1, x2]) 
    
                    
        data_dict = {}
        p2p_u = []
        p2p_v = []
        
        for i in range(len(PnP)):
            p2p_u.append(PnP[i][0])
            p2p_v.append(PnP[i][1])
            
        if self.args.with_state:
            # state node #0 is P state node
            data_dict[('P','p2s','state')] = (list(range(self.args.num_P)),
                                            [0 for i in range(self.args.num_P)])
            # data_dict[('state', 'in', 'state')] = ([0, 1], [0, 1])
            data_dict[('state', 'in', 'state')] = ([0], [0])
        
        data_dict[('P', 'p2p', 'P')] = (p2p_u, p2p_v)
        
        g = dgl.heterograph(data_dict, num_nodes_dict=num_nodes_dict, device=self.device)
        
        # TODO: generalize edge data update for more than 1 A nodes
        # g['p2p'].edata.update({'dist': inputs[:self.args.num_P]})
        # g['p2a'].edata.update({'dist': inputs[:self.args.num_P]})
        # g['a2p'].edata.update({'dist': inputs[self.args.num_P:].expand(g.num_edges('a2p'), -1)})
        # g['a2a'].edata.update({'dist': torch.Tensor(AnA_dist)})
        '''commented out the input stuff, not sure if this messes up graph node orders'''
        g.nodes['P'].data['input'] = inputs[:self.args.num_P]
        # g.nodes['A'].data['input'] = inputs[self.args.num_P:self.args.num_P+self.args.num_A].view(self.args.num_A, self.input_shape)
        # g.nodes['X'].data['input'] = inputs[self.args.num_P+self.args.num_A:].view(self.args.num_X, self.input_shape)
        return g
        pass
    
    def build_hetgraph(self, inputs):

        # tensor: 3x3x2 (lists/object)
        # vectorized: 3x29

        # inputs = check(inputs).to(**self.actor.tpdv)
        # g = self.build_hetgraph_3class(inputs)
        
        if self.args.n_types == 1:
            g = self.build_hetgraph_1class(inputs)
        elif self.args.n_types == 2:
            g = self.build_hetgraph_2class(inputs)
        elif self.args.n_types == 3:
            g = self.build_hetgraph_3class(inputs)
        else:
            raise NotImplementedError
        g = g.to(self.device)
        return g    