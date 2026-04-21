#!/usr/bin/python
# -*- coding:utf-8 -*-
# @author  : WangYifan
# @time    : 2025/5/16 11:26
# @function: the script is used to do something.
# @version : V1
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from data.social import Relation
from base.graph_recommender import GraphRecommender
from util.conf import OptionConf
from util.sampler import next_batch_pairwise
from base.torch_interface import TorchGraphInterface
from util.loss_torch import bpr_loss, l2_reg_loss, InfoNCE
torch.autograd.set_detect_anomaly(True)


class HPLC(GraphRecommender):
    def __init__(self, conf, training_set, test_set, **kwargs):
        super(HPLC, self).__init__(conf, training_set, test_set, **kwargs)
        args = OptionConf(self.config['HPLC'])
        self.cl_rate = float(args['-lambda'])
        self.n_layers = int(args['-n_layer'])
        self.temperature = float(args['-temperature'])
        self.dropout = float(args['-dropout'])
        self.sigma = float(args['-sigma'])
        self.beta = float(args['-beta'])
        self.social_data = Relation(conf, kwargs['social.data'], self.data.user)
        self.data.u_nei = self.social_data.u_nei
        self.model = HPLC_Encoder(self.data, self.social_data, self.emb_size, self.n_layers, self.dropout)

    def train(self):
        model = self.model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        for epoch in range(self.maxEpoch):
            for n, batch in enumerate(next_batch_pairwise(self.data, self.batch_size)):
                user_idx, pos_idx, neg_idx, pos_udx, neg_udx = batch
                zu, qu, qu_d, rec_user_emb, rec_item_emb = model()
                user_emb, pos_item_emb, neg_item_emb = rec_user_emb[user_idx], rec_item_emb[pos_idx], rec_item_emb[neg_idx]
                # Calculate loss
                rec_loss = bpr_loss(user_emb, pos_item_emb, neg_item_emb)
                reg_loss = l2_reg_loss(self.reg, user_emb, pos_item_emb)
                bce_loss = self.beta * model.cal_bce_loss(zu, user_idx, pos_udx, neg_udx)
                ib_loss = self.cl_rate * self.cal_ib_loss(user_idx, qu, qu_d)
                batch_loss = rec_loss + reg_loss + ib_loss + bce_loss
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 10==0 and n>0:
                    print('training:', epoch + 1, 'batch', n, 'rec_loss:', rec_loss.item(),
                          'reg_loss:', reg_loss.item(), 'ib_loss:', ib_loss.item(), 'bce_loss:', bce_loss.item())
                    print(f"orig_adj edges: {model.sparse_norm_soc._indices().shape[1]}, new_adj edges {self.social_data.denoise_soc._indices().shape[1]}")
            with torch.no_grad():
                _, _, _, self.user_emb, self.item_emb = self.model()
            self.fast_evaluation(epoch)
        self.user_emb, self.item_emb = self.best_user_emb, self.best_item_emb

    def cal_ib_loss(self, idx, view1_emb, view2_emb):
        # SSD-ICGA
        def inner_product(a, b):
            return torch.sum(a * b, dim=-1)

        def kernel_matrix(x, sigma):
            return torch.exp((torch.matmul(x, x.transpose(0, 1)) - 1) / sigma)  ### real_kernel

        def hsic(Kx, Ky, m):
            Kxy = torch.mm(Kx, Ky)
            h = torch.trace(Kxy) / m ** 2 + torch.mean(Kx) * torch.mean(Ky) - \
                2 * torch.mean(Kxy) / m
            return h * (m / (m - 1)) ** 2

        idx = torch.unique(torch.Tensor(idx).type(torch.long)).cuda()
        ib_loss = InfoNCE(view1_emb[idx], view2_emb[idx], self.temperature)

        # norm_social_embed1 = F.normalize(view1_emb, dim=1)
        # norm_social_embed2 = F.normalize(view2_emb, dim=1)
        # batch_u1 = norm_social_embed1[idx]
        # batch_u2 = norm_social_embed2[idx]
        # pos_ratings_user = inner_product(batch_u1, batch_u2)  # [batch_size]
        # tot_ratings_user1 = torch.matmul(batch_u2,
        #                                  torch.transpose(norm_social_embed1, 0, 1))
        # # minimize mutual information
        # ib_loss = -torch.log(
        #     torch.exp(pos_ratings_user / self.temperature) / torch.exp(tot_ratings_user1 / self.temperature).sum(dim=1,
        #                                                                                                    keepdim=False)).mean()

        # input_x = F.normalize(view1_emb[idx], p=2, dim=1)
        # input_y = F.normalize(view2_emb[idx], p=2, dim=1)
        # Kx = kernel_matrix(input_x, self.sigma)
        # Ky = kernel_matrix(input_y, self.sigma)
        # ib_loss = hsic(Kx, Ky, self.batch_size)
        return ib_loss

    def save(self):
        with torch.no_grad():
            _, _, _, self.best_user_emb, self.best_item_emb = self.model.forward()

    def predict(self, u):
        u = self.data.get_user_id(u)
        score = torch.matmul(self.user_emb[u], self.item_emb.transpose(0, 1))
        return score.cpu().numpy()


class HPLC_Encoder(nn.Module):
    def __init__(self, data, social_data, emb_size, n_layers, dropout):
        super(HPLC_Encoder, self).__init__()
        self.data = data
        self.social_data = social_data
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.pos_dim = self.social_data.pos_enc.shape[1]
        self.norm_adj = data.norm_adj
        self.norm_soc = social_data.norm_soc
        self.sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(self.norm_adj).cuda()
        self.sparse_norm_soc = TorchGraphInterface.convert_sparse_mat_to_tensor(self.norm_soc).cuda()

        self.embedding_dict = self._init_model()
        self.sgu_s = SGU(emb_size, emb_size)
        self.sgu_r = SGU(emb_size, emb_size)
        self.pos_embedding = nn.Linear(2*self.pos_dim-1, self.pos_dim)
        self.fc1 = torch.nn.ModuleList()
        for _ in range(self.pos_dim):
            self.fc1.append(nn.Linear(self.emb_size+self.pos_dim, self.emb_size))
        self.fc2 = torch.nn.ModuleList()
        for _ in range(self.pos_dim):
            self.fc2.append(nn.Linear(self.emb_size, self.emb_size))
        self.fc3 = torch.nn.ModuleList()
        for _ in range(self.pos_dim):
            self.fc3.append(nn.Linear(self.emb_size, self.emb_size+self.pos_dim))
        self.dropout = dropout

        self.sigmoid = nn.Sigmoid()
        self.bceloss = nn.BCELoss(reduction='mean')
        self.rebuild = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Linear(self.emb_size, self.emb_size),
            nn.ReLU(inplace=True),  # 使用 ReLU 增加非线性
            nn.Linear(self.emb_size, 1)
        )
        self.graphconv = GraphConv(self.emb_size+self.pos_dim, self.emb_size)  # learn user_emb to denoise social graph
        self.lightgcn2 = LightGCN(self.n_layers)  # learn qu
        self.lightgcn3 = LightGCN(self.n_layers)  # learn qu'
        self.lightgcn4 = LightGCN(self.n_layers)  # learn pu and pi

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.emb_size))),
            'item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.emb_size))),
        })
        return embedding_dict

    def denoise(self, orig_adj, x):
        edge_index = orig_adj._indices()
        edge_pred = torch.sigmoid(self.rebuild(x[edge_index[0]] * x[edge_index[1]]))
        vals = orig_adj._values()
        idxs = orig_adj._indices()
        edgeNum = vals.size()
        edge_pred = edge_pred[:, 0]
        mask = ((edge_pred + 0.5).floor()).type(torch.bool)
        newVals = vals[mask]
        newVals = newVals / (newVals.shape[0] / edgeNum[0])
        newIdxs = idxs[:, mask]
        return torch.sparse.FloatTensor(newIdxs, newVals, orig_adj.shape)

    def cal_bce_loss(self, x_user, user_idx, pos_udx, neg_udx):
        social_pos_pred = self.sigmoid(self.rebuild(x_user[user_idx] * x_user[pos_udx]))
        social_neg_pred = self.sigmoid(self.rebuild(x_user[user_idx] * x_user[neg_udx]))
        loss_social_pos = self.bceloss(social_pos_pred, torch.ones(social_pos_pred.shape).cuda())
        loss_social_neg = self.bceloss(social_neg_pred, torch.zeros(social_neg_pred.shape).cuda())
        bce_loss = loss_social_pos + loss_social_neg
        return bce_loss

    def forward(self):
        eu_s = self.sgu_s(self.embedding_dict['user_emb'])
        eu_r = self.sgu_r(self.embedding_dict['user_emb'])
        ego_embeddings = torch.cat([eu_r, self.embedding_dict['item_emb']], 0)
        pos_emb = self.pos_embedding(torch.cat([self.social_data.pos_enc, self.social_data.lap_pe], dim=-1))
        x = torch.cat([eu_s, pos_emb], dim=-1)
        for i, com_x in enumerate(self.social_data.coms):
            x_temp = x[com_x]
            x_temp = self.fc1[i](x_temp)
            x_temp = F.leaky_relu(x_temp)
            x_temp = F.dropout(x_temp, p=self.dropout, training=self.training)
            x_temp = self.fc2[i](x_temp)
            x_temp = F.leaky_relu(x_temp)
            x_temp = F.dropout(x_temp, p=self.dropout, training=self.training)
            x_temp = self.fc3[i](x_temp)
            x_temp = F.leaky_relu(x_temp)
            x_temp = F.dropout(x_temp, p=self.dropout, training=self.training)
            x[com_x] = x_temp
        zu = self.graphconv(self.sparse_norm_soc, x)
        self.social_data.denoise_soc = self.denoise(self.sparse_norm_soc, zu)
        qu = self.lightgcn2(self.sparse_norm_soc, eu_s)
        qu_d = self.lightgcn3(self.social_data.denoise_soc, eu_s)
        p = self.lightgcn4(self.sparse_norm_adj, ego_embeddings)
        pu, pi = torch.split(p, [self.data.user_num, self.data.item_num])
        return zu, qu, qu_d, pu+qu_d, pi


class SGU(nn.Module):
    """
    Self-Gating Unit (SGU) for controlling information flow in dual-path graph convolution.

    Args:
        input_dim (int): The dimension of the input embeddings.
        output_dim (int): The dimension of the output embeddings.
    """

    def __init__(self, input_dim, output_dim):
        super(SGU, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.gating_layer = nn.Linear(input_dim, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass of the Self-Gating Unit.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        gating_signal = self.sigmoid(self.gating_layer(x))
        gated_x = x * gating_signal
        return gated_x


class LightGCN(nn.Module):
    def __init__(self, layers):
        super(LightGCN, self).__init__()
        self.layers = layers

    def forward(self, norm_adj, x):
        embeddings = []
        for k in range(self.layers):
            x = torch.sparse.mm(norm_adj, x)
            embeddings.append(x)
        embeddings = torch.stack(embeddings, dim=1)
        embeddings = torch.mean(embeddings, dim=1)
        return embeddings


class GraphConv(nn.Module):
    def __init__(self, input_dim, output_dim, activation=F.relu):
        super(GraphConv, self).__init__()
        self.aggre_soc = nn.Linear(input_dim, output_dim)
        self.activation = activation

    def forward(self, soc, x):
        h = torch.sparse.mm(soc, x)
        tmp = self.aggre_soc(h)
        y = self.activation(tmp)
        return y