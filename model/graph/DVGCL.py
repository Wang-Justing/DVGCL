import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from data.social import Relation
from base.graph_recommender import GraphRecommender
from util.conf import OptionConf
from util.sampler import next_batch_pairwise
from base.torch_interface import TorchGraphInterface
from util.loss_torch import bpr_loss, l2_reg_loss
torch.autograd.set_detect_anomaly(True)
# Paper: Dual Variational Graph Contrastive Learning for Social Recommendation. KBS'25


class DVGCL(GraphRecommender):
    def __init__(self, conf, training_set, test_set, **kwargs):
        super(DVGCL, self).__init__(conf, training_set, test_set, **kwargs)
        args = OptionConf(self.config['DVGCL'])
        self.cl_rate = float(args['-lambda'])
        self.n_layers = int(args['-n_layer'])
        self.temperature = float(args['-temperature'])
        self.social_data = Relation(conf, kwargs['social.data'], self.data.user)
        self.data.uu_adj = self.social_data.uu_adj
        self.data.norm_soc = self.social_data.norm_soc
        self.data.u_nei = self.social_data.u_nei
        self.model = DVGCL_Encoder(self.data, self.emb_size, self.n_layers)

    def train(self):
        model = self.model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        for epoch in range(self.maxEpoch):
            for n, batch in enumerate(next_batch_pairwise(self.data, self.batch_size)):
                user_idx, pos_idx, neg_idx, pos_udx, neg_udx = batch
                rec_emb, view1, view2, vgae1, vgae2 = model()
                rec_user_emb, rec_item_emb = torch.split(rec_emb, [self.data.user_num, self.data.item_num])
                user_emb, pos_item_emb, neg_item_emb = rec_user_emb[user_idx], rec_item_emb[pos_idx], rec_item_emb[neg_idx]
                # Calculate loss
                rec_loss = bpr_loss(user_emb, pos_item_emb, neg_item_emb)
                reg_loss = l2_reg_loss(self.reg, user_emb, pos_item_emb)
                vgae1_loss = model.Vgae1.cal_vgae_loss(vgae1, user_idx, pos_idx, neg_idx, pos_udx, neg_udx)
                vgae2_loss = model.Vgae2.cal_vgae_loss(vgae2, user_idx, pos_idx, neg_idx, pos_udx, neg_udx)
                vgae_loss = vgae1_loss + vgae2_loss
                cl_loss = self.cl_rate * self.cal_cl_loss([user_idx, pos_idx], view1, view2)
                batch_loss = rec_loss + reg_loss + vgae_loss + cl_loss
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 10==0 and n>0:
                    print('training:', epoch + 1, 'batch', n, 'rec_loss:', rec_loss.item(),
                          'reg_loss:', reg_loss.item(), 'vgae_loss:', vgae_loss.item(), 'cl_loss:', cl_loss.item())
                    print(
                        f"orig_adj edges: {model.sparse_norm_soc._indices().shape[1]}, new_adj1 edges {model.norm_soc1._indices().shape[1]}, "
                        f"new_adj2 edges {model.norm_soc2._indices().shape[1]}")
            with torch.no_grad():
                rec_emb, _, _, _, _ = self.model()
                self.user_emb, self.item_emb = torch.split(rec_emb, [self.data.user_num, self.data.item_num])
            self.fast_evaluation(epoch)
        self.user_emb, self.item_emb = self.best_user_emb, self.best_item_emb

    def cal_cl_loss(self, idx, view1_emb, view2_emb):
        view1_user, view1_item = torch.split(view1_emb, [self.data.user_num, self.data.item_num])
        view2_user, view2_item = torch.split(view2_emb, [self.data.user_num, self.data.item_num])
        u_idx = torch.unique(torch.Tensor(idx[0]).type(torch.long)).cuda()
        i_idx = torch.unique(torch.Tensor(idx[1]).type(torch.long)).cuda()
        cl_loss = self.mpi(u_idx, i_idx, view1_user, view2_user, view1_item, view2_item)
        return cl_loss

    def mpi(self, u_idx, i_idx, user_view_1, user_view_2, item_view_1, item_view_2, mode='In', sample='random'):
        if sample == 'random':
            user_cl_loss_1 = self.InfoNCE_loss(user_view_1[u_idx], user_view_2[u_idx])
            u_nei_idx = [random.choice(self.data.u_nei[index]) for index in u_idx.tolist()]
            user_cl_loss_2 = self.InfoNCE_loss(user_view_1[u_nei_idx], user_view_2[u_idx])
            u_inter_idx = [random.choice(self.data.u_inter[index]) for index in u_idx.tolist()]
            user_cl_loss_3 = self.InfoNCE_loss(item_view_1[u_inter_idx], user_view_2[u_idx])
            item_cl_loss_1 = self.InfoNCE_loss(item_view_1[i_idx], item_view_2[i_idx])
            i_inter_idx = [random.choice(self.data.i_inter[index]) for index in i_idx.tolist()]
            item_cl_loss_2 = self.InfoNCE_loss(user_view_1[i_inter_idx], item_view_2[i_idx])
        if mode == 'In':
            user_cl_loss = torch.log(user_cl_loss_1) + torch.log(user_cl_loss_2) + torch.log(user_cl_loss_3)
            user_cl_loss = -user_cl_loss.mean()
            item_cl_loss = torch.log(item_cl_loss_1) + torch.log(item_cl_loss_2)
            item_cl_loss = -item_cl_loss.mean()
        else:
            user_cl_loss = -torch.log(user_cl_loss_1 + user_cl_loss_2 + user_cl_loss_3).mean()
            item_cl_loss = -torch.log(item_cl_loss_1 + item_cl_loss_2).mean()
        return user_cl_loss + item_cl_loss

    def InfoNCE_loss(self, view1, view2):
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        pos_score = torch.sum(view1 * view2, dim=1)
        all_score = view1 @ view2.T
        cl_loss = torch.exp(pos_score/self.temperature) / torch.exp(all_score/self.temperature).sum(dim=1)
        return cl_loss

    def save(self):
        with torch.no_grad():
            rec_emb, _, _, _, _ = self.model.forward()
            self.best_user_emb, self.best_item_emb = torch.split(rec_emb, [self.data.user_num, self.data.item_num])

    def predict(self, u):
        u = self.data.get_user_id(u)
        score = torch.matmul(self.user_emb[u], self.item_emb.transpose(0, 1))
        return score.cpu().numpy()


class DVGCL_Encoder(nn.Module):
    def __init__(self, data, emb_size, n_layers):
        super(DVGCL_Encoder, self).__init__()
        self.data = data
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.norm_adj = data.norm_adj
        self.norm_soc = data.norm_soc
        self.embedding_dict = self._init_model()
        self.sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(self.norm_adj).cuda()
        self.sparse_norm_soc = TorchGraphInterface.convert_sparse_mat_to_tensor(self.norm_soc).cuda()
        self.lightgcn = LightGCN(self.n_layers, data)
        self.Vgae1 = vgae(self.emb_size, data)
        self.Vgae2 = vgae(self.emb_size, data)

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.emb_size))),
            'item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.emb_size))),
        })
        return embedding_dict

    def forward(self):
        ego_embeddings = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], 0)
        norm_soc1, norm_adj1, mean1, logstd1, sample1 = self.Vgae1(self.sparse_norm_soc, self.sparse_norm_adj, ego_embeddings)
        norm_soc2, norm_adj2, mean2, logstd2, sample2 = self.Vgae2(self.sparse_norm_soc, self.sparse_norm_adj, ego_embeddings)
        self.norm_soc1, self.norm_soc2 = norm_soc1, norm_soc2
        view1_embed = self.lightgcn(norm_soc1, norm_adj1, ego_embeddings)
        view2_embed = self.lightgcn(norm_soc2, norm_adj2, ego_embeddings)
        rec_embed = self.lightgcn(self.sparse_norm_soc, self.sparse_norm_adj, ego_embeddings)
        return rec_embed, view1_embed, view2_embed, [mean1, logstd1, sample1], [mean2, logstd2, sample2]


class vgae_encoder(nn.Module):
    def __init__(self, data, hidden):
        super(vgae_encoder, self).__init__()
        self.encoder_base = GraphConv(data, hidden, hidden)
        self.encoder_mean = GraphConv(data, hidden, hidden)
        self.encoder_std = GraphConv(data, hidden, hidden)

    def forward(self, soc, adj, x):
        x_base = self.encoder_base(soc, adj, x)
        x_mean = self.encoder_mean(soc, adj, x_base)
        x_logstd = self.encoder_std(soc, adj, x_base)
        gaussian_noise = torch.randn(x_mean.shape).cuda()
        sampled_z = gaussian_noise * torch.exp(x_logstd) + x_mean
        return x_mean, x_logstd, sampled_z


class vgae_decoder(nn.Module):
    def __init__(self, hidden):
        super(vgae_decoder, self).__init__()
        self.decoder = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
                                     nn.Linear(hidden, 1))

    def forward(self, x):
        y = self.decoder(x)
        return y


class vgae(nn.Module):
    def __init__(self, hidden, data):
        super(vgae, self).__init__()
        self.encoder = vgae_encoder(data, hidden)
        self.decoder = vgae_decoder(hidden)
        self.sigmoid = nn.Sigmoid()
        self.bceloss = nn.BCELoss(reduction='mean')
        self.data = data

    def forward(self, orig_soc, orig_adj, x):
        mean, logstd, sampled_z = self.encoder(orig_soc, orig_adj, x)
        new_adj = self.generate_new(sampled_z, orig_adj)
        sampled_user, sampled_item = torch.split(sampled_z, [self.data.user_num, self.data.item_num])
        new_soc = self.generate_new(sampled_user, orig_soc)
        return new_soc, new_adj, mean, logstd, sampled_z

    def cal_vgae_loss(self, x, user_idx, pos_idx, neg_idx, pos_udx, neg_udx):
        mean, logstd, sampled_z = x[0], x[1], x[2]
        x_user, x_item = torch.split(sampled_z, [self.data.user_num, self.data.item_num])
        edge_pos_pred = self.sigmoid(self.decoder(x_user[user_idx] * x_item[pos_idx]))
        edge_neg_pred = self.sigmoid(self.decoder(x_user[user_idx] * x_item[neg_idx]))
        loss_edge_pos = self.bceloss(edge_pos_pred, torch.ones(edge_pos_pred.shape).cuda())
        loss_edge_neg = self.bceloss(edge_neg_pred, torch.zeros(edge_neg_pred.shape).cuda())
        bce_loss1 = loss_edge_pos + loss_edge_neg

        social_pos_pred = self.sigmoid(self.decoder(x_user[user_idx] * x_user[pos_udx]))
        social_neg_pred = self.sigmoid(self.decoder(x_user[user_idx] * x_user[neg_udx]))
        loss_social_pos = self.bceloss(social_pos_pred, torch.ones(social_pos_pred.shape).cuda())
        loss_social_neg = self.bceloss(social_neg_pred, torch.zeros(social_neg_pred.shape).cuda())
        bce_loss2 = loss_social_pos + loss_social_neg

        kl_divergence = -0.5 * (1 + 2 * logstd - mean ** 2 - torch.exp(logstd) ** 2).sum(1).mean()
        loss = bce_loss1 + bce_loss2 + kl_divergence
        return loss

    def generate_new(self, x, orig_adj):
        edge_index = orig_adj._indices()
        edge_pred = torch.sigmoid(self.decoder(x[edge_index[0]] * x[edge_index[1]]))
        vals = orig_adj._values()
        idxs = orig_adj._indices()
        edgeNum = vals.size()
        edge_pred = edge_pred[:, 0]
        mask = ((edge_pred + 0.5).floor()).type(torch.bool)
        newVals = vals[mask]
        newVals = newVals / (newVals.shape[0] / edgeNum[0])
        newIdxs = idxs[:, mask]
        return torch.sparse.FloatTensor(newIdxs, newVals, orig_adj.shape)


class LightGCN(nn.Module):
    def __init__(self, layers, data):
        super(LightGCN, self).__init__()
        self.layers = layers
        self.data = data

    def forward(self, uu_adj, ui_adj, x):
        embeddings = []
        for k in range(self.layers):
            x_user, x_item = torch.split(x, [self.data.user_num, self.data.item_num])
            u_i = torch.sparse.mm(ui_adj, x)
            u_u = torch.sparse.mm(uu_adj, x_user)
            hu, hi = torch.split(u_i, [self.data.user_num, self.data.item_num])
            u_embed = hu + u_u
            x = torch.cat([u_embed, hi], 0)
            embeddings.append(x)
        embeddings = torch.stack(embeddings, dim=1)
        embeddings = torch.mean(embeddings, dim=1)
        return embeddings


class GraphConv(nn.Module):
    def __init__(self, data, input_dim, output_dim, activation=F.relu):
        super(GraphConv, self).__init__()
        self.aggre_adj = nn.Linear(input_dim, output_dim)
        self.aggre_soc = nn.Linear(input_dim, output_dim)
        self.activation = activation
        self.data = data

    def forward(self, soc, adj, x):
        x_user, x_item = torch.split(x, [self.data.user_num, self.data.item_num])
        h = torch.sparse.mm(adj, x)
        tmp = self.aggre_adj(h)
        y = self.activation(tmp)
        hu, hi = torch.split(y, [self.data.user_num, self.data.item_num])

        h2 = torch.sparse.mm(soc, x_user)
        tmp2 = self.aggre_soc(h2)
        su = self.activation(tmp2)
        u_embed = hu + su
        all_embed = torch.cat([u_embed, hi], 0)
        return all_embed