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
from util.diffusion_process import DiffusionProcess
from util.SDNet import SDNet

torch.autograd.set_detect_anomaly(True)

# Fusion of DVGCL and RecDiff:
#   - View 1: VGAE generates augmented graphs -> LightGCN (DVGCL graph conv)
#   - View 2: RecDiff diffusion produces enhanced user embeddings directly (RecDiff graph conv)
#   - Contrastive learning between View 1 and View 2


class DiffDVGCL(GraphRecommender):
    def __init__(self, conf, training_set, test_set, **kwargs):
        super(DiffDVGCL, self).__init__(conf, training_set, test_set, **kwargs)
        args = OptionConf(self.config['DiffDVGCL'])

        # DVGCL hyperparameters
        self.cl_weight = float(args['-cl_weight'])
        self.n_layers = int(args['-n_layer'])
        self.temperature = float(args['-temperature'])

        # RecDiff hyperparameters
        self.s_layers = int(args['-s_layers'])
        self.time_emb_size = int(args['-time_emb_size'])
        self.diff_weight = float(args['-diff_weight'])
        self.steps = int(args['-steps'])
        self.noise_scale = float(args['-noise_scale'])
        self.noise_min = float(args['-noise_min'])
        self.noise_max = float(args['-noise_max'])
        self.reweight = bool(int(args['-reweight']))
        self.sampling_steps = int(args['-sampling_steps'])
        self.sampling_noise = bool(int(args['-sampling_noise']))
        self.norm = bool(int(args['-norm']))

        # Social data
        self.social_data = Relation(conf, kwargs['social.data'], self.data.user)
        self.data.uu_adj = self.social_data.uu_adj
        self.data.norm_soc = self.social_data.norm_soc
        self.data.u_nei = self.social_data.u_nei

        # Device
        self.device = torch.device(
            'mps' if torch.backends.mps.is_available()
            else 'cuda' if torch.cuda.is_available()
            else 'cpu'
        )

        # Build encoder
        self.model = DiffDVGCL_Encoder(
            self.data, self.emb_size, self.n_layers, self.s_layers,
            self.time_emb_size, self.norm, self.noise_scale,
            self.noise_min, self.noise_max, self.steps, self.device
        )

    def train(self):
        model = self.model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)

        for epoch in range(self.maxEpoch):
            for n, batch in enumerate(next_batch_pairwise(self.data, self.batch_size)):
                user_idx, pos_idx, neg_idx, pos_udx, neg_udx = batch

                rec_emb, view1, view2, vgae1_params, diff_terms = model(
                    user_idx=user_idx, pos_idx=pos_idx,
                    is_training=True, reweight=self.reweight
                )

                rec_user_emb, rec_item_emb = torch.split(rec_emb, [self.data.user_num, self.data.item_num])
                user_emb = rec_user_emb[user_idx]
                pos_item_emb = rec_item_emb[pos_idx]
                neg_item_emb = rec_item_emb[neg_idx]

                # Losses
                rec_loss = bpr_loss(user_emb, pos_item_emb, neg_item_emb)
                reg_loss = l2_reg_loss(self.reg, user_emb, pos_item_emb)
                vgae1_loss = model.Vgae1.cal_vgae_loss(vgae1_params, user_idx, pos_idx, neg_idx, pos_udx, neg_udx)
                diff_loss = self.diff_weight * diff_terms["loss"].mean()
                cl_loss = self.cl_weight * self.cal_cl_loss([user_idx, pos_idx], view1, view2)

                batch_loss = rec_loss + reg_loss + vgae1_loss + diff_loss + cl_loss

                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()

                if n % 10 == 0 and n > 0:
                    print('training:', epoch + 1, 'batch', n,
                          'rec_loss:', rec_loss.item(),
                          'reg_loss:', reg_loss.item(),
                          'vgae1_loss:', vgae1_loss.item(),
                          'diff_loss:', diff_loss.item(),
                          'cl_loss:', cl_loss.item())

            with torch.no_grad():
                rec_emb, _, _, _, _ = self.model(is_training=False)
                self.user_emb, self.item_emb = torch.split(rec_emb, [self.data.user_num, self.data.item_num])
            self.fast_evaluation(epoch)

        self.user_emb, self.item_emb = self.best_user_emb, self.best_item_emb

    def cal_cl_loss(self, idx, view1_emb, view2_emb):
        view1_user, view1_item = torch.split(view1_emb, [self.data.user_num, self.data.item_num])
        view2_user, view2_item = torch.split(view2_emb, [self.data.user_num, self.data.item_num])
        u_idx = torch.unique(torch.Tensor(idx[0]).type(torch.long)).to(self.device)
        i_idx = torch.unique(torch.Tensor(idx[1]).type(torch.long)).to(self.device)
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
        cl_loss = torch.exp(pos_score / self.temperature) / torch.exp(all_score / self.temperature).sum(dim=1)
        return cl_loss

    def save(self):
        with torch.no_grad():
            rec_emb, _, _, _, _ = self.model(is_training=False)
            self.best_user_emb, self.best_item_emb = torch.split(rec_emb, [self.data.user_num, self.data.item_num])

    def predict(self, u):
        u = self.data.get_user_id(u)
        score = torch.matmul(self.user_emb[u], self.item_emb.transpose(0, 1))
        return score.cpu().numpy()


# ============================================================
# Encoder: composes VGAE1 (DVGCL) + RecDiff_Encoder (diffusion)
# Each branch keeps its own original graph convolution approach
# ============================================================

class DiffDVGCL_Encoder(nn.Module):
    def __init__(self, data, emb_size, n_layers, s_layers,
                 time_emb_size, norm, noise_scale, noise_min, noise_max, steps, device):
        super(DiffDVGCL_Encoder, self).__init__()
        self.data = data
        self.emb_size = emb_size
        self.device = device

        # Shared base embeddings
        self.embedding_dict = self._init_model()

        # Sparse adjacency matrices (for DVGCL's VGAE + LightGCN)
        self.sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(data.norm_adj).to(device)
        self.sparse_norm_soc = TorchGraphInterface.convert_sparse_mat_to_tensor(data.norm_soc).to(device)

        # View 1: VGAE + LightGCN (DVGCL-style graph conv)
        self.Vgae1 = VGAE(emb_size, data, device)
        self.lightgcn = DVGCL_LightGCN(n_layers, data)

        # View 2: RecDiff diffusion pipeline (RecDiff-style graph conv + diffusion)
        output_dims = [emb_size, emb_size]
        self.recdiff = RecDiffBranch(
            data, emb_size, n_layers, s_layers, output_dims,
            time_emb_size, norm, noise_scale, noise_min, noise_max, steps, device
        )

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.emb_size))),
            'item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.emb_size))),
        })
        return embedding_dict

    def forward(self, user_idx=None, pos_idx=None, is_training=True, reweight=False):
        ego_embeddings = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], 0)

        # === View 1: VGAE1 -> augmented graphs -> LightGCN (DVGCL graph conv) ===
        norm_soc1, norm_adj1, mean1, logstd1, sample1 = self.Vgae1(
            self.sparse_norm_soc, self.sparse_norm_adj, ego_embeddings
        )
        
        view1_embed = self.lightgcn(norm_soc1, norm_adj1, ego_embeddings)

        # === Rec embed: LightGCN on original graphs (DVGCL graph conv) ===
        rec_embed = self.lightgcn(self.sparse_norm_soc, self.sparse_norm_adj, ego_embeddings)

        # === View 2: RecDiff complete workflow (graph conv + diffusion) ===
        diff_user_emb, ui_iEmbeds, diff_terms = self.recdiff(
            ego_embeddings, user_idx, pos_idx, is_training, reweight
        )
        view2_embed = torch.cat([diff_user_emb, ui_iEmbeds], dim=0)

        return rec_embed, view1_embed, view2_embed, [mean1, logstd1, sample1], diff_terms


# ============================================================
# DVGCL components (DVGCL-style graph convolution)
# ============================================================

class DVGCL_GraphConv(nn.Module):
    """VGAE Graph convolution layer that aggregates both interaction and social graph signals."""
    def __init__(self, data, input_dim, output_dim, activation=F.relu):
        super(DVGCL_GraphConv, self).__init__()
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


class VGAE_Encoder(nn.Module):
    def __init__(self, data, hidden):
        super(VGAE_Encoder, self).__init__()
        self.encoder_base = DVGCL_GraphConv(data, hidden, hidden)
        self.encoder_mean = DVGCL_GraphConv(data, hidden, hidden)
        self.encoder_std = DVGCL_GraphConv(data, hidden, hidden)

    def forward(self, soc, adj, x):
        x_base = self.encoder_base(soc, adj, x)
        x_mean = self.encoder_mean(soc, adj, x_base)
        x_logstd = self.encoder_std(soc, adj, x_base)
        gaussian_noise = torch.randn(x_mean.shape).to(x.device)
        sampled_z = gaussian_noise * torch.exp(x_logstd) + x_mean
        return x_mean, x_logstd, sampled_z


class VGAE_Decoder(nn.Module):
    def __init__(self, hidden):
        super(VGAE_Decoder, self).__init__()
        self.decoder = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
                                     nn.Linear(hidden, 1))

    def forward(self, x):
        y = self.decoder(x)
        return y


class VGAE(nn.Module):
    def __init__(self, hidden, data, device):
        super(VGAE, self).__init__()
        self.encoder = VGAE_Encoder(data, hidden)
        self.decoder = VGAE_Decoder(hidden)
        self.sigmoid = nn.Sigmoid()
        self.bceloss = nn.BCELoss(reduction='mean')
        self.data = data
        self.device = device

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
        loss_edge_pos = self.bceloss(edge_pos_pred, torch.ones(edge_pos_pred.shape).to(self.device))
        loss_edge_neg = self.bceloss(edge_neg_pred, torch.zeros(edge_neg_pred.shape).to(self.device))
        bce_loss1 = loss_edge_pos + loss_edge_neg

        social_pos_pred = self.sigmoid(self.decoder(x_user[user_idx] * x_user[pos_udx]))
        social_neg_pred = self.sigmoid(self.decoder(x_user[user_idx] * x_user[neg_udx]))
        loss_social_pos = self.bceloss(social_pos_pred, torch.ones(social_pos_pred.shape).to(self.device))
        loss_social_neg = self.bceloss(social_neg_pred, torch.zeros(social_neg_pred.shape).to(self.device))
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


class DVGCL_LightGCN(nn.Module):
    """SA-LightGCN with social graph aggregation (DVGCL style)."""
    def __init__(self, layers, data):
        super(DVGCL_LightGCN, self).__init__()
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


# ============================================================
# RecDiff components (RecDiff-style graph convolution + diffusion)
# No embedding initialization — receives ego_embeddings via forward()
# ============================================================

class RecDiffBranch(nn.Module):
    """RecDiff branch: separate UI/UU graph convolution + complete diffusion workflow.
    Like VGAE, this module does not manage embeddings — they are passed in via forward()."""
    def __init__(self, data, n_hid, n_layers, s_layers, output_dims, time_emb_size, norm,
                 noise_scale, noise_min, noise_max, steps, device):
        super(RecDiffBranch, self).__init__()
        self.data = data
        self.n_hid = n_hid
        self.n_layers = n_layers
        self.s_layers = s_layers
        self.device = device

        # Sparse graphs
        self.sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(data.norm_adj).to(device)
        self.sparse_social_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(data.norm_soc).to(device)

        # SDNet and DiffusionProcess
        self.SDNet = SDNet(output_dims[::-1], output_dims, time_emb_size, time_type="cat", norm=norm, extra_feat_dim=n_hid * 2)
        self.DiffProcess = DiffusionProcess('linear-var', noise_scale, noise_min, noise_max, steps, device)

    def graph_conv_forward(self, ego_embeddings):
        """Graph convolution (RecDiff style): separate UI LightGCN + UU social propagation."""
        # User-Item Graph Forward (standard LightGCN, no social aggregation per layer)
        all_embeddings = [ego_embeddings]
        x = ego_embeddings
        for k in range(self.n_layers):
            x = torch.sparse.mm(self.sparse_norm_adj, x)
            all_embeddings.append(x)

        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1)
        ui_user_embeddings = all_embeddings[:self.data.user_num]
        ui_item_embeddings = all_embeddings[self.data.user_num:]

        # User-User Social Graph Forward (with L2 normalization per layer)
        user_embeddings = ego_embeddings[:self.data.user_num]
        uu_all_embeddings = [user_embeddings]
        x_uu = user_embeddings
        for k in range(self.s_layers):
            x_uu = torch.sparse.mm(self.sparse_social_adj, x_uu)
            uu_all_embeddings.append(F.normalize(x_uu, p=2, dim=1))

        uu_embeddings = torch.stack(uu_all_embeddings, dim=1)
        uu_embeddings = torch.mean(uu_embeddings, dim=1)

        return ui_user_embeddings, ui_item_embeddings, uu_embeddings

    def forward(self, ego_embeddings, user_idx=None, pos_idx=None, is_training=True, reweight=False):
        """
        Complete RecDiff workflow: graph conv + diffusion.

        Args:
            ego_embeddings: concatenated [user_emb, item_emb] from parent encoder
            user_idx, pos_idx: batch indices (required for training)
            is_training: if True, run forward diffusion + denoising loss
            reweight: whether to use SNR reweighting for diffusion loss

        Returns:
            diff_user_emb: diffusion-enhanced user embeddings
            ui_iEmbeds: item embeddings from RecDiff graph conv
            diff_terms: dict with 'loss' and 'pred_xstart' (empty dict if not training)
        """
        # Step 1: Graph Convolution (RecDiff style)
        ui_uEmbeds, ui_iEmbeds, uu_Embeds = self.graph_conv_forward(ego_embeddings)

        # Step 2: Diffusion process
        diff_terms = {}
        if is_training:
            # Forward diffusion + SDNet denoising (training)
            diff_terms = self.DiffProcess.caculate_losses(
                self.SDNet, uu_Embeds[user_idx], reweight,
                additional_features=[ui_uEmbeds[user_idx], ui_iEmbeds[pos_idx]]
            )
            # Enhance batch user embeddings with denoised output
            diff_user_emb = ui_uEmbeds.clone()
            diff_user_emb[user_idx] = ui_uEmbeds[user_idx] + diff_terms["pred_xstart"]
        else:
            diff_user_emb = ui_uEmbeds

        return diff_user_emb, ui_iEmbeds, diff_terms
