import torch
import torch.nn as nn
import torch.nn.functional as F
from base.graph_recommender import GraphRecommender
from util.conf import OptionConf
from util.sampler import next_batch_pairwise
from base.torch_interface import TorchGraphInterface
from util.loss_torch import bpr_loss, l2_reg_loss
import scipy.sparse as sp
import numpy as np
from data.social import Relation

# Import the extracted diffusion process and SDNet
from util.diffusion_process import DiffusionProcess
from util.SDNet import SDNet

class RecDiff(GraphRecommender):
    def __init__(self, conf, training_set, test_set, **kwargs):
        super(RecDiff, self).__init__(conf, training_set, test_set, **kwargs)
        args = OptionConf(self.config['RecDiff'])
        
        # Hyperparameters
        self.n_layers = int(args['-n_layers'])
        self.s_layers = int(args['-s_layers'])
        self.n_hid = int(args['-n_hid'])
        self.time_emb_size = int(args['-time_emb_size'])
        self.difflr = float(args['-difflr'])
        self.reg = float(args['-reg'])
        self.decay_step = int(args['-decay_step'])
        self.decay = float(args['-decay'])
        self.steps = int(args['-steps'])
        self.noise_scale = float(args['-noise_scale'])
        self.noise_min = float(args['-noise_min'])
        self.noise_max = float(args['-noise_max'])
        self.reweight = bool(int(args['-reweight']))
        self.sampling_steps = int(args['-sampling_steps'])
        self.sampling_noise = bool(int(args['-sampling_noise']))
        self.norm = bool(int(args['-norm']))
        
        self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
        
        # Social data
        if 'social.data' in kwargs:
            self.social_rel = Relation(conf, kwargs['social.data'], self.data.user)
            self.data.uu_adj = self.social_rel.uu_adj
            self.data.norm_soc = self.social_rel.norm_soc
            self.data.u_nei = self.social_rel.u_nei
        else:
            raise ValueError("RecDiff requires social.data for constructing the user-user graph.")

        # Build model (encoder + diffusion components)
        output_dims = [self.n_hid, self.n_hid]
        self.model = RecDiff_Encoder(
            self.data, self.n_hid, self.n_layers, self.s_layers,
            output_dims, self.time_emb_size, self.norm, self.noise_scale,
            self.noise_min, self.noise_max, self.steps, self.device
        )

    def train(self):
        model = self.model.to(self.device)
        
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.difflr, weight_decay=0)

        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.decay_step,
            gamma=self.decay
        )
        
        for epoch in range(self.maxEpoch):
            model.train()
            
            for n, batch in enumerate(next_batch_pairwise(self.data, self.batch_size)):
                user_idx, pos_idx, neg_idx, _, _ = batch
                
                # Training forward: graph conv + diffusion loss
                user, pos, neg, diffloss = model(
                    user_idx=user_idx, pos_idx=pos_idx, neg_idx=neg_idx,
                    is_training=True, reweight=self.reweight
                )
                
                # BPR Loss and reg loss
                bprLoss = bpr_loss(user, pos, neg)
                regLoss = l2_reg_loss(self.reg, user, pos)
                
                loss = bprLoss + regLoss + diffloss
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                if n % 20 == 0 and n > 0:
                    print('training:', epoch + 1, 'batch', n, 'bpr_loss:', bprLoss.item(), 
                            'diff_loss:', diffloss.item(), 'reg_loss:', regLoss.item())
            
            self.scheduler.step()
            
            with torch.no_grad():
                model.eval()
                self.save_embeddings()
                
            if epoch % 5 == 0:
                self.fast_evaluation(epoch)

        # Ensure correct embeddings are saved at the end
        self.user_emb, self.item_emb = self.best_user_emb, self.best_item_emb

    def save_embeddings(self):
        model = self.model
        
        # Precompute mean interacted item embeddings for each user
        # First get raw graph conv embeddings for item mean computation
        ui_uEmbeds, ui_iEmbeds, uu_Embeds = model.graph_conv_forward()
        
        user_mean_item_emb = torch.zeros(self.data.user_num, self.n_hid).to(self.device)
        for uid in range(self.data.user_num):
            u_name = self.data.id2user[uid]
            items, _ = self.data.user_rated(u_name)
            if len(items) > 0:
                item_ids = [self.data.item[i] for i in items]
                user_mean_item_emb[uid] = ui_iEmbeds[item_ids].mean(dim=0)
        
        # Inference forward: graph conv + denoising (p_sample) in chunks
        chunk_size = 2048
        final_users = []
        for i in range(0, self.data.user_num, chunk_size):
            end = min(self.data.user_num, i + chunk_size)
            uu_chunk = uu_Embeds[i:end]
            ui_u_chunk = ui_uEmbeds[i:end]
            ui_i_chunk = user_mean_item_emb[i:end]
            user_predict = model.DiffProcess.p_sample(model.SDNet, uu_chunk, self.sampling_steps, self.sampling_noise,
                                                     additional_features=[ui_u_chunk, ui_i_chunk])
            final_user_chunk = ui_u_chunk + user_predict
            final_users.append(final_user_chunk)
            
        self.user_emb = torch.cat(final_users, dim=0)
        self.item_emb = ui_iEmbeds

    def save(self):
        with torch.no_grad():
            self.model.eval()
            self.save_embeddings()
            self.best_user_emb, self.best_item_emb = self.user_emb, self.item_emb

    def predict(self, u):
        u = self.data.get_user_id(u)
        score = torch.matmul(self.user_emb[u], self.item_emb.transpose(0, 1))
        return score.cpu().numpy()


class RecDiff_Encoder(nn.Module):
    def __init__(self, data, n_hid, n_layers, s_layers, output_dims, time_emb_size, norm,
                 noise_scale, noise_min, noise_max, steps, device):
        super(RecDiff_Encoder, self).__init__()
        self.data = data
        self.n_hid = n_hid
        self.n_layers = n_layers
        self.s_layers = s_layers
        self.device = device

        # Embedding initialization
        self.embedding_dict = self._init_model()

        # Sparse graphs
        self.sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(data.norm_adj).to(device)
        self.sparse_social_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(data.norm_soc).to(device)

        # SDNet and DiffusionProcess
        self.SDNet = SDNet(output_dims[::-1], output_dims, time_emb_size, time_type="cat", norm=norm, extra_feat_dim=n_hid * 2)
        self.DiffProcess = DiffusionProcess('linear-var', noise_scale, noise_min, noise_max, steps, device)

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.n_hid))),
            'item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.n_hid))),
        })
        return embedding_dict

    def graph_conv_forward(self):
        """Graph convolution only (used by both training and inference)."""
        # User-Item Graph Forward (LightGCN style)
        ego_embeddings = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], 0).to(self.device)
        all_embeddings = [ego_embeddings]
        for k in range(self.n_layers):
            ego_embeddings = torch.sparse.mm(self.sparse_norm_adj, ego_embeddings)
            all_embeddings.append(ego_embeddings)
            
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1)
        ui_user_embeddings = all_embeddings[:self.data.user_num]
        ui_item_embeddings = all_embeddings[self.data.user_num:]
        
        # User-User Social Graph Forward
        uu_ego_embeddings = self.embedding_dict['user_emb'].to(self.device)
        uu_all_embeddings = [uu_ego_embeddings]
        for k in range(self.s_layers):
            uu_ego_embeddings = torch.sparse.mm(self.sparse_social_adj, uu_ego_embeddings)
            uu_all_embeddings.append(F.normalize(uu_ego_embeddings, p=2, dim=1))
            
        uu_embeddings = torch.stack(uu_all_embeddings, dim=1)
        uu_embeddings = torch.mean(uu_embeddings, dim=1)
        
        return ui_user_embeddings, ui_item_embeddings, uu_embeddings

    def forward(self, user_idx=None, pos_idx=None, neg_idx=None,
                is_training=True, reweight=False):
        """
        Complete forward pass: graph convolution + diffusion process.
        
        Training mode (is_training=True):
            Input: user_idx, pos_idx, neg_idx (batch indices)
            Returns: enhanced_user_emb, pos_item_emb, neg_item_emb, diff_loss
            - Performs graph conv encoding
            - Adds noise to social graph user embeddings (forward diffusion)
            - Denoises via SDNet to get predicted clean embeddings
            - Enhances user embeddings with diffusion output
        
        Inference mode (is_training=False):
            Input: user_idx, additional_features (for p_sample)
            Not used directly — see save_embeddings for inference flow.
        """
        # Step 1: Graph Convolution Encoding
        ui_uEmbeds, ui_iEmbeds, uu_Embeds = self.graph_conv_forward()
        
        # Step 2: Index batch embeddings
        user = ui_uEmbeds[user_idx]
        pos = ui_iEmbeds[pos_idx]
        neg = ui_iEmbeds[neg_idx]
        
        # Step 3: Diffusion — add noise + denoise (caculate_losses)
        # caculate_losses internally: samples timesteps, adds noise (forward process),
        # runs SDNet to predict clean embeddings, computes loss
        uu_terms = self.DiffProcess.caculate_losses(
            self.SDNet, uu_Embeds[user_idx], reweight,
            additional_features=[user, pos]
        )
        diff_loss = uu_terms["loss"].mean()
        
        # Step 4: Enhance user embeddings with denoised social graph output
        enhanced_user = user + uu_terms["pred_xstart"]
        
        return enhanced_user, pos, neg, diff_loss
