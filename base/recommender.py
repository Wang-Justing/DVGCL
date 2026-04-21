from data.data import Data
from util.conf import OptionConf
from util.logger import Log
from os.path import abspath
from time import strftime, localtime, time
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.stats import gaussian_kde
import seaborn as sns
from sklearn.cluster import KMeans


class Recommender(object):
    def __init__(self, conf, training_set, test_set, **kwargs):
        self.config = conf
        self.data = Data(self.config, training_set, test_set)
        self.model_name = self.config['model.name']
        self.ranking = OptionConf(self.config['item.ranking'])
        self.emb_size = int(self.config['embedding.size'])
        # self.hidden1_dim = int(self.config['hidden1_dim'])
        # self.hidden2_dim = int(self.config['hidden2_dim'])
        self.maxEpoch = int(self.config['num.max.epoch'])
        self.batch_size = int(self.config['batch_size'])
        self.lRate = float(self.config['learnRate'])
        self.reg = float(self.config['reg.lambda'])
        self.output = OptionConf(self.config['output.setup'])
        current_time = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
        self.model_log = Log(self.model_name, self.model_name + ' ' + current_time)
        self.result = []
        self.recOutput = []

    def initializing_log(self):
        self.model_log.add('### model configuration ###')
        for k in self.config.config:
            self.model_log.add(k + '=' + self.config[k])

    def print_model_info(self):
        self.model_info_str = []
        info = [
            'Model: ' + self.config['model.name'],
            'Training Set: ' + abspath(self.config['training.set']),
            'Test Set: ' + abspath(self.config['test.set']),
            'Embedding Dimension: ' + str(self.emb_size),
            'Maximum Epoch: ' + str(self.maxEpoch),
            'Learning Rate: ' + str(self.lRate),
            'Batch Size: ' + str(self.batch_size),
            'Regularization Parameter: ' + str(self.reg)
        ]
        parStr = ''
        if self.config.contain(self.config['model.name']):
            args = OptionConf(self.config[self.config['model.name']])
            for key in args.keys():
                parStr += key[1:] + ':' + args[key] + '  '
            info.append('Specific parameters: ' + parStr)
            
        for line in info:
            print(line)
            self.model_info_str.append(line + '\n')

    def build(self):
        pass

    def train(self):
        pass

    def predict(self, u):
        pass

    def test(self):
        pass

    def save(self):
        pass

    def load(self):
        pass

    def evaluate(self, rec_list):
        pass

    def save_embed(self):
        torch.save(self.best_user_emb, './embed/sgl_yelp_user_noise_main.pt')
        # torch.save(self.best_item_emb, './embed/dvgcl_yelp_item_main.pt')
        torch.save(self.best_user_emb1, './embed/sgl_yelp_user_noise_view1.pt')
        torch.save(self.best_user_emb2, './embed/sgl_yelp_user_noise_view2.pt')
        print("Multi View Embedding Saved")

    def embedding_visualization(self):
        indices = torch.randperm(self.best_user_emb.size(0))[:1000]
        data = self.best_user_emb.cpu()[indices]
        # 使用 T-SNE 将数据降维到 2D
        tsne = TSNE(n_components=2, random_state=42)
        embeddings = tsne.fit_transform(data)

        # 将降维后的点映射到单位圆上
        radii = np.linalg.norm(embeddings, axis=1)  # 计算每个点的欧几里得距离
        normalized_embeddings = embeddings / radii[:, np.newaxis]  # 将点归一化到单位圆

        # 将 2D 嵌入的点转换为极坐标角度
        angles = np.arctan2(normalized_embeddings[:, 1], normalized_embeddings[:, 0])

        # 绘制 SGCL 模型的散点图和角度密度图
        fig, (ax_scatter, ax_density) = plt.subplots(2, 1, figsize=(5, 5), gridspec_kw={'height_ratios': [3, 1]})

        # 2D 散点图
        ax_scatter.scatter(
            normalized_embeddings[:, 0], normalized_embeddings[:, 1], s=2, alpha=0.5, color='lightgreen'
        )
        ax_scatter.set_title("SGL")
        ax_scatter.set_xlabel("Features")
        ax_scatter.set_ylabel("Features")
        ax_scatter.set_xlim([-1.1, 1.1])
        ax_scatter.set_ylim([-1.1, 1.1])

        # 角度密度图
        kde = gaussian_kde(angles)
        angle_values = np.linspace(-np.pi, np.pi, 300)
        density = kde(angle_values)
        ax_density.fill_between(angle_values, density, color="rebeccapurple", alpha=0.5)
        ax_density.plot(angle_values, density, color="purple")
        ax_density.set_xlabel("Angles")
        ax_density.set_ylabel("Density")

        plt.tight_layout()
        plt.show()

    def multi_view(self):
        indices = torch.randperm(self.best_user_emb.size(0))[:1000]
        main_view_embeddings = self.best_user_emb.cpu()[indices]
        view1_embeddings = self.best_user_emb1.cpu()[indices]
        view2_embeddings = self.best_user_emb2.cpu()[indices]

        embeddings = torch.stack([main_view_embeddings, view1_embeddings, view2_embeddings], dim=1).numpy()

        # 使用 t-SNE 将嵌入映射到二维空间
        tsne = TSNE(n_components=2, random_state=42)
        embeddings_2d = np.array([tsne.fit_transform(embeddings[:, i, :]) for i in range(3)]).transpose(1, 0, 2)

        # 使用 KMeans 对二维嵌入进行聚类
        n_clusters = 10  # 假设聚类数量为10
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = np.array([kmeans.fit_predict(embeddings_2d[:, i, :]) for i in range(3)]).transpose(1, 0)

        # 绘制热力图
        plt.figure(figsize=(18, 6))

        # 主视角
        plt.subplot(1, 3, 1)
        sns.scatterplot(x=embeddings_2d[:, 0, 0], y=embeddings_2d[:, 0, 1], hue=cluster_labels[:, 0], palette='viridis',
                        legend=None)
        plt.title('Main View')
        plt.xlabel('t-SNE Dim 1')
        plt.ylabel('t-SNE Dim 2')

        # 视角1
        plt.subplot(1, 3, 2)
        sns.scatterplot(x=embeddings_2d[:, 1, 0], y=embeddings_2d[:, 1, 1], hue=cluster_labels[:, 1], palette='viridis',
                        legend=None)
        plt.title('View 1')
        plt.xlabel('t-SNE Dim 1')
        plt.ylabel('t-SNE Dim 2')

        # 视角2
        plt.subplot(1, 3, 3)
        sns.scatterplot(x=embeddings_2d[:, 2, 0], y=embeddings_2d[:, 2, 1], hue=cluster_labels[:, 2], palette='viridis',
                        legend=None)
        plt.title('View 2')
        plt.xlabel('t-SNE Dim 1')
        plt.ylabel('t-SNE Dim 2')

        plt.tight_layout()
        plt.show()

    def execute(self):
        self.initializing_log()
        self.print_model_info()
        print('Initializing and building model...')
        self.build()
        print('Training Model...')
        self.train()
        print('Testing...')
        rec_list = self.test()
        print('Evaluating...')
        self.evaluate(rec_list)

        # 保存best_emb并可视化
        # self.save_embed()
        # self.embedding_visualization()
        # self.multi_view()
