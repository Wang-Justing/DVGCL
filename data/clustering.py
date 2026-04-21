import networkx as nx
import math
import torch
import random
import numpy as np
from networkx.algorithms.community import asyn_fluidc
from scipy import sparse as sp


def positional_encoding(A, pos_enc_dim):
    """
        Graph positional encoding v/ Laplacian eigenvectors
    """

    # Laplacian
    D = sp.diags(np.power(A.sum(axis=1).A1, -0.5), dtype=float)
    L = sp.eye(A.shape[0]) - D @ A @ D

    if pos_enc_dim >= A.shape[0] - 1:
        EigVal, EigVec = np.linalg.eig(L.toarray())
    else:
        EigVal, EigVec = sp.linalg.eigs(L, k=pos_enc_dim + 1, which='SR', tol=1e-2)

    EigVec = EigVec[:, EigVal.argsort()]  # increasing order
    lap_pe = torch.from_numpy(np.real(EigVec[:, 1:pos_enc_dim + 1])).float()
    return lap_pe


def generate_landmarks(adj):
    k = 4
    # random.seed(123)
    # np.random.seed(123)
    # torch.manual_seed(123)
    num_local = round(math.log(adj.shape[0]))
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    net = nx.from_scipy_sparse_matrix(adj)
    nets = sorted(nx.connected_components(net), key=len, reverse=True)
    if len(nets) > 1:
        lgst_net = nx.subgraph(net, nets[0])
        com = asyn_fluidc(lgst_net, k=k*num_local)
    else:
        com = asyn_fluidc(net, k=k*num_local)

    coms = []
    anchor_nodes = []  # 大小为k*num_local
    node2cluster = {}  # key: lgst_net所有节点, value: [0, num_local-1]
    for i, c in enumerate(com):
        coms.append(list(c))
        subnet = nx.subgraph(net, c)
        anchor_node = sorted(subnet.degree(), key=lambda x: x[1], reverse=True)[0][0]
        anchor_nodes.append(anchor_node)
        for node in c:
            node2cluster[node] = i

    membership = []  # size: N, value为[0, num_local-1]或者k*num_local(孤立节点，分簇时未出现)
    for i in range(len(net)):
        try:
            membership.append(node2cluster[i])
        except:
            membership.append(len(anchor_nodes))

    anchor_distances = {}
    for i in range(len(anchor_nodes)):
        for j in range(i + 1, len(anchor_nodes)):
            dist = len(nx.algorithms.shortest_path(net, anchor_nodes[i], anchor_nodes[j]))
            anchor_distances[(i, j)] = dist
            anchor_distances[(j, i)] = dist

    landmark_graph = nx.Graph()
    temperature = 5.0
    for i in range(len(anchor_nodes)):
        for j in range(i + 1, len(anchor_nodes)):
            dist = anchor_distances[(i, j)]
            weight = np.exp((-dist ** 2) / temperature)
            landmark_graph.add_edge(i, j, weight=weight)
            landmark_graph.add_edge(j, i, weight=weight)

    A = nx.to_scipy_sparse_matrix(landmark_graph, weight='weight', dtype=float)
    lap_pe = positional_encoding(A, k * num_local)
    lap_pe = np.concatenate([lap_pe, np.zeros(k * num_local - 1).reshape(1, -1)], axis=0)
    lap_pe = lap_pe[membership]

    pos_enc = []
    # 计算节点到所有锚点的最短距离，不可达则记录为最大值
    for node in range(adj.shape[0]):
        temp = []
        if node % 1000 == 0:
            print(f"{node} node completed!!")
        for anchor_node in anchor_nodes:
            try:
                temp.append(len(nx.algorithms.shortest_path(net, node, anchor_node)))
            except:
                temp.append(0)
        pos_enc.append(np.array(temp))
    pos_enc = np.array(pos_enc)
    max_d = 0
    for p in pos_enc:
        max_d = max(max_d, max(p))

    np.where(pos_enc == 0, max_d, pos_enc)
    # 锚点到自身距离为0
    for i, a in enumerate(anchor_nodes):
        pos_enc[a][i] = 0

    pos_enc = torch.tensor(pos_enc, dtype=torch.float32).to(device)
    lap_pe = torch.tensor(lap_pe, dtype=torch.float32).to(device)
    return coms, anchor_nodes, lap_pe, pos_enc

