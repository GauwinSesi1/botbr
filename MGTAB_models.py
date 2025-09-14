import torch
from torch import nn
from torch_geometric.nn import MessagePassing
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.utils import scatter
import numpy as np


def create_ffn(in_deimension, hidden_dimension, dropout_rate=0.3):
    fnn_layers = []
    fnn_layers.append(torch.nn.Linear(in_deimension, hidden_dimension))
    fnn_layers.append(torch.nn.LeakyReLU())
    fnn_layers.append(torch.nn.Dropout(p=dropout_rate))
    fnn_layers.append(torch.nn.Linear(hidden_dimension, hidden_dimension))
    fnn_layers.append(torch.nn.LeakyReLU())
    return torch.nn.Sequential(*fnn_layers)


class EdgeDector(nn.Module):
    def __init__(self, input_dim, output_dim, dropout):
        super().__init__()
        self.d_liner = nn.Linear(input_dim, output_dim)
        self.f_liner = nn.Linear(3 * output_dim, 2)
        self.dropout = nn.Dropout(dropout)
        self.activate = nn.LeakyReLU()

    def forward(self, src, dst):
        src = self.d_liner(src)
        dst = self.d_liner(dst)
        e_feats = torch.cat([src, dst, src - dst], dim=1)
        e_feats = self.activate(e_feats)
        e_feats = self.dropout(e_feats)
        score = self.f_liner(e_feats)
        return score


class EdgeAttionConv(MessagePassing):

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_relations=2,
                 EdgeDector=None):
        super(EdgeAttionConv, self).__init__(aggr='add')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.relation_weight = nn.Linear((num_relations+1) * out_channels, out_channels)
        self.relu = nn.LeakyReLU()
        self.tahn = nn.Tanh()
        self.attention = []
        self.EdgeDector = EdgeDector

    def get_embedding(self, x):
        return self.root_weight(x)

    def forward(self, x, edge_index, edge_type):
        root_x = x
        x_relation = []
        x_relation.append(x)
        edge_score = self.EdgeDector(root_x[edge_index[0]],root_x[edge_index[1]])
        normalized_score = torch.softmax(edge_score,dim=1)
        for r in range(self.num_relations):
            x_r = self.propagate(edge_index[:, edge_type == r],
                                 x=root_x,
                                 node_num=x.size(0),
                                 edge_att=normalized_score[edge_type == r])
            x_relation.append(x_r)
        total_x_relation = torch.cat(
            x_relation,
            dim=1)
        total_x_relation = self.relu(total_x_relation)
        x = self.relation_weight(total_x_relation) + root_x
        return x,edge_score

    def message(self, x_i: Tensor, x_j: Tensor, edge_index: Tensor,
                node_num: int,edge_att:Tensor) -> Tensor:
        index = edge_index[1]
        src = torch.ones_like(index).float().to(x_j.device)
        norm = scatter(src, index, dim=0, dim_size=node_num,
                       reduce='sum').clamp_(1.0)
        alpha = edge_att[:, 1]
        x_j = x_j / norm.index_select(0, index).unsqueeze(-1) * alpha.view(-1, 1)
        return x_j


    def homo_aggr(self, x, edge_index):
        root_x = self.root_weight(x)
        x_r = self.propagate(edge_index,
                             x=root_x,
                             node_num=x.size(0))
        return x_r + root_x


class BotBR(nn.Module):
    def __init__(self, args, data=None):
        super().__init__()
        self.dropout = args.dropout
        self.hidden = args.hidden_dimension
        self.relation_num = len(args.relation_select)
        self.out_dim = args.out_dimension
        self.ffn_dropout = args.FFN_dropout
        self.edge_dropout = args.edge_dropout
        self.EdgeDector = EdgeDector(self.hidden, self.hidden, self.edge_dropout)

        self.mlp1 = create_ffn(data.tweets_tensor.shape[1], self.hidden, self.ffn_dropout)
        self.mlp2 = create_ffn(data.num_prop.shape[1], self.hidden, self.ffn_dropout)
        self.mlp3 = create_ffn(data.cat_prop.shape[1], self.hidden, self.ffn_dropout)

        self.relation_weight = nn.Linear(3 * self.hidden, 3 * self.hidden)

        self.rgcn1 = EdgeAttionConv(self.hidden, self.hidden, num_relations=self.relation_num,
                                    EdgeDector=self.EdgeDector)

        self.linear_output = nn.Linear(self.hidden, self.out_dim)
        self.relu = nn.LeakyReLU()
        self.CrossEntropyLoss = nn.CrossEntropyLoss()


    def ssl_loss(self, data1, data2):
        loss = torch.mean(F.pairwise_distance(data1, data2))
        return loss

    def getMixFeature(self, feat1, feat2, feat3):
        t = self.mlp1(feat1)
        n = self.mlp2(feat2)
        b = self.mlp3(feat3)
        total_x_relation = torch.cat([t, n, b], dim=-1)
        relation_weight = self.relation_weight(total_x_relation)
        relation_weight = self.relu(relation_weight)
        relation_weight = relation_weight.view(-1, 3, self.hidden)
        relation_weight = torch.softmax(relation_weight, dim=1)  
        total_x_relation = total_x_relation.view(-1, 3, self.hidden)
        feat = torch.sum(total_x_relation * relation_weight, dim=1)
        return feat

    def forward(self, feat1, feat2, feat3, edge_index, edge_type):
        feat = self.getMixFeature(feat1, feat2, feat3)
        x1,score = self.rgcn1(feat, edge_index, edge_type)
        x3 = self.linear_output(F.dropout(x1, p=self.dropout, training=self.training))
        return x3,feat,x1,score


    def cons_loss(self, homo_edge,feat,score,original_x,edge_type, train_mask):
        mask = F.softmax(score)[:, 1] > 0.5
        self.eval()
        mask_x,_ = self.rgcn1(feat, homo_edge[:, mask], edge_type[mask])
        self.train()
        node_diff_loss = torch.mean(F.pairwise_distance(original_x[:len(train_mask)][train_mask], mask_x[:len(train_mask)][train_mask]), dim=0)
        return node_diff_loss

