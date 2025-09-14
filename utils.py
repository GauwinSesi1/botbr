import torch
import torch.nn as nn
from scipy.sparse import csr_matrix, coo_matrix
import numpy as np
import pandas as pd
import toad
import os
import random

def sample_mask(idx, l):
    """Create mask."""
    mask = torch.zeros(l)
    mask[idx] = 1
    return torch.as_tensor(mask, dtype=torch.bool)

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.kaiming_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.0)


def edge_type_feat(edge_type, edge_index, x):
    edge_index= edge_index.T
    edge_type_adj = coo_matrix(
        (edge_type.numpy(), (edge_index[:, 0], edge_index[:, 1])),
        shape=(x.shape[0], x.shape[0]),)
    edge_type_feat = np.zeros((x.shape[0], np.unique(edge_type.numpy()).size))
    for i in range(x.shape[0]):
        row = edge_type_adj.data[edge_type_adj.row == i]
        unique, counts = np.unique(row, return_counts=True)
        for j, k in zip(unique, counts):
            edge_type_feat[i, j] = k
    return torch.tensor(edge_type_feat,dtype=torch.float32)


def DTE(features, labels, train_indices, num_partitions):
    data_frame = pd.DataFrame(features)
    train_features = data_frame.iloc[train_indices]
    train_labels = pd.DataFrame(labels[train_indices])
    combiner = toad.transform.Combiner()
    combiner.fit(train_features, train_labels, method='dt', min_samples=0.01, n_bins=num_partitions)
    binarized_features = combiner.transform(data_frame)
    binarized_features_dummies = pd.get_dummies(binarized_features.astype('category'))
    combined_features = pd.concat([data_frame, binarized_features_dummies], axis=1)
    combined_features = combined_features.astype(float)
    tensor_features = torch.FloatTensor(combined_features.values).contiguous()
    return tensor_features


def set_random_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def generate_edges_labels(edges, labels, train_idx):
    row, col = edges
    edge_labels = []
    edge_train_mask = []

    for i, j in zip(row, col):
        i = i.item()
        j = j.item()
        if labels[i] == labels[j]:
            edge_labels.append(1)
        else:
            edge_labels.append(0)
        if i in train_idx and j in train_idx:
            edge_train_mask.append(1)
        else:
            edge_train_mask.append(0)
    edge_labels = torch.Tensor(edge_labels).long()
    edge_train_mask = torch.Tensor(edge_train_mask).bool()
    return edge_labels, edge_train_mask

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""

    def __init__(self, patience, verbose=False, delta=0, save_path='checkpoint.pt'):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.save_path = save_path

    def __call__(self, val_loss, model):

        score = val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score:
            self.counter += 1
            # print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """Saves model when validation loss decrease."""
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.save_path)
        self.val_loss_min = val_loss