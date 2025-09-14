
from sklearn.preprocessing import MinMaxScaler

import argparse
import time
from Dataset import *
from MGTAB_models import *
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import warnings

from utils import *




warnings.filterwarnings('ignore')


parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='bot', help='detection task of stance or bot')
parser.add_argument('--relation_select', type=int, default=[0,1], nargs='+', help='selection of relations in the graph (0-6)')
parser.add_argument('--random_seed', type=int, default=[0,1,2,3,4], nargs='+', help='selection of random seeds')
parser.add_argument('--hidden_dimension', type=int, default=64, help='number of hidden units')
parser.add_argument('--out_dimension', type=int, default=2, help='number of hidden units')
parser.add_argument('--dropout', type=float, default=0.3, help='dropout rate (1 - keep probability)')
parser.add_argument('--FFN_dropout', type=float, default=0.3, help='dropout rate (1 - keep probability)')
parser.add_argument('--edge_dropout', type=float, default=0.3, help='dropout rate (1 - keep probability)')
parser.add_argument('--epochs', type=int, default=200, help='training epochs')
parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
parser.add_argument('--weight_decay', type=float, default=0.0, help='weight decay for optimizer')
parser.add_argument('--alpha', type=float, default=0.1, help='weight decay for optimizer')
parser.add_argument('--beta', type=float, default=0.3, help='weight decay for optimizer')
parser.add_argument('--intervals', type=int, default=4, help='weight decay for optimizer')

args = parser.parse_args()
print(args)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main(seed):
    dataset = MGTAB('./Dataset/MGTAB')
    data = dataset[0]

    assert args.task in ['stance', 'bot'], "args.task should be choose from ['stance', 'bot']"
    data.y = data.y2

    sample_number = len(data.y)
    shuffled_idx = shuffle(np.array(range(sample_number)), random_state=seed)
    train_idx = shuffled_idx[:int(0.7 * sample_number)]
    val_idx = shuffled_idx[int(0.7 * sample_number):int(0.9 * sample_number)]
    test_idx = shuffled_idx[int(0.9 * sample_number):]
    data.train_mask = sample_mask(train_idx, sample_number)
    data.val_mask = sample_mask(val_idx, sample_number)
    data.test_mask = sample_mask(test_idx, sample_number)

    train_mask = data.train_mask
    val_mask = data.val_mask
    test_mask = data.test_mask

    index_select_list = (data.edge_type == 100)
    relation_dict = {
        0:'followers',
        1:'friends',
        2:'mention',
        3:'reply',
        4:'quoted',
        5:'url',
        6:'hashtag'
    }

    print('relation used:', end=' ')
    for features_index in args.relation_select:
            index_select_list = index_select_list + (features_index == data.edge_type)
            print('{}'.format(relation_dict[features_index]), end='  ')
    print('\n')
    edge_index = data.edge_index[:, index_select_list]
    edge_type = data.edge_type[index_select_list]


    edge_type_feature = edge_type_feat(edge_type, edge_index, data.x)
    edge_type_feature = torch.tensor(MinMaxScaler().fit_transform(edge_type_feature), dtype=torch.float32)
    data.num_prop = torch.cat([data.num_prop,edge_type_feature],dim=-1)
    data.num_prop = DTE(data.num_prop, data.y, train_idx, args.intervals)
    data.homo_edge = edge_index
    data.homo_edge_labels, data.homo_edge_train_mask = generate_edges_labels(data.homo_edge,data.y,train_idx)
    data.edge_index = edge_index
    data.edge_type = edge_type
    data = data.to(device)


    model = BotBR(args, data).to(device)


    loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                  lr=args.lr, weight_decay=args.weight_decay)
    early_stopping = EarlyStopping(patience=50, verbose=False,
                                   save_path='checkpoint/MGTAB/checkpoint_MGTAB_drop{}_fnn{}_edge{}_seed{}_alpha{}_beta{}.pt'.format(args.dropout,args.FFN_dropout,args.edge_dropout,seed,args.alpha,args.beta))

    def train(epoch):
        model.train()
        output,feat,original_x,score = model(data.tweets_tensor,data.num_prop,data.cat_prop,data.edge_index, data.edge_type)
        edge_train_mask = data.homo_edge_train_mask.bool()
        edge_train_label = data.homo_edge_labels[edge_train_mask]
        edge_loss_train = F.cross_entropy(score[edge_train_mask],edge_train_label)
        node_diff_loss = model.cons_loss(data.edge_index,feat,score,original_x,data.edge_type,data.train_mask)
        loss_train = loss(output[data.train_mask], data.y[data.train_mask]) + args.alpha * edge_loss_train + args.beta * node_diff_loss
        out = output.max(1)[1].to('cpu').detach().numpy()
        label = data.y.to('cpu').detach().numpy()
        acc_train = accuracy_score(label[train_mask], out[train_mask])
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

        with torch.no_grad():
            model.eval()
            output,_,_,_ = model(data.tweets_tensor,data.num_prop,data.cat_prop, data.edge_index, data.edge_type)
            out = output.max(1)[1].to('cpu').detach().numpy()
            label = data.y.to('cpu').detach().numpy()
            acc_val = accuracy_score(label[val_mask], out[val_mask])
            acc_test = accuracy_score(label[test_mask], out[test_mask])

        print('Epoch: {:04d}'.format(epoch + 1),
              'loss_train: {:.4f}'.format(loss_train),
              'acc_train: {:.4f}'.format(acc_train),
              'acc_val: {:.4f}'.format(acc_val),
              'acc_test: {:.4f}'.format(acc_test),
              )
        return acc_val, model


    def test():
        model.eval()
        output,_,_,_ = model(data.tweets_tensor, data.num_prop, data.cat_prop,  data.edge_index, data.edge_type)
        out = output.max(1)[1].to('cpu').detach().numpy()
        label = data.y.to('cpu').detach().numpy()
        acc_test = accuracy_score(label[test_mask],out[test_mask])
        f1 = f1_score(label[test_mask],out[test_mask])
        precision = precision_score(label[test_mask],out[test_mask])
        recall = recall_score(label[test_mask],out[test_mask])
        return acc_test, f1, precision, recall

    model.apply(init_weights)


    max_val_acc = 0
    max_epoch = 0
    for epoch in range(args.epochs):
        acc_val, model2 = train(epoch)
        early_stopping(acc_val, model2)
        if acc_val >= max_val_acc:
            max_val_acc = acc_val
            max_epoch = epoch + 1
        if early_stopping.early_stop:
            print('Early stopping!')
            break
    model.load_state_dict(torch.load('checkpoint/MGTAB/checkpoint_MGTAB_drop{}_fnn{}_edge{}_seed{}_alpha{}_beta{}.pt'.format(args.dropout,args.FFN_dropout,args.edge_dropout,seed,args.alpha,args.beta),map_location=device))

    acc_test, f1, precision, recall = test()
    max_acc = acc_test
    max_f1 = f1
    max_precision = precision
    max_recall = recall

    print("Test set results:",
          "epoch= {:}".format(max_epoch),
          "test_accuracy= {:.4f}".format(max_acc),
          "precision= {:.4f}".format(max_precision),
          "recall= {:.4f}".format(max_recall),
          "f1_score= {:.4f}".format(max_f1)
          )

    return max_acc, max_precision, max_recall, max_f1



if __name__ == "__main__":

    t = time.time()
    acc_list =[]
    precision_list = []
    recall_list = []
    f1_list = []
    for i, seed in enumerate(args.random_seed):
        print('\ntraning {}th model'.format(i+1))
        set_random_seed(seed)
        acc, precision, recall, f1 = main(seed)
        acc_list.append(acc*100)
        precision_list.append(precision*100)
        recall_list.append(recall*100)
        f1_list.append(f1*100)

    print('acc:       {:.2f} + {:.2f}'.format(np.array(acc_list).mean(), np.std(acc_list)))
    print('precision: {:.2f} + {:.2f}'.format(np.array(precision_list).mean(), np.std(precision_list)))
    print('recall:    {:.2f} + {:.2f}'.format(np.array(recall_list).mean(), np.std(recall_list)))
    print('f1:        {:.2f} + {:.2f}'.format(np.array(f1_list).mean(), np.std(f1_list)))
    print('total time:', time.time() - t)




