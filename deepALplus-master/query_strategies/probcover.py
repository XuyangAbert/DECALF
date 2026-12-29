import numpy as np
import pandas as pd
import torch
from .strategy import Strategy
# from .strategy import Strategy

class ProbCover(Strategy):
    def __init__(self, dataset, net, args_input, args_task):
        # self.relevant_indices = np.concatenate([self.lSet, self.uSet]).astype(int)
        super(ProbCover, self).__init__(dataset, net, args_input, args_task)
    # def __init__(self, cfg, lSet, uSet, budgetSize, delta):
    #     self.cfg = cfg
    #     self.ds_name = self.cfg['DATASET']['NAME']
    #     self.seed = self.cfg['RNG_SEED']
    #     self.all_features = ds_utils.load_features(self.ds_name, self.seed)
    #     self.lSet = lSet
    #     self.uSet = uSet
    #     self.budgetSize = budgetSize
    #     self.delta = delta
    #     self.relevant_indices = np.concatenate([self.lSet, self.uSet]).astype(int)
    #     self.rel_features = self.all_features[self.relevant_indices]
    #     self.graph_df = self.construct_graph()

    def construct_graph(self, batch_size=500):
        """
        creates a directed graph where:
        x->y iff l2(x,y) < delta.

        represented by a list of edges (a sparse matrix).
        stored in a dataframe
        """
        xs, ys, ds = [], [], []
        print(f'Start constructing graph using delta={self.delta}')
        # distance computations are done in GPU
        cuda_feats = torch.tensor(self.rel_features).cuda()
        for i in range(len(self.rel_features) // batch_size):
            # distance comparisons are done in batches to reduce memory consumption
            cur_feats = cuda_feats[i * batch_size: (i + 1) * batch_size]
            dist = torch.cdist(cur_feats, cuda_feats)
            mask = dist < self.delta
            # saving edges using indices list - saves memory.
            x, y = mask.nonzero().T
            xs.append(x.cpu() + batch_size * i)
            ys.append(y.cpu())
            ds.append(dist[mask].cpu())

        xs = torch.cat(xs).numpy()
        ys = torch.cat(ys).numpy()
        ds = torch.cat(ds).numpy()

        df = pd.DataFrame({'x': xs, 'y': ys, 'd': ds})
        print(f'Finished constructing graph using delta={self.delta}')
        print(f'Graph contains {len(df)} edges.')
        return df

    def select_samples(self):
        """
        selecting samples using the greedy algorithm.
        iteratively:
        - removes incoming edges to all covered samples
        - selects the sample high the highest out degree (covers most new samples)

        """
        print(f'Start selecting {self.budgetSize} samples.')
        selected = []
        # removing incoming edges to all covered samples from the existing labeled set
        edge_from_seen = np.isin(self.graph_df.x, np.arange(len(self.lSet)))
        covered_samples = self.graph_df.y[edge_from_seen].unique()
        cur_df = self.graph_df[(~np.isin(self.graph_df.y, covered_samples))]
        for i in range(self.budgetSize):
            coverage = len(covered_samples) / len(self.relevant_indices)
            # selecting the sample with the highest degree
            degrees = np.bincount(cur_df.x, minlength=len(self.relevant_indices))
            # print(f'Iteration is {i}.\tGraph has {len(cur_df)} edges.\tMax degree is {degrees.max()}.\tCoverage is {coverage:.3f}')
            cur = degrees.argmax()
            # cur = np.random.choice(degrees.argsort()[::-1][:5]) # the paper randomizes selection

            # removing incoming edges to newly covered samples
            new_covered_samples = cur_df.y[(cur_df.x == cur)].values
            assert len(np.intersect1d(covered_samples, new_covered_samples)) == 0, 'all samples should be new'
            cur_df = cur_df[(~np.isin(cur_df.y, new_covered_samples))]

            covered_samples = np.concatenate([covered_samples, new_covered_samples])
            selected.append(cur)

        assert len(selected) == self.budgetSize, 'added a different number of samples'
        activeSet = self.relevant_indices[selected]
        remainSet = np.array(sorted(list(set(self.uSet) - set(activeSet))))

        print(f'Finished the selection of {len(activeSet)} samples.')
        # print(f'Active set is {activeSet}')
        return activeSet, remainSet
    def query(self,label_budget):
        labeled_idxs, labeled_data = self.dataset.get_labeled_data()
        unlabeled_idxs, unlabeled_data = self.dataset.get_unlabeled_data()
        self.lSet = labeled_idxs
        self.uSet = unlabeled_idxs
        self.budgetSize = label_budget
        self.delta = 0.05
        idxs, samples = self.dataset.get_train_data()
        embedding_samples = self.get_embeddings(samples).numpy()
        self.all_features = embedding_samples
        self.relevant_indices = np.concatenate([self.lSet, self.uSet]).astype(int)
        self.rel_features = self.all_features[self.relevant_indices]
        self.graph_df = self.construct_graph()
        query_idx, remain_idx = self.select_samples()
        print(f'No of queried samples: '{len(np.unique(query_idx))})
        return query_idx
