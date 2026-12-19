import numpy as np
from surprise import PredictionImpossible
from six import iteritems
from surprise import AlgoBase
import heapq
from statistics import median
from scipy.stats import entropy
from statistics import stdev
from surprise.model_selection import train_test_split
from scipy.stats import wasserstein_distance
from scipy.stats import dirichlet
import collections
from tqdm import tqdm
import math
from surprise import accuracy
# from surprise.prediction_algorithms.predictions import Prediction
from collections import OrderedDict


class mySymmetricAlgo(AlgoBase):
    def __init__(self, sim_options={}, verbose=True, **kwargs):

        AlgoBase.__init__(self, sim_options=sim_options, **kwargs)
        self.verbose = verbose

    def fit(self, trainset):

        AlgoBase.fit(self, trainset)

        ub = self.sim_options['user_based']
        self.n_x = self.trainset.n_users if ub else self.trainset.n_items   # |U|or|I|
        self.n_y = self.trainset.n_items if ub else self.trainset.n_users   # |U|or|I|
        self.xr = self.trainset.ur if ub else self.trainset.ir   # user ratings or item ratings
        self.yr = self.trainset.ir if ub else self.trainset.ur   # user ratings or item ratings

        return self

    def switch(self, u_stuff, i_stuff):
        """Return x_stuff and y_stuff depending on the user_based field."""

        if self.sim_options['user_based']:
            return u_stuff, i_stuff
        else:
            return i_stuff, u_stuff


class RJMSD(mySymmetricAlgo):
    def __init__(self, k=40, min_k=1, sim_options={}, verbose=True,**kwargs):
        
        mySymmetricAlgo.__init__(self, sim_options=sim_options,
                               verbose=verbose, **kwargs)
        self.k = k
        self.min_k = min_k
        # self.alpha = alpha
        self.beta = 0.5

    def fit(self, trainset):
        mySymmetricAlgo.fit(self, trainset)
        print('Computing item similarity matrix...')
        item_similarity = np.zeros((self.trainset.n_items, self.trainset.n_items), dtype=np.double)
        
        # Calculate empirical distributions
        empirical_distributions = {}
        for _, _, rating in self.trainset.all_ratings():
            if rating not in empirical_distributions:
                empirical_distributions[rating] = 1
            else:
                empirical_distributions[rating] += 1
        
        # Normalize empirical distributions
        total_ratings = sum(empirical_distributions.values())
        for rating in empirical_distributions:
            empirical_distributions[rating] /= total_ratings
            
        self.means = np.zeros(self.trainset.n_users)
        for x, ratings in iteritems(self.trainset.ur):
            self.means[x] = np.mean([r for (_, r) in ratings])
        # print(self.means)

        self.itemMaxlen = max([len(rates) for _, rates in self.trainset.ir.items()]) 
        self.userMaxlen = max([len(rates) for _, rates in self.trainset.ur.items()])

        self.itemmeans = np.zeros(self.trainset.n_items)
        for x, ratings in iteritems(self.trainset.ir):
            self.itemmeans[x] = np.mean([r for (_, r) in ratings])
            
        self.itemstd = np.zeros(self.trainset.n_items)
        for x, ratings in iteritems(self.trainset.ir):
            self.itemstd[x] = np.std([r for (_, r) in ratings])

        # print(self.itemmeans)

        self.median = np.zeros(self.trainset.n_users)
        for x, ratings in iteritems(self.trainset.ur):
            self.median[x] = median([r for (_, r) in ratings])

        self.std = np.zeros(self.trainset.n_users)
        for x, ratings in iteritems(self.trainset.ur):
            self.std[x] = np.std([r for (_, r) in ratings])

        self.medianvalue = (trainset.rating_scale[1] + trainset.rating_scale[0]) / 2.0
        self.maxminesmin = (trainset.rating_scale[1] - trainset.rating_scale[0]) * 1.0

        self.medstd = np.zeros(self.trainset.n_users)
        for x, ratings in iteritems(self.trainset.ur):
            # self.medstd[x] = math.sqrt(sum(pow(x - self.median[x], 2) for (_, x) in ratings) / len(ratings))
            # self.medstd[x] = math.sqrt(np.sum(np.power([x - self.median[x] for (_, x) in ratings], 2)))
            self.medstd[x] = math.sqrt(np.sum(np.power([x - self.medianvalue for (_, x) in ratings], 2)))

        
        print('Computing user similarity matrix...')
        mySimilarity = np.zeros((self.trainset.n_users, self.trainset.n_users), dtype=np.double)      
        
        
        pbar = tqdm(total=self.trainset.n_users * self.trainset.n_users)
        for useri, ratesi in self.trainset.ur.items():
            if useri not in self.testusers:
                pbar.update(trainset.n_users)
                continue
            items_i = {item: rating for item, rating in ratesi}
            set_i = set(items_i)
            for userj, ratesj in self.trainset.ur.items():
                Commonitems = 0 # 数量
                # MSD = 0
                # for itemi, ratei in ratesi:
                #     for itemj, ratej in ratesj:
                #         if itemi == itemj:
                #             Commonitems += 1
                #             MSD += (ratei - ratej) ** 2
                # leni = len(ratesi) - Commonitems
                # lenj= len(ratesj) - Commonitems
                
                items_j = {item: rating for item, rating in ratesj}
                set_j = set(items_j)
                common_items = set_i & set_j  # 集合交集
                Commonitems = len(common_items)
                
                MSD = sum((items_i[item] - items_j[item]) ** 2 for item in common_items)
                leni = len(set_i - common_items)
                lenj = len(set_j - common_items)
                RJacciard = (1 / (1 + 1 / Commonitems + leni / (1 + leni) + 1 / (1 + lenj))) * (1 - MSD / Commonitems) if Commonitems != 0 else 0

                mySimilarity[useri, userj] = RJacciard
                pbar.update(1)
        pbar.close()
        self.sim = mySimilarity
        # print(1)
        # print(mySimilarity)
        # print(self.sim)
        print('Done computing user similarity matrix.')

        return self

    def estimate(self, u, i):

        if not (self.trainset.knows_user(u) and self.trainset.knows_item(i)):  # both know
            raise PredictionImpossible('User and/or item is unknown.')

        x, y = self.switch(u, i)

        neighbors = [(x2, self.sim[x, x2], r) for (x2, r) in self.yr[y]]
        k_neighbors = heapq.nlargest(self.k, neighbors, key=lambda t: t[1])

        est = self.means[x]

        # compute weighted average
        sum_sim = sum_ratings = actual_k = 0
        for (nb, sim, r) in k_neighbors:
            if sim > 0:
                sum_sim += sim
                sum_ratings += sim * (r - self.means[nb])
                actual_k += 1

        if actual_k < self.min_k:
            sum_ratings = 0

        try:
            est += sum_ratings / sum_sim
        except ZeroDivisionError:
            pass  # return mean

        details = {'actual_k': actual_k}
        # print(details)
        return est, details

    def nspCalc(self):
        sp = 0
        total = 0

        for user in self.testusers:
            for item in self.trainset.ir.keys():
                total += 1
                x, y = user, item
                neighbors = [(x2, self.sim[x, x2], r) for (x2, r) in self.yr[y]]
                if not neighbors:  # empty list
                    continue
                k_neighbors = heapq.nlargest(self.k, neighbors, key=lambda t: t[1])
                sum_sim = sum_ratings = actual_k = 0
                for (nb, sim, r) in k_neighbors:
                    if sim > 0:
                        sum_sim += sim
                        sum_ratings += sim * (r - self.means[nb])
                        actual_k += 1

                if actual_k < self.min_k:
                    continue
                if sum_sim == 0:
                    continue
                sp += 1
        return sp/total

    def test2(self, testset, verbose=False):
        # The ratings are translated back to their original scale.
        predictions = [self.predict(uid,
                                    iid,
                                    r_ui_trans,
                                    clip=False,
                                    verbose=verbose)
                       for (uid, iid, r_ui_trans) in testset]
        return predictions

