from surprise import SVD
from surprise import Dataset
from collections import defaultdict
from surprise.model_selection import cross_validate
from surprise import prediction_algorithms
from surprise import similarities
import numpy as np
from surprise import PredictionImpossible
from six import iteritems
from surprise import AlgoBase
import heapq
from statistics import median
from statistics import stdev
from surprise.model_selection import train_test_split
from scipy.stats import wasserstein_distance
from scipy.stats import dirichlet
import collections
from tqdm import tqdm
import math
from surprise import accuracy
# from surprise.prediction_algorithms.predictions import Prediction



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


class EGJSM(mySymmetricAlgo):
    def __init__(self, k=40, min_k=1, sim_options={}, verbose=True, **kwargs):

        mySymmetricAlgo.__init__(self, sim_options=sim_options,
                               verbose=verbose, **kwargs)

        self.k = k
        self.min_k = min_k
        self.testusers = []

    def fit(self, trainset):

        mySymmetricAlgo.fit(self, trainset)
        # self.sim = self.compute_similarities()  # TODO:change codes here
        # self.sim = np.identity(self.sim.shape[0])

        mySimilarity = np.zeros((self.trainset.n_users, self.trainset.n_users), dtype=np.double)
        self.means = np.zeros(self.trainset.n_users)
        for x, ratings in iteritems(self.trainset.ur):
            self.means[x] = np.mean([r for (_, r) in ratings])
        # print(self.means)

        self.itemmeans = np.zeros(self.trainset.n_items)
        self.item_max_rating = np.zeros(self.trainset.n_items)
        self.item_min_rating = np.zeros(self.trainset.n_items)
        for x, ratings in iteritems(self.trainset.ir):
            self.itemmeans[x] = np.mean([r for (_, r) in ratings])
            self.item_max_rating[x] = max([r for (_, r) in ratings])
            self.item_min_rating[x] = min([r for (_, r) in ratings])

        # print(self.itemmeans)

        self.median = np.zeros(self.trainset.n_users)
        for x, ratings in iteritems(self.trainset.ur):
            self.median[x] = median([r for (_, r) in ratings])

        self.std = np.zeros(self.trainset.n_users)
        for x, ratings in iteritems(self.trainset.ur):
            self.std[x] = np.std([r for (_, r) in ratings])

        self.medianvalue = (trainset.rating_scale[1] + trainset.rating_scale[0]) / 2.0
        self.maxminesmin = (trainset.rating_scale[1] - trainset.rating_scale[0]) * 1.0
        
        all_ratings = [r for (_, _, r) in self.trainset.all_ratings()]
        self.med_plus = np.median([r for r in all_ratings if r >= self.medianvalue])
        self.med_minus = np.median([r for r in all_ratings if r < self.medianvalue])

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
            for userj, ratesj in self.trainset.ur.items():
                # if mySimilarity[userj, useri] != 0:
                #     mySimilarity[useri, userj] = mySimilarity[userj, useri]
                #     continue
                PSS = 0
                Commonitems = 0 
                Gower = 0
                d = np.zeros((self.trainset.n_items), dtype=np.double)
                # w = np.zeros((self.trainset.n_items), dtype=np.double) # 权重用共同项目数量表示
                for itemi, ratei in ratesi:
                    for itemj, ratej in ratesj:     
                        if itemi == itemj:
                            Commonitems += 1
                            # w[itemi] = 1
                            rk = self.item_max_rating[itemi] - self.item_min_rating[itemi]
                            d[itemi] = (1 - math.fabs(ratei - ratej) / (1 + rk)) if (ratei - ratej == rk) else (1 - math.fabs(ratei - ratej) / rk)
                            # 复现时把Proximity部分平方了，原文应该笔误############################################
                            if (ratei >= self.medianvalue and ratej >= self.medianvalue) or (ratei <= self.medianvalue and ratej <= self.medianvalue):
                                Proximity = ((math.fabs(ratei - ratej) - (self.med_plus + self.med_minus) / 2) / self.maxminesmin) ** 2
                            else:
                                if math.fabs(ratei - ratej) > self.medianvalue:
                                    delta = 0.5
                                else:
                                    delta = 0.25
                                Proximity = delta / ((math.fabs(ratei - ratej) * self.maxminesmin)) ** 2
                            Significance = (1 + math.exp(
                            -1 * math.fabs(ratei - self.medianvalue) * math.fabs(ratej - self.medianvalue))) ** -1
                            Singularity = 1 - (1 + math.exp(-math.fabs(
                            0.5 * (ratei + ratej) - self.itemmeans[itemi]))) ** -1
                            Gower += d[itemi] 
                            PSS += Proximity * Significance * Singularity
                        Gower = Gower / Commonitems if Commonitems != 0 else 0
                        Jacci = Commonitems / (len(ratesi) + len(ratesj) - Commonitems)
                mySimilarity[useri, userj] = PSS * Jacci * Gower
                # print(PIP)
                pbar.update(1)
        pbar.close()
        self.sim = mySimilarity
        # print(1)
        # print(mySimilarity)
        print(self.sim)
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


        
        