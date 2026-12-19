from AlphaDivergence import AlphaDivergenceSimilarity, mySymmetricAlgo

# import numpy as np
# from surprise import PredictionImpossible
# from six import iteritems
# from surprise import AlgoBase
# import heapq
# from statistics import median
# from scipy.stats import entropy
# from statistics import stdev
# from surprise.model_selection import train_test_split
# from scipy.stats import wasserstein_distance
# from scipy.stats import dirichlet
# import collections
# from tqdm import tqdm
# import math
# from surprise import accuracy
# # from surprise.prediction_algorithms.predictions import Prediction
# from collections import OrderedDict


# class mySymmetricAlgo(AlgoBase):
#     def __init__(self, sim_options={}, verbose=True, **kwargs):

#         AlgoBase.__init__(self, sim_options=sim_options, **kwargs)
#         self.verbose = verbose

#     def fit(self, trainset):

#         AlgoBase.fit(self, trainset)

#         ub = self.sim_options['user_based']
#         self.n_x = self.trainset.n_users if ub else self.trainset.n_items   # |U|or|I|
#         self.n_y = self.trainset.n_items if ub else self.trainset.n_users   # |U|or|I|
#         self.xr = self.trainset.ur if ub else self.trainset.ir   # user ratings or item ratings
#         self.yr = self.trainset.ir if ub else self.trainset.ur   # user ratings or item ratings

#         return self

#     def switch(self, u_stuff, i_stuff):
#         """Return x_stuff and y_stuff depending on the user_based field."""

#         if self.sim_options['user_based']:
#             return u_stuff, i_stuff
#         else:
#             return i_stuff, u_stuff


# class AlphaDivergenceSimilarity(mySymmetricAlgo):
#     def __init__(self, k=40, min_k=1, sim_options={}, verbose=True, alpha=5, epsilon=1e-6, penalty=0.5, item_cache=None, **kwargs):
        
#         mySymmetricAlgo.__init__(self, sim_options=sim_options,
#                                verbose=verbose, **kwargs)
#         self.k = k
#         self.min_k = min_k
#         self.alpha = float(alpha)
#         self.epsilon = float(epsilon)
#         if self.alpha in (0, 1) or not 0 < self.epsilon < 1:
#             raise ValueError("Invalid alpha or epsilon")
#         self.beta = 0.5
#         self.penalty = float(penalty)
#         if not 0 < self.penalty <= 1:
#             raise ValueError("penalty must be in (0, 1]")
#         self.item_cache = item_cache

#     def fit(self, trainset):
#         mySymmetricAlgo.fit(self, trainset)
#         print('Computing item similarity matrix...')
        
#         # Calculate empirical distributions
#         empirical_distributions = {}
#         for _, _, rating in self.trainset.all_ratings():
#             if rating not in empirical_distributions:
#                 empirical_distributions[rating] = 1
#             else:
#                 empirical_distributions[rating] += 1
        
#         # Normalize empirical distributions
#         total_ratings = sum(empirical_distributions.values())
#         for rating in empirical_distributions:
#             empirical_distributions[rating] /= total_ratings
            
#         self.means = np.zeros(self.trainset.n_users)
#         for x, ratings in iteritems(self.trainset.ur):
#             self.means[x] = np.mean([r for (_, r) in ratings])
#         # print(self.means)

#         self.itemMaxlen = max([len(rates) for _, rates in self.trainset.ir.items()]) 
#         self.userMaxlen = max([len(rates) for _, rates in self.trainset.ur.items()])

#         self.itemmeans = np.zeros(self.trainset.n_items)
#         self.item_max_rating = np.zeros(self.trainset.n_items)
#         self.item_min_rating = np.zeros(self.trainset.n_items)
#         for x, ratings in iteritems(self.trainset.ir):
#             self.itemmeans[x] = np.mean([r for (_, r) in ratings])
#             self.item_max_rating[x] = max([r for (_, r) in ratings])
#             self.item_min_rating[x] = min([r for (_, r) in ratings])
            
#         self.itemstd = np.zeros(self.trainset.n_items)
#         for x, ratings in iteritems(self.trainset.ir):
#             self.itemstd[x] = np.std([r for (_, r) in ratings])

#         # print(self.itemmeans)

#         self.median = np.zeros(self.trainset.n_users)
#         for x, ratings in iteritems(self.trainset.ur):
#             self.median[x] = median([r for (_, r) in ratings])

#         self.std = np.zeros(self.trainset.n_users)
#         for x, ratings in iteritems(self.trainset.ur):
#             self.std[x] = np.std([r for (_, r) in ratings])

#         self.medianvalue = (trainset.rating_scale[1] + trainset.rating_scale[0]) / 2.0
#         self.maxminesmin = (trainset.rating_scale[1] - trainset.rating_scale[0]) * 1.0
        
#         all_ratings = [r for (_, _, r) in self.trainset.all_ratings()]
#         self.med_plus = np.median([r for r in all_ratings if r >= self.medianvalue])
#         self.med_minus = np.median([r for r in all_ratings if r < self.medianvalue])

#         self.medstd = np.zeros(self.trainset.n_users)
#         for x, ratings in iteritems(self.trainset.ur):
#             self.medstd[x] = math.sqrt(np.sum(np.power([x - self.medianvalue for (_, x) in ratings], 2)))
        
#         if self.item_cache is not None and self.item_cache.get('key') == (trainset, self.alpha, self.epsilon):
#             item_similarity = self.item_cache['matrix']
#         else:
#             item_similarity = np.zeros((trainset.n_items, trainset.n_items), dtype=np.double)
#             # Precompute item rating distributions once.
#             rating_index = {r: h for h, r in enumerate(empirical_distributions)}
#             item_distributions = np.zeros((self.trainset.n_items, len(rating_index)), dtype=np.double)
#             for item, ratings in self.trainset.ir.items():
#                 for _, rating in ratings:
#                     item_distributions[item, rating_index[rating]] += 1
#                 item_distributions[item] /= len(ratings)

#             item_distributions = (item_distributions + self.epsilon) / (1 + len(rating_index) * self.epsilon)
#             alpha = self.alpha
#             pbar = tqdm(total=self.trainset.n_items ** 2)
#             for itemi in self.trainset.ir:
#                 p = item_distributions[itemi]
#                 for itemj in self.trainset.ir:
#                     q = item_distributions[itemj]
#                     divergence = 0
#                     for h in range(len(p)):
#                         if not (p[h] and q[h]):
#                             term = alpha * p[h] + (1 - alpha) * q[h]
#                         else:
#                             term = alpha * p[h] + (1 - alpha) * q[h] - (p[h] ** alpha) * (q[h] ** (1 - alpha))
#                         divergence += term
#                     divergence /= (alpha * (1 - alpha))
#                     item_similarity[itemi, itemj] = math.exp(-max(0.0, divergence))
#                     pbar.update(1)
#             pbar.close()
#             if self.item_cache is not None:
#                 self.item_cache.update(key=(trainset, self.alpha, self.epsilon), matrix=item_similarity)

#         print('Computing user similarity matrix...')
#         mySimilarity = np.zeros((self.trainset.n_users, self.trainset.n_users), dtype=np.double)

        
#         pbar = tqdm(total=self.trainset.n_users * self.trainset.n_users)
#         for useri, ratesi in self.trainset.ur.items():
#             if useri not in self.testusers:
#                 pbar.update(trainset.n_users)
#                 continue
#             for userj, ratesj in self.trainset.ur.items():
#                 PSS1 = 1
#                 PSS2 = 0
#                 Commonitems = 0 # 数量
#                 Gower = 0
#                 for itemi, ratei in ratesi:
#                     for itemj, ratej in ratesj:
#                         if itemi == itemj:
#                             Commonitems += 1
#                             rk = self.item_max_rating[itemi] - self.item_min_rating[itemi]
#                             Gower += 1 - math.fabs(ratei - ratej) / rk if rk > 0 else 1.0
                            
#                         if (ratei >= self.medianvalue and ratej >= self.medianvalue) or (ratei <= self.medianvalue and ratej <= self.medianvalue):
#                             Proximity = ((math.fabs(ratei - ratej) - (self.med_plus + self.med_minus) / 2) / self.maxminesmin) ** 2
#                             Significance = math.exp(-1 / ((math.fabs(ratei - self.medianvalue) +1) * (math.fabs(ratej - self.medianvalue) + 1)))
#                             Singularity = math.log10(2 + ((ratei + ratej) / 2 - (self.itemmeans[itemi] + self.itemmeans[itemj]) / 2) ** 2) if (ratei > self.itemmeans[itemi] and ratej > self.itemmeans[itemj]) or (ratei < self.itemmeans[itemi] and ratej < self.itemmeans[itemj]) else 0.3010
                          
#                         else:
#                             if math.fabs(ratei - ratej) > self.medianvalue:
#                                 delta = self.penalty
#                             # elif math.fabs(ratei - ratej) == self.medianvalue:
#                             #     delta = self.penalty
#                             else:
#                                 delta = self.penalty / 2
#                             d = math.fabs(ratei - ratej)
#                             D = self.maxminesmin
#                             Proximity = delta * (1 - d / D) ** 2
#                             Significance = 1 / ((math.fabs(ratei - self.medianvalue) +1) * (math.fabs(ratej - self.medianvalue) + 1))
#                             Singularity = math.log10(2 + ((ratei + ratej) / 2 - (self.itemmeans[itemi] + self.itemmeans[itemj]) / 2) ** 2) if (ratei > self.itemmeans[itemi] and ratej > self.itemmeans[itemj]) or (ratei < self.itemmeans[itemi] and ratej < self.itemmeans[itemj]) else 0.3010
#                         Antiprominent = (2 - (1 + math.exp(-len(self.trainset.ur[userj]) / self.userMaxlen)) ** -1)
            
#                         if itemi == itemj:
#                             PSS1 *= (1 + Proximity * Significance * Singularity * Antiprominent * item_similarity[itemi, itemj])
#                         else:
#                             PSS2 += Proximity * Significance * Singularity * Antiprominent * item_similarity[itemi, itemj]

#                 PSS2 = (1 + PSS2 / (len(ratesi) * len(ratesj) - Commonitems)) if (len(ratesi) * len(
#                     ratesj) - Commonitems) != 0 else 1
#                 PSS = PSS1 * PSS2
                
#                 URP = math.exp((-1) * math.fabs(self.means[useri] - self.means[userj]))*math.exp((-1) * math.fabs(
#                     self.std[useri] - self.std[userj]))
#                 wgu = (1 + math.exp((-1) * (Commonitems ** 2 ) / (len(ratesi) + len(ratesj)))) ** (-1) # 加入用户权重Sorgenfrei加号
#                 Gower = Gower / Commonitems if Commonitems != 0 else 0
#                 mySimilarity[useri, userj] = URP * PSS * wgu * (1 + math.exp((-1) * Gower)) ** (-1)            
#                 pbar.update(1)
#         pbar.close()
#         self.sim = mySimilarity
#         print('Done computing user similarity matrix.')

#         return self


#     def estimate(self, u, i):

#         if not (self.trainset.knows_user(u) and self.trainset.knows_item(i)):  # both know
#             raise PredictionImpossible('User and/or item is unknown.')

#         x, y = self.switch(u, i)

#         neighbors = [(x2, self.sim[x, x2], r) for (x2, r) in self.yr[y]]
#         k_neighbors = heapq.nlargest(self.k, neighbors, key=lambda t: t[1])

#         est = self.means[x]

#         # compute weighted average
#         sum_sim = sum_ratings = actual_k = 0
#         for (nb, sim, r) in k_neighbors:
#             if sim > 0:
#                 sum_sim += sim
#                 sum_ratings += sim * (r - self.means[nb])
#                 actual_k += 1
        

#         if actual_k < self.min_k:
#             sum_ratings = 0

#         try:
#             est += sum_ratings / sum_sim
#         except ZeroDivisionError:
#             pass  # return mean

#         details = {'actual_k': actual_k}
#         return est, details

#     def nspCalc(self): # 惩罚邻居相似性低的预测，提升鲁棒性
#         sp = 0
#         total = 0

#         for user in self.testusers:
#             for item in self.trainset.ir.keys():
#                 total += 1
#                 x, y = user, item
#                 neighbors = [(x2, self.sim[x, x2], r) for (x2, r) in self.yr[y]]
#                 if not neighbors:  # empty list
#                     continue
#                 k_neighbors = heapq.nlargest(self.k, neighbors, key=lambda t: t[1])
#                 sum_sim = sum_ratings = actual_k = 0
#                 for (nb, sim, r) in k_neighbors:
#                     if sim > 0:
#                         sum_sim += sim
#                         sum_ratings += sim * (r - self.means[nb])
#                         actual_k += 1

#                 if actual_k < self.min_k:
#                     continue
#                 if sum_sim == 0:
#                     continue
#                 sp += 1
#         return sp/total if total != 0 else 0

#     def test2(self, testset, verbose=False):
#         # The ratings are translated back to their original scale.
#         predictions = [self.predict(uid,
#                                     iid,
#                                     r_ui_trans,
#                                     clip=False,
#                                     verbose=verbose)
#                        for (uid, iid, r_ui_trans) in testset]
#         return predictions

