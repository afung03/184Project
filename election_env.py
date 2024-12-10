import gym
import numpy as np
import scipy

class State():
    def __init__(self, name, ecvs, voters):
        self.name = name
        # number of electoral college votes
        self.ecvs = ecvs
        # array of voters
        self.voters = voters

class Voter():
    def __init__(self, prefs, tol, w):
        self.prefs = prefs
        self.tolerance = tol
        self.weights = w
    
    # return weighted difference between a platform and a voter's preferences
    def weighted_distance(self, platform):
        d = self.prefs - platform
        return np.sqrt((self.weights*d*d).sum())

    def decision(self, platforms):
        # calculate difference between self and each politician's platform
        evaluate = np.vectorize(self.weighted_distance)
        # in event of a tie, voter will vote for the politician with a lower id (i.e. the one who's platform was passed first in platforms)
        return np.argmin(evaluate(platforms))


# return a voter with uniform randomized weights (uniform [0,1)), tolerance (Normal [0,1) aroung tol_mean), and preferences (Normal [-1,1) around means[i]).
def normal_randomize_voter(P, tol_mean, means, weights_gen=np.random.default_rng()):
    weights = weights_gen.random(P)
    temp_prefs = []
    tolerance = scipy.stats.truncnorm(0, 1, loc=tol_mean)
    for i in range(P):
        # append truncated normal RV between [-1,1) with theproper mean as policy pref.
        temp_prefs.append(scipy.stats.truncnorm(-1, 1,loc=means[i]))
    return Voter(temp_prefs, tolerance, weights)

# gym wrapper for the election environment
class ElectoralCollege(gym.env):
    def __init__(self, num_agents, candidate1_policy, candidate2_policy, state_vals_list, P, pol_means):
        # number of policy issues
        self.P = P
        # number of agents
        self.num_agents = num_agents
        # mean from which voters are to be distributed
        self.policy_means = pol_means
        # list of states
        self.districts = []
        self.candidate_policies = np.array([candidate1_policy, candidate2_policy])
        for i in state_vals_list:
            voters_temp = []
            for j in range(i[2]):
                voters_temp.append(normal_randomize_voter(P=self.P, means=self.policy_means))
            self.districts.append(temp = State(i[0], i[1], voters_temp))

    # actions currently must be passed as [index, amount] pairs which changes policy index by amount
    def step(self, action_list):
        # change policy
        for i in range(len(action_list)):
            self.candidate_policies[i][action_list[i[0]]] += action_list[i[1]]
        reward = 0
        ecvs = []
        pop_pct = []
        #for i in self.districts:

