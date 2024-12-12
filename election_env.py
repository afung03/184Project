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
        return np.sum(np.sqrt((self.weights*d*d)))

    def decision(self, platforms):
        # calculate difference between self and each politician's platform
        evaluate = np.vectorize(self.weighted_distance)
        # in event of a tie, voter will vote for the politician with a lower id (i.e. the one who's platform was passed first in platforms)
        evals = evaluate(platforms)
        vote = np.argmin(evals)
        # if lowest deviance within tolerance, vote for that candidate
        if (evals[vote] < self.tol):
            return vote
        # refuses too vote if no platform within tolerance
        else:
            return -1

# gym wrapper for the election environment
class ElectoralCollege(gym.env):
    # voter_gen_func takes P, mean for tolerance, and means for policies and outputs a voter instance
    def __init__(self, num_agents, voter_gen_func, candidate1_policy, candidate2_policy, state_vals_list, P, pol_means, tol_mean, T, ecvw=1, popw=0):
        # weight for EC vote count in reward function
        self.ecvw = ecvw
        # weight for popular vote in reward function
        self.popw = popw
        # number of policy issues
        self.P = P
        # number of agents
        self.num_agents = num_agents
        # mean from which voters are to be distributed
        self.policy_means = pol_means
        # mean from which voter tolerances are drawn
        self.tol_mean = tol_mean
        # list of states
        self.districts = []
        # Time step
        self.t = 0
        # time horizon
        self.T = T
        # store candidate policies
        self.candidate_policies = np.array([candidate1_policy, candidate2_policy])
        # number of voters
        self.V = 0
        # save function for voter generation
        self.gen_v = voter_gen_func
        # construct ec map
        for i in state_vals_list:
            voters_temp = []
            # increase total num. voters
            self.V += i[2]
            # initialize voters in the state
            for j in range(i[2]):
                voters_temp.append(self.gen_v(P=self.P, tol_mean=self.tol_mean, means=self.policy_means))
            self.districts.append(temp = State(i[0], i[1], voters_temp))

    def agent_reward(self, ecvs, pop_pct):
        return self.ecvw * ecvs + self.popw * pop_pct


    def _get_obs_rewards(self):
        # number of electoral college votes gotten
        ecvs = np.zeros(self.num_agents)
        # percent of popular vote
        pop_pct = np.zeros(self.num_agents)
        # running list of votes per state (alphabetical order by state)
        stat_pct = np.zeros((51,3))
        # total pop vote
        pop_tot = 0
        # iterate over districts, adding up ecvs and pop. vote
        dist_counter = 0
        for i in self.districts:
            # track candidate votes in state
            cand_votes = np.zeros(self.num_agents)
            # track total votes in state
            state_vote = 0
            # iterate over voters in state
            for j in i.voters:
                # voter decision
                vote = j.decision(self.candidate_policies)
                # if voter decided to vote (vote != -1)
                if (vote >= 0):
                    # track vote for state and popular
                    cand_votes[vote] += 1
                    pop_pct[vote] += 1
                    # track total for pop vote and state vote
                    pop_tot += 1
                    state_vote += 1
            # record state winner EC votes
            ecvs[np.argmax(cand_votes)] += i.ecvs
            # record state poll
            stat_pct[dist_counter] = cand_votes/state_vote
            dist_counter += 1

        pop_pct = pop_pct / pop_tot

        # each element of observations conatains: policy platform (P indices), state polls (51 indices), 
        # national poll (1 index), time step (1 index) (in this order)
        observations = []

        rewards = np.zeros(self.num_agents)

        for i in range(self.num_agents):
            rewards[i] = self.agent_reward(ecvs[i], pop_pct[i])
            ob = np.zeros(self.P + 53)
            ob[0:self.P] = self.candidate_policies[i]
            ob[self.P:self.P + 51] = np.flatten(stat_pct[:,i])
            ob[-2] = pop_pct[i]
            ob[-1] = self.t
            observations.append(ob)

        return observations, rewards
        


    # actions currently must be passed as [index, amount] pairs which changes policy index by amount
    def step(self, action_list):
        # change policies
        for i in range(self.num_agents):
            self.candidate_policies[i][action_list[i[0]]] += action_list[i[1]]
        # increment time step
        self.t += 1
        # check if election day
        terminated = self.T == self.t
        # get new state
        observations, rewards = self._get_obs_rewards()
        # info is not used right now
        info = 0

        return observations, rewards, terminated, False, info
    
    # when resetting, you need to pass in the starting policies for each candidate in a list
    def reset(self, init_policies):
        self.t = 0
        self.candidate_policies = init_policies
        obs0, r = self._get_obs_rewards()
        # info is not used right now
        info = 0
        return obs0, info



# return a voter with uniform randomized weights (uniform [0,1)), tolerance (Normal [0,1) aroung tol_mean), and preferences (Normal [0,10) around means[i]).
def normal_randomize_voter(P, tol_mean, means):
    weights = np.random.default_rng().random(P)
    # make weights sum to 1
    weights = weights / np.sum(weights)
    temp_prefs = []
    # the max weighted distance a politician can be from a voter is 100
    tolerance = scipy.stats.truncnorm(0, 100, loc=tol_mean)
    for i in range(P):
        # append truncated normal RV between [0,10) with the proper mean as policy pref.
        temp_prefs.append(scipy.stats.truncnorm(0, 10, loc=means[i]))
    return Voter(temp_prefs, tolerance, weights)

# single issue: returns a voter with weights overwhelmingly favoring one policy over others, but whos means are normally distributed
def single_issue_voter(P, tol_mean, means):
    # pick an issue uniform at random to care about more than the others
    issue = np.random.randint(0,P)
    weights = np.random.default_rng().random(P)
    # the voter cares about their most important issue AT LEAST as much as all others combined (this might be too large)
    weights[issue] = P - 1
    # force weights to sum to 1
    weights = weights / np.sum(weights)
    temp_prefs = []
    tolerance = scipy.stats.truncnorm(0, 100, loc=tol_mean)
    for i in range(P):
        # append truncated normal RV between [0,10) with the proper mean as policy pref.
        temp_prefs.append(scipy.stats.truncnorm(0, 10, loc=means[i]))
    return Voter(temp_prefs, tolerance, weights)

# polarized voter: voters are 50/50 split on being polarized to one side or another on each issue. Assumes means are small.
def polarized_voter(P, tol_mean, means):
    weights = np.random.default_rng().random(P)
    # make weights sum to 1
    weights = weights / np.sum(weights)
    temp_prefs = []
    tolerance = scipy.stats.truncnorm(0, 100, loc=tol_mean)

    # pick a side to be on for EVERY issue.
    side = np.random.randint(0,2)
    for i in range(P):
        # append truncated normal RV between [0,10) with the proper mean as policy pref.
        location = means[i]
        if side == 1:
            location = 10 - means[i]
        temp_prefs.append(scipy.stats.truncnorm(0, 10, loc=location))
    return Voter(temp_prefs, tolerance, weights)

    

# 2 candidate environment where voters have normal preferences with uniformly distributed weights
normal_2cand_env = ElectoralCollege(num_agents = 2, voter_gen_func = normal_randomize_voter)

# 2 candidate environment where voters disproportionately favor one issue (not all favor the same issue)
single_issue_2cand_env = ElectoralCollege(num_agents = 2, voter_gen_func = single_issue_voter)

# 2 candidate environment where voters are polarized the same way on every issue (close to 0 or close to 10 on all policies)
polarized_2cand_env = ElectoralCollege(num_agents = 2, voter_gen_func = polarized_voter)