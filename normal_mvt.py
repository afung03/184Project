import gym
import numpy as np
import scipy
import election_env as env
import ppo_algo as alg
import US_election as data

# sets up an election between our learner and a static dummy opponent using MVT

P = 5
# Yeah yeah this is lazy feel free to change
pol_means = [1,3,5,7,9]
# learner's policy starts out random, the learner is candidate1
candidate1_policy = np.random.default_rng().random(P) * 10
# candidate2 is the static MVT dummy
candidate2_policy = np.array(pol_means)
state_vals_list = data.state_vals

# initial params I just made up, feel free to change

T = 1000
ecvw = 1
popw = .1

environment = env.normal_2cand_env(candidate1_policy, candidate2_policy, state_vals_list, P, pol_means, T, ecvw, popw)

# TODO: add code which trains and then tests the learner on this environment, possibly adding a graph of the history