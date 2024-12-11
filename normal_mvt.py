import gym
import numpy as np
import scipy
import election_env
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

environment = election_env.normal_2cand_env(candidate1_policy, candidate2_policy, state_vals_list, P, pol_means, T, ecvw, popw)

# TODO: add code which trains and then tests the learner on this environment, possibly adding a graph of the history
# the training loop may have to include moves for the static learner, for whom the action will always be np.zeros(P)

def train_normal():
    env = environment
    state_dim = env.P + 53
    action_dim = env.P
    # init MAPPO agents
    mappo = alg.MAPPO(state_dim, action_dim, num_agents=2, lr=0.002, gamma=0.99, eps_clip=0.2, K_epochs=4)
    # only using one memory instance since candidate2 is static
    memories = alg.Memory()

    # TODO: update to desired numbers
    max_episodes = 1000

    # train for up to max number of episodes
    for episode in range(max_episodes):
        # reset environment at start of each episode
        states = env.reset([candidate1_policy, candidate2_policy])[0][0]

        # conduct policy for up to max number of episodes
        for timestep in range(env.T):
            # select an action
            actions, logprobs = mappo.select_actions(states)

            # I'm assuming actions returned a Torch tensor here...
            actions_list = [actions.numpy, np.zeros(env.P)]

            # execute action in the environment
            next_states, rewards, done, _ = env.step(actions_list)

            memories.states.append(states[0])
            memories.actions.append(actions[0])
            memories.logprobs.append(logprobs[0])
            memories.rewards.append(rewards[0])
            memories.is_terminals.append(done)

            # move to next state
            states = next_states

            # end episode if terminal
            if done:
                break
        
        # update policy after episode and clear memory for next episode
        mappo.update(memories)
        
        for memory in memories:
            memory.clear_memory()