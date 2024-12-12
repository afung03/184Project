import gym
import numpy as np
import scipy
import election_env
import ppo_algo as alg
import US_election as data
import torch

# sets up an election between our learner and a static dummy opponent using MVT

P = 5
# Yeah yeah this is lazy feel free to change
pol_means = [1,3,5,7,9]
# learner's policy starts out random, the learner is candidate1
candidate1_policy = np.random.default_rng().random(P) * 10
# candidate2 is another learner
candidate2_policy = np.random.default_rng().random(P) * 10
state_vals_list = data.state_vals

# initial params I just made up, feel free to change
tol_mean = 50
T = 1000
ecvw = 1
popw = .1

environment = election_env.ElectoralCollege(
    num_agents=2,
    voter_gen_func=election_env.normal_randomize_voter,
    candidate1_policy=candidate1_policy,
    candidate2_policy=candidate2_policy,
    state_vals_list=state_vals_list,
    P=P,
    pol_means=pol_means,
    tol_mean=tol_mean,
    T=T,
    ecvw=ecvw,
    popw=popw
)

# TODO: make sure the code below works

def train_normal():
    env = environment
    state_dim = env.P + 53
    action_dim = env.P
    # init MAPPO agents
    mappo = alg.MAPPO(state_dim, action_dim, num_agents=2, lr=0.002, gamma=0.99, eps_clip=0.2, K_epochs=4)
    # only using one memory instance since candidate2 is static
    memories = [alg.Memory() for _ in range(2)]

    # TODO: update to desired numbers
    max_episodes = 1000

    # train for up to max number of episodes
    for episode in range(max_episodes):
        # reset environment at start of each episode
        states = env.reset([candidate1_policy, candidate2_policy])[0]

        # conduct policy for up to max number of episodes
        for timestep in range(env.T):
            # select an action
            actions, logprobs = mappo.select_actions(states)

            # I'm assuming actions returned a Torch tensor here...
            a0 = int(actions[0])
            policy_idx0 = a0 // 2
            direction0 = 0.1 if a0 % 2 == 0 else -0.1

            a1 = int(actions[1])
            policy_idx1 = a1 // 2
            direction1 = 0.1 if a1 % 2 == 0 else -0.1

            actions_list = [[policy_idx0, direction0],
                            [policy_idx1, direction1]]

            # execute action in the environment
            next_states, rewards, done, _ = env.step(actions_list)

            for i in range(2):
                # store transition in memory
                memories[i].states.append(states[i])
                memories[i].actions.append(torch.tensor([actions[i]]))
                memories[i].logprobs.append(logprobs[i])
                memories[i].rewards.append(rewards[i])
                memories[i].is_terminals.append(done)

            # move to next state
            states = next_states

            # end episode if terminal
            if done:
                break
        
        # update policy after episode and clear memory for next episode
        mappo.update(memories)
        
        for memory in memories:
            memory.clear_memory()