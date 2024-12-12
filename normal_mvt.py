import gym
import numpy as np
import scipy
import election_env
import ppo_algo as alg
import US_election as data
import matplotlib.pyplot as plt
import torch

# sets up an election between our learner and a static dummy opponent using MVT

P = 5
# Yeah yeah this is lazy feel free to change
pol_means = [1.,3.,5.,7.,9.]
# learner's policy starts out random, the learner is candidate1
candidate1_policy = np.random.default_rng().random(P) * 10
# candidate2 is the static MVT dummy
candidate2_policy = np.array(pol_means)
state_vals_list = data.lower_voter_state_vals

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
    memories = alg.Memory()

    # TODO: update to desired numbers
    max_episodes = 1000

    # init tracking vars to use in visualization
    popular_votes_history = np.zeros((2, max_episodes))
    policy_history = []

    # train for up to max number of episodes
    for episode in range(max_episodes):
        # reset environment at start of each episode
        states = env.reset([candidate1_policy, candidate2_policy])[0]

        # conduct policy for up to max number of episodes
        for timestep in range(env.T):
            # select an action, cutting off candidate2 since they ar static
            actions, logprobs = mappo.select_actions([states[0]])

            # I'm assuming actions returned a Torch tensor here...

            actions_list = [np.array(actions), np.zeros(env.P)]
            '''
            a = int(actions[0])
            policy_idx = a // 2
            direction = 0.1 if a % 2 == 0 else -0.1
            actions_list = [[policy_idx, direction], [0,0]]  # second agent static
>>>>>>> 466184b1c27a0a18be3591b2612d790e0a43e6e3
            '''

            # execute action in the environment
            next_states, rewards, done, _, _ = env.step(actions_list)

            memories.states.append(states[0])
            memories.actions.append(torch.tensor([actions[0]]))
            memories.logprobs.append(logprobs[0])
            memories.rewards.append(rewards[0])
            memories.is_terminals.append(done)

            # move to next state
            states = next_states

            # end episode if terminal
            if done:
                break
        
        # get observations for each episode
        observations, _ = env._get_obs_rewards()

        # track policy history, popular vote percentages
        policy_history.append(observations[0][0:P])
        popular_votes_history[0][episode] = observations[0][-2]
        popular_votes_history[1][episode] = observations[1][-2]

        # update policy after episode and clear memory for next episode
        mappo.update(memories)
        
        for memory in memories:
            memory.clear_memory()

    return popular_votes_history, policy_history


# visualization functions:

# electoral college and popular vote percentages
def plot_election_results(popular_votes):
    fig, ax = plt.subplots(figsize=(10, 12))

    episodes = len(popular_votes)

    # plot popular vote percentages
    ax.plot(episodes, popular_votes[:, 0], label='MAPPO Agent')
    ax.plot(episodes, popular_votes[:, 1], label='MVT Agent')

    ax.set_xlabel('Episode')
    ax.set_ylabel('Popular Vote Percentage')
    ax.set_title('Popular Vote Percentage over Episodes')

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()

# policy platform evolution over time
def plot_policy_evolution(policy_history, num_policies):
    fig, ax = plt.subplots(figsize=(10, 12))
    
    episodes = range(len(policy_history))

    for i in range(num_policies):
        policy_vals = [episode[i] for episode in policy_history]
        ax.plot(episodes, policy_vals, label=f'Policy {i+1}')

    ax.set_xlabel('Episode')
    ax.set_ylabel('Policy Position')
    ax.set_title('Policy Evolution over Episodes')

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()

# performance consistency
def plot_performance_consistency(ec_votes_runs, popular_votes_runs):
    num_runs = len(ec_votes_runs)
    num_episodes = len(ec_votes_runs[0])

    fig, ax = plt.subplots(figsize=(10, 12))

    # plot popular vote percentage consistency
    for run in range(num_runs):
        ax.plot(range(num_episodes), popular_votes_runs[run][:, 0], alpha=0.3, color='green')
    
    ax.plot(range(num_episodes), np.mean(popular_votes_runs, axis=0)[:, 0], color='green', label='MAPPO Agent')
    ax.fill_between(range(num_episodes), 
                     np.mean(popular_votes_runs, axis=0)[:, 0] - np.std(popular_votes_runs, axis=0)[:, 0],
                     np.mean(popular_votes_runs, axis=0)[:, 0] + np.std(popular_votes_runs, axis=0)[:, 0],
                     alpha=0.2, color='green')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Popular Vote Share (%)')
    ax.set_title('Popular Vote Share Consistency Across Runs')
    
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()

# single training run and plot
popular_votes, policy_hist = train_normal()

plot_election_results(popular_votes)

plot_policy_evolution(policy_hist, P)

# train over several runs and plot
num_runs = 5
ec_votes_runs = []
popular_votes_runs = []

for _ in range(num_runs):
    popular_votes, _ = train_normal()
    
    popular_votes_runs.append(popular_votes)

plot_performance_consistency(ec_votes_runs, popular_votes_runs)