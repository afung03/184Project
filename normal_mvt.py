import gym
import numpy as np
import scipy
import election_env
import ppo_algo as alg
import US_election as data
import matplotlib.pyplot as plt
import torch


# sets up an election between our learner and a static dummy opponent using MVT
'''
P = 5
# Yeah yeah this is lazy feel free to change
pol_means = [1.,3.,5.,7.,9.]
# learner's policy starts out random, the learner is candidate1
candidate1_policy = np.array([10.,10.,10.,10.,10.]) #np.random.default_rng().random(P) * 10
# candidate2 is the static MVT dummy
candidate2_policy = np.array(pol_means)
'''



P = 2
pol_means = [3.,7.]
candidate1_policy = np.random.default_rng().random(P) * 10
candidate2_policy = np.array(pol_means)

state_vals_list = data.lower_voter_state_vals

# initial params I just made up, feel free to change
tol_mean = 50
T = 100
ecvw = 1
popw = 1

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

state_dim = P + 54
action_dim = P
max_episodes = 30

# TODO: make sure the code below works

def train_normal():
    env = environment
    # init MAPPO agents
    mappo = alg.MAPPO(state_dim, action_dim, num_agents=1, lr=0.002, gamma=0.99, eps_clip=0.2, K_epochs=4)
    # only using one memory instance since candidate2 is static
    memories = [alg.Memory()]
    popular_votes_history = np.zeros((2, max_episodes))
    ec_votes_history = np.zeros((2, max_episodes))
    policy_history = []
    reward_history = np.zeros(max_episodes)
    #print("Starting training...")
    for episode in range(max_episodes):
        # reset environment at start of each episode
        states = env.reset([candidate1_policy, candidate2_policy])[0]

        # conduct policy for up to max number of episodes
        #print("begin simulation")
        for timestep in range(env.T):
            # select an action, cutting off candidate2 since they are static
            actions, logprobs = mappo.select_actions([states[0]])

            # second agent is static
            actions_list = [np.array(actions), np.zeros(env.P)]

            # step appears to be taking a LONG time

            # execute action in the environment
            next_states, rewards, done, _, _ = env.step(actions_list)
            # env returns 2 states but we only need the first one
            memories[0].states.append(torch.from_numpy(states[0]).float())
            memories[0].actions.append(torch.from_numpy(actions[0]).float())
            memories[0].logprobs.append(torch.tensor(logprobs).float())
            memories[0].rewards.append(rewards[0])
            memories[0].is_terminals.append(done)

            reward_history[episode] += rewards[0]

            # move to next state
            states = next_states

            # end episode if terminal
            if done:
                break

        #("begin get obs step")
        
        # get observations for each episode
        observations, _ = env._get_obs_rewards()

        # track policy history, popular vote percentages
        policy_history.append(observations[0][51:51+P])
        popular_votes_history[0, episode] = observations[0][-3]
        popular_votes_history[1, episode] = observations[1][-3]
        ec_votes_history[0, episode] = observations[0][-2]
        ec_votes_history[1, episode] = observations[1][-2]
        #print("begin update step")
        # update policy after episode and clear memory for next episode
        mappo.update(memories)
        #print("begin clear memories step")
        for memory in memories:
            memory.clear_memory()
        print(env.candidate_policies)


    #print("Training complete!")
    return popular_votes_history, policy_history, ec_votes_history, reward_history, env, mappo


def test_normal(agent, iters, env):
    wins = np.zeros(env.num_agents)
    pv_wins = np.zeros(env.num_agents)
    popular_votes_count = np.zeros(iters)
    ec_votes_count = np.zeros(iters)
    policy_history = []
    reward_history = np.zeros(max_episodes)
    for i in range(iters):
        states = env.reset([candidate1_policy, candidate2_policy])[0]

        for timestep in range(env.T):
            # select an action, cutting off candidate2 since they are static
            actions, logprobs = agent.select_actions([states[0]])

            # second agent is static
            actions_list = [np.array(actions), np.zeros(env.P)]

            # step appears to be taking a LONG time

            # execute action in the environment
            next_states, rewards, done, _, _ = env.step(actions_list)
            # env returns 2 states but we only need the first one

            # move to next state
            states = next_states

            # end episode if terminal
            if done:
                break

            observations, _ = env._get_obs_rewards()
            policy_history.append(observations[0][51:51+P])
            popular_votes_count[0] = observations[0][-3]
            popular_votes_count[1] = observations[1][-3]
            ec_votes_count[0] = observations[0][-2]
            ec_votes_count[1] = observations[1][-2]

        wins[np.argmax([ec_votes_count])] += 1
        pv_wins[np.argmax([popular_votes_count])] += 1
    return wins, pv_wins

# visualization functions:

# electoral college and popular vote percentages
def plot_election_results(popular_votes, ec_votes):
    fig, ax = plt.subplots(figsize=(10, 12))

    ec_votes /= 538

    # popular_votes shape: (2, max_episodes)
    episodes = range(popular_votes.shape[1])
    # The agent is candidate 1: popular_votes[0,:]
    # The MVT opponent: popular_votes[1,:]
    ax.plot(episodes, popular_votes[0, :], label='MAPPO Agent popular vote percent')
    ax.plot(episodes, popular_votes[1, :], label='MVT Agent popular vote percent')

    ax.plot(episodes, ec_votes[0, :], label='MAPPO Agent ec vote percent')
    ax.plot(episodes, ec_votes[1, :], label='MVT Agent ec vote percent')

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

# mostly just for explaining why the learner sucks
def plot_cumulative_rewards(rewards):
    fig, ax = plt.subplots(figsize=(10, 12))
    episodes = range(len(rewards))
    ax.plot(episodes, rewards, label = "MAPPO agent reward")

    ax.set_xlabel('Episode')
    ax.set_ylabel('Cumulative reward Position')
    ax.set_title('Cumulative reward over Episodes')

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()

# performance consistency
def plot_performance_consistency(popular_votes_runs):
    # Check if we have runs
    if len(popular_votes_runs) == 0:
        print("No data to plot.")
        return

    num_runs = len(popular_votes_runs)
    # Each element in popular_votes_runs is (2, num_episodes)
    num_episodes = popular_votes_runs[0].shape[1]

    fig, ax = plt.subplots(figsize=(10, 12))

    # Plot candidate 1 results from each run
    for pvr in popular_votes_runs:
        ax.plot(range(num_episodes), pvr[0], alpha=0.3, color='green')

    mean_line = np.mean([pvr[0] for pvr in popular_votes_runs], axis=0)
    std_dev = np.std([pvr[0] for pvr in popular_votes_runs], axis=0)

    ax.plot(range(num_episodes), mean_line, color='green', label='MAPPO Agent Mean')
    ax.fill_between(range(num_episodes),
                    mean_line - std_dev,
                    mean_line + std_dev,
                    alpha=0.2, color='green')

    ax.set_xlabel('Episode')
    ax.set_ylabel('Popular Vote Share (%)')
    ax.set_title('Popular Vote Share Consistency Across Runs')
    
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()

# Run the training and plotting
if __name__ == "__main__":
    print("begin training...")
    popular_votes, policy_hist, ec_votes , reward_hist, env, agent= train_normal()
    '''
    iters = 10
    print("beginning test...")
    wins, pv_wins = test_normal(agent, iters, env)
    print(f"In {iters} elections, the agent won the electoral college {wins[0]} times, and it won the popular vote {pv_wins[0]} times.")
    '''
    print("Plotting results now...")
    plot_cumulative_rewards(reward_hist)
    plot_election_results(popular_votes, ec_votes)
    plot_policy_evolution(policy_hist, P)

    # Example of running multiple times and checking consistency
    num_runs = 2
    popular_votes_runs = []
    for _ in range(num_runs):
        pv, _ = train_normal()
        popular_votes_runs.append(pv)

    plot_performance_consistency(popular_votes_runs)
    print("All done!")
