import gym
import numpy as np
import scipy
import election_env
import ppo_algo as alg
import US_election as data
import torch
import matplotlib.pyplot as plt
# sets up an election between our learner and a static dummy opponent using MVT

P = 2
# Yeah yeah this is lazy feel free to change
pol_means = [3,7]
# learner's policy starts out random, the learner is candidate1
candidate1_policy = np.random.default_rng().random(P) * 10
# candidate2 is another learner
candidate2_policy = np.random.default_rng().random(P) * 10
state_vals_list = data.state_vals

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

# TODO: make sure the code below works

def train_normal():
    env = environment
    state_dim = env.P + 54
    action_dim = env.P
    # init MAPPO agents
    mappo = alg.MAPPO(state_dim, action_dim, num_agents=2, lr=0.002, gamma=0.99, eps_clip=0.2, K_epochs=4)
    # only using one memory instance since candidate2 is static
    memories = [alg.Memory() for _ in range(2)]

    # TODO: update to desired numbers
    max_episodes = 30
    popular_votes_history = np.zeros((2, max_episodes))
    ec_votes_history = np.zeros((2, max_episodes))
    C1policy_history = []
    C2policy_history = []
    reward_history = np.zeros((2, max_episodes))
    print("Starting training...")
    for episode in range(max_episodes):
        # reset environment at start of each episode
        states = env.reset([candidate1_policy, candidate2_policy])[0]

        # conduct policy for up to max number of episodes
        for timestep in range(env.T):
            # select an action
            actions, logprobs = mappo.select_actions(states)

            # both agents make continuous changes
            actions_list = [actions[0], actions[1]]

            # execute action in the environment
            next_states, rewards, done, _, _ = env.step(actions_list)

            for i in range(2):
                # store transition in memory
                memories[i].states.append(torch.from_numpy(states[i]).float())
                memories[i].actions.append(torch.from_numpy(actions[i]).float())
                memories[i].logprobs.append(torch.tensor(logprobs[i]).float())
                memories[i].rewards.append(rewards[i])
                memories[i].is_terminals.append(done)

                reward_history[i][episode] += rewards[i]

            # move to next state
            states = next_states

            # end episode if terminal
            if done:
                break
        
        mappo.update(memories)
        for memory in memories:
            memory.clear_memory()

        observations, _ = env._get_obs_rewards()
        C1policy_history.append(observations[0][51:51+P])
        C2policy_history.append(observations[0][51:51+P])
        popular_votes_history[0, episode] = observations[0][-2]
        popular_votes_history[1, episode] = observations[1][-2]
        ec_votes_history[0, episode] = observations[0][-2]
        ec_votes_history[1, episode] = observations[1][-2]


        print(env.candidate_policies)

    return popular_votes_history, C1policy_history, C2policy_history, ec_votes_history, reward_history

def plot_election_results(popular_votes, ec_votes):
    fig, ax = plt.subplots(figsize=(10, 12))
    ec_votes /= 538
    episodes = range(popular_votes.shape[1])

    ax.plot(episodes, popular_votes[0, :], label='MAPPO agent 1 popular vote percent')
    ax.plot(episodes, popular_votes[1, :], label='MAPPO agent 2 popular vote percent')

    ax.plot(episodes, ec_votes[0, :], label='MAPPO agent 1 electoral college percent')
    ax.plot(episodes, ec_votes[1, :], label='MAPPO agent 2 electoral college percent')

    ax.set_xlabel('Episode')
    ax.set_ylabel('Popular Vote Percentage')
    ax.set_title('Popular Vote and Electoral College Percentage over Episodes (Normal Multiplayer)')

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()

# mostly just for explaining why the learner sucks
def plot_cumulative_rewards(rewards):
    fig, ax = plt.subplots(figsize=(10, 12))
    episodes = range(len(rewards[0]))
    ax.plot(episodes, rewards[0], label = "MAPPO agent 1 reward")
    ax.plot(episodes, rewards[1], label = "MAPPO agent 2 reward")

    ax.set_xlabel('Episode')
    ax.set_ylabel('Cumulative reward Position')
    ax.set_title('Cumulative reward over Episodes')

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()


def plot_policy_evolution(policy_history, num_policies, cand_name):
    fig, ax = plt.subplots(figsize=(10, 12))
    episodes = range(len(policy_history))
    for i in range(num_policies):
        policy_vals = [episode[i] for episode in policy_history]
        ax.plot(episodes, policy_vals, label=f'Policy {i+1}')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Policy Position')
    ax.set_title(f'Policy Evolution over Episodes for {cand_name} (Normal Multiplayer)')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()

def plot_performance_consistency(popular_votes_runs):
    if len(popular_votes_runs) == 0:
        return
    num_runs = len(popular_votes_runs)
    num_episodes = popular_votes_runs[0].shape[1]

    fig, ax = plt.subplots(figsize=(10, 12))
    for run in range(num_runs):
        ax.plot(range(num_episodes), popular_votes_runs[run][0], alpha=0.3, color='green')
    mean_line = np.mean([run[0] for run in popular_votes_runs], axis=0)
    std_dev = np.std([run[0] for run in popular_votes_runs], axis=0)
    ax.plot(range(num_episodes), mean_line, color='green', label='Candidate 1 Mean')
    ax.fill_between(range(num_episodes),
                    mean_line - std_dev,
                    mean_line + std_dev,
                    alpha=0.2, color='green')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Popular Vote Share (%)')
    ax.set_title('Popular Vote Share Consistency Across Runs (Normal Multiplayer)')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()

# Run the training and plotting
if __name__ == "__main__":
    popular_votes, C1policy_hist, C2policy_hist, ec_votes, reward_hist= train_normal()

    print("Plotting results now...")
    plot_cumulative_rewards(reward_hist)
    plot_election_results(popular_votes, ec_votes)
    plot_policy_evolution(C1policy_hist, P, "MAPPO agent 1")
    plot_policy_evolution(C2policy_hist, P, "MAPPO agent 2")

    # Example of running multiple times and checking consistency
    num_runs = 2
    popular_votes_runs = []
    for _ in range(num_runs):
        pv, _ = train_normal()
        popular_votes_runs.append(pv)

    plot_performance_consistency(popular_votes_runs)
    print("All done!")