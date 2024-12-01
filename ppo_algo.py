import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

import election_env


# implement actor (policy-based method) and critic (value-based method) framework
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()

        # actor network - map states to action probabilities
        self.actor = nn.Sequential(
            # input layer
            nn.Linear(state_dim, 64),
            # activation function
            nn.ReLU(),
            # hidden layer
            nn.Linear(64, 64),
            # activation function
            nn.ReLU(),
            # output layer
            nn.Linear(64, action_dim),
            # get probs using Softmax
            nn.Softmax(dim=-1)
        )

        # critic network - map states to state values
        self.critic = nn.Sequential(
            # input layer
            nn.Linear(state_dim, 64),
            # activation function
            nn.ReLU(),
            # hidden layer
            nn.Linear(64, 64),
            # activation function
            nn.ReLU(),
            # output layer (gives single value)
            nn.Linear(64, 1),
        )
    
    # complete forward pass through actor and critic networks
    def forward(self, state):
        action_probs = self.actor(state)
        state_value = self.critic(state)
        
        return action_probs, state_value
    

class PPO:
    def __init__(self, state_dim, action_dim, lr, gamma, eps_clip, K_epochs):
        # learning rate
        self.lr = lr
        # discount factor, gamma
        self.gamma = gamma
        # clipping param for PPO
        self.eps_clip = eps_clip
        # number of epochs to update policy
        self.K_epochs = K_epochs

        # init current policy network
        self.policy = ActorCritic(state_dim, action_dim)

        # init optimizer for policy network
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # init old policy network (to compute importance sampling ratio)
        self.policy_old = ActorCritic(state_dim, action_dim)
        # copy current policy params to old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

    # select action based on state
    def select_action(self, state):
        # disable gradient calculation
        with torch.no_grad():
            # convert state to tensor
            state = torch.FloatTensor(state)

            # get action probs from old policy
            action_probs, _ = self.policy_old(state)

            # create categorical distribution and sample action from dist
            dist = Categorical(action_probs)
            action = dist.sample()

            # compute log probability of action
            action_logprob = dist.log_prob(action)

        return action.item(), action_logprob.item()
    
    # update policy
    def update(self, memory):
        # Monte Carlo estimate of rewards
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            # reset discounted reward at episode end
            if is_terminal:
                discounted_reward = 0

            # compute discounted reward and insert at beginning of list
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # normalize rewards
        rewards = torch.tensor(rewards, dtype = torch.float32)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        # convert list to tensor
        old_states = torch.tensor(memory.states, dtype=torch.float32)
        old_actions = torch.tensor(memory.actions, dtype=torch.float32)
        old_logprobs = torch.tensor(memory.logprobs, dtype=torch.float32)

        # optimize policy for K epochs
        for _ in range(self.K_epochs):
            # evaluate old actions and values
            action_probs, state_values = self.policy(old_states)
            dist = Categorical(action_probs)
            action_logprobs = dist.log_prob(old_actions)
            dist_entropy = dist.entropy()

            # find ratio (pi_theta / pi_theta_old)
            ratios = torch.exp(action_logprobs - old_logprobs.detach())

            # find surrogate loss
            advantages = rewards - state_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # calculate total loss (minimizing, so negate policy loss)
            loss = 0.5*nn.MSELoss()(state_values, rewards) - torch.min(surr1, surr2) - 0.01*dist_entropy

            # take gradient step
            # clear prev gradient
            self.optimizer.zero_grad()
            # compute gradients
            loss.mean().backward()
            # update network params
            self.optimizer.step()

        # copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())


# memory class for storing trajectories
class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

    def clear_memory(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]


# training loop
def train():
    # init environment
    # TODO: update with proper params
    env = ElectoralCollege()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # init PPO agent
    ppo = PPO(state_dim, action_dim, lr=0.002, gamma=0.99, eps_clip=0.2, K_epochs=4)
    memory = Memory()

    # TODO: update to desired numbers
    max_episodes = 1000
    max_timesteps = 100

    # train for up to max number of episodes
    for episode in range(max_episodes):
        # reset environment at start of each episode
        state = env.reset()

        # conduct policy for up to max number of episodes
        for timestep in range(max_timesteps):
            # select an action
            action, logprob = ppo.select_action(state)

            # execute action in the environment
            next_state, reward, done, _ = env.step(action)

            # store transition in memory
            memory.states.append(state)
            memory.actions.append(action)
            memory.logprobs.append(logprob)
            memory.rewards.append(reward)
            memory.is_terminals.append(done)

            # move to next state
            state = next_state

            # end episode if terminal
            if done:
                break
        
        # update policy after episode and clear memory for next episode
        ppo.update(memory)
        memory.clear_memory()