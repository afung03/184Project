import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

import election_env


# implement actor (policy-based method) and critic (value-based method) framework
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()

        self.state_dim = state_dim
        self.num_states = 51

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
    def parse_state(self, state):
        """parse state into consituent components"""
        state_polls = state[:self.num_states]
        num_policies = len(state) - self.num_states - 1
        policy_positions = state[self.num_states:self.num_states + num_policies]
        time_step = state[-1]
        return state_polls, policy_positions, time_step
    
    # complete forward pass through actor and critic networks
    def forward(self, state):
        state_polls, policy_positions, time_step = self.parse_state(state)
        action_probs = self.actor(state)
        state_value = self.critic(state)
        
        return action_probs, state_value

# implement centralized critic for MAPPO
class CentralizedCritic(nn.Module):
    def __init__(self, state_dim, num_agents):
        super(CentralizedCritic, self).__init__()

        # init neural network used by critic, accounting for 2 agents
        self.critic = nn.Sequential(
            # input layer
            nn.Linear(state_dim, 128),
            # activation function
            nn.ReLU(),
            # hidden layer
            nn.Linear(128, 128),
            # activation function
            nn.ReLU(),
            # output layer
            nn.Linear(128, num_agents)
        )

        # complete forward pass through centralized critic
        def forward(self, states):
            return self.critic(states)
    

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

        self.electoral_votes = self._initialize_electoral_votes()
        self.state_characteristics = self._initialize_state_characteristics()

        # policy tracking
        self.policy_history = []
        self.max_policy_change = 2  # Maximum allowed change per step
        self.flip_flop_window = 5   # Number of steps to check for flip-flopping
        self.flip_flop_threshold = 3  # Maximum allowed reversal within window

    def track_policy_change(self, old_positions, new_positions):
        """track policy changes and calculate penalites"""
        # calc change magnitude
        changes = torch.abs(old_positions - new_positions)

        # record for history
        self.policy_history.append({
            'positions': new_positions.clone(),
            'changes': changes
        })

        #keep history in window
        if len(self.policy_history) > self.flip_flop_window:
            self.policy_history.pop(0)

        #calc flip flop penalty
        flip_flop_penalty = self._calc_flip_flop()

        #calc large change penalty
        change_penalty = torch.sum(torch.clamp(changes - 1, min=0))

        return flip_flop_penalty + change_penalty
    
    def _calc_flip_flop(self):
        """calculate flip flop penalty"""
        if len(self.policy_history) < 3:
            return 0.0
        
        penalty = 0.0
        for policy_idx in range(len(self.policy_history[-1]['positions'])):
            #get history of this policy position
            position_history = [entry['positions'][policy_idx] for entry in self.policy_history[-3:]]

            # check direction changes
            changes = [position_history[i+1] - position_history[i] for i in range(len(position_history) - 1)]
            if len(changes) >= 2 and changes[-1] * changes[-2] < 0:
                penalty += abs(changes[-1])
        
        return penalty

    def _initialize_state_characteristics(self):
        """initialize state voting characteristics based on history"""
        #states categorized by typical voting patterns
        characteristics = {
            'swing states': [
                2,   # Arizona
                9,   # Florida
                12,  # Georgia
                22,  # Michigan
                27,  # Nevada
                29,  # New Hampshire
                37,  # Pennsylvania
                49   # Wisconsin
            ],
            'base_threshold': 0.1,    # States consistently won by >10%
            'competitive_threshold': 0.05  # States within 5% considered competitive
        }
        return characteristics

    def _initialize_electoral_votes(self):
        """initialize electoral votes for each state"""
        electoral_votes = [9, 3, 11, 6, 54, 10, 7, 3, 3, 30, 
                         16, 4, 4, 19, 11, 6, 6, 8, 8, 4,
                         10, 11, 15, 10, 6, 10, 4, 5, 6, 4, 
                         14, 5, 28, 16, 3, 17, 7, 8, 19, 4,
                         9, 3, 11, 40, 6, 3, 13, 12, 13, 10, 3]
        return torch.tensor(electoral_votes, dtype=torch.float32)

    # select action based on state
    def select_action(self, state):
        # disable gradient calculation
        with torch.no_grad():
            # convert state to tensor
            state = torch.FloatTensor(state)

            # calculate state importance
            state_polls = state[:51]
            # convert polls to importance eg: closer races = more important
            race_closeness = 1 - torch.abs(torch.tensor(state_polls))
            base_importance = race_closeness * self.electoral_votes

            # state specific analysis
            state_adjusted_importance = self._adjust_state_importance(state_polls, base_importance)
            state_importance = state_adjusted_importance / state_adjusted_importance.sum()

            # get action probs from old policy
            action_probs, _ = self.policy_old(state)

            # weight actions on state importance
            weighted_probs = action_probs * (1 + state_importance.mean())
            weighted_probs = weighted_probs / weighted_probs.sum()

            # Get current policy positions
            _, policy_positions, _ = self.policy.parse_state(state)
        
            # Modify probabilities based on potential policy changes
            for i, prob in enumerate(weighted_probs):
                potential_change = self._get_potential_change(i, policy_positions)
                if potential_change > self.max_policy_change:
                    weighted_probs[i] *= 0.1  # Reduce probability of large changes
                
            # Normalize probabilities
            weighted_probs = weighted_probs / weighted_probs.sum()

            # create categorical distribution and sample action from dist
            dist = Categorical(weighted_probs)
            action = dist.sample()

            # compute log probability of action
            action_logprob = dist.log_prob(action)

        return action.item(), action_logprob.item()
    
    def _get_potential_change(self, action_idx, current_positions):
        """Calculate potential policy change for an action"""
        policy_idx = action_idx // 2  # Which policy would change
        direction = 1 if action_idx % 2 == 0 else -1  # Direction of change
        if action_idx == len(current_positions) * 2:  # No change action
            return 0
        return abs(direction)
    
    def _adjust_state_importance(self, polls, base_importance):
        """adjust state importance based on state characteristics"""
        importance = base_importance.clone()

        # make swing states more important
        for swing_state in self.state_characteristics['swing states']:
            if abs(polls[swing_state]) < self.state_characteristics['competitive_threshold']:
                importance[swing_state] *= 1.5 # 50% booost for competitive swing states
        
        for state_idx in range(len(polls)):
            poll_value = polls[state_idx]

            # base defense, important if a safe state is close to the threshold
            if abs(poll_value) < self.state_characteristics['base_threshold']:
                if poll_value > 0:
                    importance[state_idx] *= 1.3 # 30% boost for safe states close to the threshold

            #expanding opprotuninity, when a typical opposing state is close
            elif abs(poll_value) < self.state_characteristics['competitive_threshold']:
                importance[state_idx] *= 1.2 # 20% boost for expansion opprotuntiies

        return importance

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
        
        for i in range(len(rewards)):
            #get policy positions before and after action
            _, old_positions, _ = self.policy.parse_state(memory.states[i])
            _, new_positions, _ = self.policy.parse_state(memory.states[i+1] if i+1 < len(memory.states) else memory.states[i])
            #calc/apply policy change penalty
            change_penalty = self.track_policy_change(old_positions, new_positions)
            rewards[i] -= change_penalty

            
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


# implement MAPPO
class MAPPO:
    def __init__(self, state_dim, action_dim, num_agents, lr, gamma, eps_clip, K_epochs):
        # get number of agents (2)
        self.num_agents = num_agents
        # init current policy network for both agents
        self.policies = [ActorCritic(state_dim, action_dim) for _ in range(num_agents)]
        # init optimizers each agent's policy
        self.optimizers = [optim.Adam(policy.parameters(), lr=lr) for policy in self.policies]
        # init old policy networks (to compute importance sampling ratio)
        self.old_policies = [ActorCritic(state_dim, action_dim) for _ in range(num_agents)]
        # copy current policy params to old policy for each agent
        for i in range(num_agents):
            self.old_policies[i].load_state_dict(self.policies[i].state_dict())

        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs

        # init centralized critic + optimizer
        self.critic = CentralizedCritic(state_dim * num_agents, num_agents)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        self.electoral_votes = self._initialize_electoral_votes()
        self.state_characteristics = self._initialize_state_characteristics()

        # policy tracking
        self.policy_history = []
        self.max_policy_change = 2  # Maximum allowed change per step
        self.flip_flop_window = 5   # Number of steps to check for flip-flopping
        self.flip_flop_threshold = 3  # Maximum allowed reversal within window

    def track_policy_change(self, old_positions, new_positions):
        """track policy changes and calculate penalites"""
        # calc change magnitude
        changes = torch.abs(old_positions - new_positions)

        # record for history
        self.policy_history.append({
            'positions': new_positions.clone(),
            'changes': changes
        })

        #keep history in window
        if len(self.policy_history) > self.flip_flop_window:
            self.policy_history.pop(0)

        #calc flip flop penalty
        flip_flop_penalty = self._calc_flip_flop()

        #calc large change penalty
        change_penalty = torch.sum(torch.clamp(changes - 1, min=0))

        return flip_flop_penalty + change_penalty
    
    def _calc_flip_flop(self):
        """calculate flip flop penalty"""
        if len(self.policy_history) < 3:
            return 0.0
        
        penalty = 0.0
        for policy_idx in range(len(self.policy_history[-1]['positions'])):
            #get history of this policy position
            position_history = [entry['positions'][policy_idx] for entry in self.policy_history[-3:]]

            # check direction changes
            changes = [position_history[i+1] - position_history[i] for i in range(len(position_history) - 1)]
            if len(changes) >= 2 and changes[-1] * changes[-2] < 0:
                penalty += abs(changes[-1])
        
        return penalty

    def _initialize_state_characteristics(self):
        """initialize state voting characteristics based on history"""
        #states categorized by typical voting patterns
        characteristics = {
            'swing states': [
                2,   # Arizona
                9,   # Florida
                12,  # Georgia
                22,  # Michigan
                27,  # Nevada
                29,  # New Hampshire
                37,  # Pennsylvania
                49   # Wisconsin
            ],
            'base_threshold': 0.1,    # States consistently won by >10%
            'competitive_threshold': 0.05  # States within 5% considered competitive
        }
        return characteristics

    def _initialize_electoral_votes(self):
        """initialize electoral votes for each state"""
        electoral_votes = [9, 3, 11, 6, 54, 10, 7, 3, 3, 30, 
                         16, 4, 4, 19, 11, 6, 6, 8, 8, 4,
                         10, 11, 15, 10, 6, 10, 4, 5, 6, 4, 
                         14, 5, 28, 16, 3, 17, 7, 8, 19, 4,
                         9, 3, 11, 40, 6, 3, 13, 12, 13, 10, 3]
        return torch.tensor(electoral_votes, dtype=torch.float32)

    def select_actions(self, states):
        actions = []
        log_probs = []

        for i, state in enumerate(states):
            action, log_prob = self._select_action(state, i)

            actions.append(action)
            log_probs.append(log_probs)

        return actions, log_probs

    # select action based on state
    def _select_action(self, state, agent):
        # disable gradient calculation
        with torch.no_grad():
            # convert state to tensor
            state = torch.FloatTensor(state)

            # calculate state importance
            state_polls = state[:51]
            # convert polls to importance eg: closer races = more important
            race_closeness = 1 - torch.abs(torch.tensor(state_polls))
            base_importance = race_closeness * self.electoral_votes

            # state specific analysis
            state_adjusted_importance = self._adjust_state_importance(state_polls, base_importance)
            state_importance = state_adjusted_importance / state_adjusted_importance.sum()

            # get action probs from old policy
            action_probs, _ = self.policy_old(state)

            # weight actions on state importance
            weighted_probs = action_probs * (1 + state_importance.mean())
            weighted_probs = weighted_probs / weighted_probs.sum()

            # Get current policy positions
            _, policy_positions, _ = self.policies[agent].parse_state(state)
        
            # Modify probabilities based on potential policy changes
            for i, prob in enumerate(weighted_probs):
                potential_change = self._get_potential_change(i, policy_positions)
                if potential_change > self.max_policy_change:
                    weighted_probs[i] *= 0.1  # Reduce probability of large changes
                
            # Normalize probabilities
            weighted_probs = weighted_probs / weighted_probs.sum()

            # create categorical distribution and sample action from dist
            dist = Categorical(weighted_probs)
            action = dist.sample()

            # compute log probability of action
            action_logprob = dist.log_prob(action)

        return action.item(), action_logprob.item()
    
    def _get_potential_change(self, action_idx, current_positions):
        """Calculate potential policy change for an action"""
        policy_idx = action_idx // 2  # Which policy would change
        direction = 1 if action_idx % 2 == 0 else -1  # Direction of change
        if action_idx == len(current_positions) * 2:  # No change action
            return 0
        return abs(direction)
    
    def _adjust_state_importance(self, polls, base_importance):
        """adjust state importance based on state characteristics"""
        importance = base_importance.clone()

        # make swing states more important
        for swing_state in self.state_characteristics['swing states']:
            if abs(polls[swing_state]) < self.state_characteristics['competitive_threshold']:
                importance[swing_state] *= 1.5 # 50% booost for competitive swing states
        
        for state_idx in range(len(polls)):
            poll_value = polls[state_idx]

            # base defense, important if a safe state is close to the threshold
            if abs(poll_value) < self.state_characteristics['base_threshold']:
                if poll_value > 0:
                    importance[state_idx] *= 1.3 # 30% boost for safe states close to the threshold

            #expanding opprotuninity, when a typical opposing state is close
            elif abs(poll_value) < self.state_characteristics['competitive_threshold']:
                importance[state_idx] *= 1.2 # 20% boost for expansion opprotuntiies

        return importance
    
    # update policies for all agents
    def update(self, memories):
        for _ in range(self.K_epochs):
            for i in range(self.num_agents):
                self._update_agent(memories[i], i)

    # update policy for individual agents
    def _update_agent(self, memory, agent):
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
        
        for i in range(len(rewards)):
            #get policy positions before and after action
            _, old_positions, _ = self.policy.parse_state(memory.states[i])
            _, new_positions, _ = self.policy.parse_state(memory.states[i+1] if i+1 < len(memory.states) else memory.states[i])
            #calc/apply policy change penalty
            change_penalty = self.track_policy_change(old_positions, new_positions)
            rewards[i] -= change_penalty

            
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
            action_probs, state_values = self.policies[agent](old_states)
            dist = Categorical(action_probs)
            action_logprobs = dist.log_prob(old_actions)
            dist_entropy = dist.entropy()
            state_values = state_values.squeeze()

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
            self.optimizers[agent].zero_grad()
            # compute gradients
            loss.mean().backward()
            # update network params
            self.optimizers[agent].step()

        # copy new weights into old policy
        self.old_policies[agent].load_state_dict(self.policies[agent].state_dict())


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

    # init MAPPO agents
    mappo = MAPPO(state_dim, action_dim, num_agents=2, lr=0.002, gamma=0.99, eps_clip=0.2, K_epochs=4)
    memories = [Memory() for _ in range(2)]

    # TODO: update to desired numbers
    max_episodes = 1000
    max_timesteps = 100

    # train for up to max number of episodes
    for episode in range(max_episodes):
        # reset environment at start of each episode
        states = env.reset()

        # conduct policy for up to max number of episodes
        for timestep in range(max_timesteps):
            # select an action
            actions, logprobs = mappo.select_actions(states)

            # execute action in the environment
            next_states, rewards, done, _ = env.step(actions)

            for i in range(2):
                # store transition in memory
                memories[i].states.append(states[i])
                memories[i].actions.append(actions[i])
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