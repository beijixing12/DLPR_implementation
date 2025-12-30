import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class PracticeAgent(nn.Module):
    """
    Low-level P-Agent (Practice Agent)
    Selects practice items for a given learning goal
    Uses Actor-Critic with internal and external rewards
    """

    def __init__(self, config, state_dim, max_action_space):
        """
        Args:
            config: Configuration object
            state_dim: State dimension
            max_action_space: Maximum number of practice items
        """
        super(PracticeAgent, self).__init__()

        self.config = config
        self.state_dim = state_dim
        self.max_action_space = max_action_space
        self.hidden_size = config.p_agent_hidden_size

        # Actor network (policy)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, max_action_space)
        )

        # Critic network (value function)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 1)
        )

        self.optimizer = optim.Adam(
            self.parameters(),
            lr=config.p_agent_learning_rate
        )

        self.gamma = config.p_agent_gamma
        self.internal_reward_weight = config.p_agent_internal_reward_weight
        self.external_reward_weight = config.p_agent_external_reward_weight

        # Reward design parameters (Eq.12-14)
        self.difficulty_jump_penalty_coef = config.p_agent_difficulty_jump_penalty
        self.knowledge_gain_threshold = config.p_agent_knowledge_gain_threshold

    def compute_internal_reward(self, prev_difficulty, curr_difficulty, knowledge_gain):
        """
        Compute internal reward based on Eq.12-14
        r_int = -alpha * (d_t - d_{t-1})^2 + beta * I(knowledge_gain > threshold)

        Args:
            prev_difficulty: Previous question difficulty
            curr_difficulty: Current question difficulty
            knowledge_gain: Knowledge state improvement

        Returns:
            internal_reward: Computed internal reward
        """
        # Eq.12: Difficulty jump penalty (squared)
        difficulty_jump = curr_difficulty - prev_difficulty
        difficulty_penalty = -self.difficulty_jump_penalty_coef * (difficulty_jump ** 2)

        # Eq.13-14: Knowledge gain threshold reward
        knowledge_reward = 1.0 if knowledge_gain > self.knowledge_gain_threshold else 0.0

        internal_reward = difficulty_penalty + knowledge_reward

        return internal_reward

    def forward(self, state):
        """
        Forward pass

        Args:
            state: State tensor (batch_size, state_dim)

        Returns:
            action_logits: Action logits (batch_size, max_action_space)
            value: State value (batch_size, 1)
        """
        action_logits = self.actor(state)
        value = self.critic(state)
        return action_logits, value

    def select_action(self, state, available_actions, epsilon=0.0):
        """
        Select practice item action

        Args:
            state: Current state (numpy array or tensor)
            available_actions: List of available practice item IDs
            epsilon: Exploration rate (epsilon-greedy)

        Returns:
            action: Selected action (practice item ID)
            log_prob: Log probability of action
        """
        if len(available_actions) == 0:
            return None, None

        # Convert state to tensor
        if isinstance(state, np.ndarray):
            state_tensor = torch.FloatTensor(state).to(self.config.device)
        else:
            state_tensor = state.to(self.config.device)

        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)

        # Epsilon-greedy exploration
        if np.random.rand() < epsilon:
            action_idx = np.random.choice(len(available_actions))
            action = available_actions[action_idx]

            # Compute log prob for selected action
            with torch.no_grad():
                action_logits, _ = self.forward(state_tensor)
                # Create mask for available actions
                mask = torch.full((self.max_action_space,), float('-inf'), device=self.config.device)
                for a in available_actions:
                    mask[a] = 0.0
                masked_logits = action_logits[0] + mask
                action_probs = torch.softmax(masked_logits, dim=0)
                log_prob = torch.log(action_probs[action] + 1e-8)

            return action, log_prob

        # Get action logits
        with torch.no_grad():
            action_logits, _ = self.forward(state_tensor)

            # Mask unavailable actions
            mask = torch.full((self.max_action_space,), float('-inf'), device=self.config.device)
            for a in available_actions:
                mask[a] = 0.0
            masked_logits = action_logits[0] + mask

            # Sample from policy
            action_probs = torch.softmax(masked_logits, dim=0)
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)

            action = action.item()

        return action, log_prob

    def evaluate_action(self, state, action):
        """
        Evaluate action for training

        Args:
            state: State tensor (batch_size, state_dim)
            action: Action indices (batch_size,)

        Returns:
            log_prob: Log probability of action
            value: State value
            entropy: Policy entropy
        """
        action_logits, value = self.forward(state)

        # Compute action probabilities
        action_probs = torch.softmax(action_logits, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)

        log_prob = action_dist.log_prob(action)
        entropy = action_dist.entropy()

        return log_prob, value.squeeze(-1), entropy

    def update(self, states, actions, rewards_internal, rewards_external, next_states, dones):
        """
        Update agent using Actor-Critic

        Args:
            states: State tensor (batch_size, state_dim)
            actions: Action tensor (batch_size,)
            rewards_internal: Internal rewards (batch_size,)
            rewards_external: External rewards (batch_size,)
            next_states: Next state tensor (batch_size, state_dim)
            dones: Done flags (batch_size,)

        Returns:
            loss: Total loss value
        """
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.config.device)
        actions = torch.LongTensor(actions).to(self.config.device)
        rewards_internal = torch.FloatTensor(rewards_internal).to(self.config.device)
        rewards_external = torch.FloatTensor(rewards_external).to(self.config.device)
        next_states = torch.FloatTensor(next_states).to(self.config.device)
        dones = torch.FloatTensor(dones).to(self.config.device)

        # Combined reward
        rewards = (
            self.internal_reward_weight * rewards_internal +
            self.external_reward_weight * rewards_external
        )

        # Compute target values
        with torch.no_grad():
            _, next_values = self.forward(next_states)
            next_values = next_values.squeeze(-1)
            target_values = rewards + self.gamma * next_values * (1 - dones)

        # Evaluate actions
        log_probs, values, entropy = self.evaluate_action(states, actions)

        # Compute advantages
        advantages = target_values - values

        # Actor loss (policy gradient)
        actor_loss = -(log_probs * advantages.detach()).mean()

        # Critic loss (value function)
        critic_loss = advantages.pow(2).mean()

        # Total loss
        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy.mean()

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), self.config.p_agent_max_grad_norm)
        self.optimizer.step()

        return loss.item()


class PracticeBuffer:
    """Experience replay buffer for P-Agent"""

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward_internal, reward_external, next_state, done):
        """Add experience to buffer"""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)

        self.buffer[self.position] = (
            state, action, reward_internal, reward_external, next_state, done
        )
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """Sample batch from buffer"""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)

        states, actions, rewards_int, rewards_ext, next_states, dones = [], [], [], [], [], []

        for idx in indices:
            s, a, r_int, r_ext, ns, d = self.buffer[idx]
            states.append(s)
            actions.append(a)
            rewards_int.append(r_int)
            rewards_ext.append(r_ext)
            next_states.append(ns)
            dones.append(d)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards_int),
            np.array(rewards_ext),
            np.array(next_states),
            np.array(dones)
        )

    def __len__(self):
        return len(self.buffer)

    def clear(self):
        """Clear buffer"""
        self.buffer = []
        self.position = 0
