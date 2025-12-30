import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class LearningAgent(nn.Module):
    """
    High-level L-Agent (Learning Agent)
    Selects learning items (skills/concepts)
    Uses PPO (Proximal Policy Optimization) with external reward only
    """

    def __init__(self, config, state_dim, num_learning_items, concept_graph_adj=None):
        """
        Args:
            config: Configuration object
            state_dim: State dimension
            num_learning_items: Number of learning items (action space size)
            concept_graph_adj: Concept graph adjacency matrix for dynamic action space
        """
        super(LearningAgent, self).__init__()

        self.config = config
        self.state_dim = state_dim
        self.num_learning_items = num_learning_items
        self.hidden_size = config.l_agent_hidden_size
        self.concept_graph_adj = concept_graph_adj

        # Actor network (policy) - outputs logits for all items, will be masked
        self.actor = nn.Sequential(
            nn.Linear(state_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, num_learning_items)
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
            lr=config.l_agent_learning_rate
        )

        self.gamma = config.l_agent_gamma
        self.gae_lambda = config.l_agent_gae_lambda
        self.clip_epsilon = config.l_agent_clip_epsilon
        self.value_coef = config.l_agent_value_coef
        self.entropy_coef = config.l_agent_entropy_coef

    def forward(self, state):
        """
        Forward pass

        Args:
            state: State tensor (batch_size, state_dim)

        Returns:
            action_logits: Action logits (batch_size, num_learning_items)
            value: State value (batch_size, 1)
        """
        action_logits = self.actor(state)
        value = self.critic(state)
        return action_logits, value

    def get_dynamic_action_space(self, current_concept, goal_concept, mastered_concepts):
        """
        Get dynamic action space based on concept graph
        Implements: reference path from graph A, then prune by neighborhood

        Args:
            current_concept: Current concept ID
            goal_concept: Goal concept ID
            mastered_concepts: Set of mastered concept IDs

        Returns:
            action_mask: Binary mask (num_learning_items,) where 1 = valid action
        """
        action_mask = torch.zeros(self.num_learning_items)

        if self.concept_graph_adj is None:
            # No graph, allow all unmastered concepts
            for i in range(self.num_learning_items):
                if i not in mastered_concepts:
                    action_mask[i] = 1.0
            return action_mask

        # Get reference path (shortest path from current to goal)
        try:
            import networkx as nx
            G = nx.DiGraph()
            for i in range(self.num_learning_items):
                for j in range(self.num_learning_items):
                    if self.concept_graph_adj[i, j] > 0:
                        G.add_edge(i, j)

            # Get shortest path
            if nx.has_path(G, current_concept, goal_concept):
                path = nx.shortest_path(G, current_concept, goal_concept)
                # Add path nodes and their neighbors to action space
                for node in path:
                    if node not in mastered_concepts:
                        action_mask[node] = 1.0
                    # Add neighbors
                    for neighbor in G.neighbors(node):
                        if neighbor not in mastered_concepts:
                            action_mask[neighbor] = 1.0
            else:
                # No path, use neighborhood of current concept
                for j in range(self.num_learning_items):
                    if self.concept_graph_adj[current_concept, j] > 0 and j not in mastered_concepts:
                        action_mask[j] = 1.0
        except:
            # Fallback: use adjacency-based neighborhood
            for j in range(self.num_learning_items):
                if self.concept_graph_adj[current_concept, j] > 0 and j not in mastered_concepts:
                    action_mask[j] = 1.0

        # Ensure at least one action is available
        if action_mask.sum() == 0:
            for i in range(self.num_learning_items):
                if i not in mastered_concepts:
                    action_mask[i] = 1.0
                    break

        return action_mask

    def select_action(self, state, action_mask=None, epsilon=0.0):
        """
        Select learning item action with dynamic action space

        Args:
            state: Current state (numpy array or tensor)
            action_mask: Binary mask for valid actions
            epsilon: Exploration rate (epsilon-greedy)

        Returns:
            action: Selected action (learning item ID)
            log_prob: Log probability of action
            value: State value
        """
        # Convert state to tensor
        if isinstance(state, np.ndarray):
            state_tensor = torch.FloatTensor(state).to(self.config.device)
        else:
            state_tensor = state.to(self.config.device)

        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)

        # Get action logits
        with torch.no_grad():
            action_logits, value = self.forward(state_tensor)

            # Apply action mask if provided
            if action_mask is not None:
                if isinstance(action_mask, np.ndarray):
                    action_mask = torch.FloatTensor(action_mask)
                # Ensure action_mask is on the same device as action_logits
                action_mask = action_mask.to(action_logits.device)
                action_logits = action_logits.masked_fill(action_mask.unsqueeze(0) == 0, -1e9)

            # Epsilon-greedy exploration
            if np.random.rand() < epsilon:
                # Sample from valid actions only
                valid_actions = torch.where(action_mask > 0)[0] if action_mask is not None else torch.arange(self.num_learning_items)
                action = valid_actions[np.random.choice(len(valid_actions))].item()
                action_probs = torch.softmax(action_logits, dim=-1)
                log_prob = torch.log(action_probs[0, action] + 1e-8)
            else:
                # Sample from policy
                action_probs = torch.softmax(action_logits, dim=-1)
                action_dist = torch.distributions.Categorical(action_probs)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action)
                action = action.item()

        return action, log_prob, value[0]

    def evaluate_actions(self, states, actions):
        """
        Evaluate actions for PPO update

        Args:
            states: State tensor (batch_size, state_dim)
            actions: Action tensor (batch_size,)

        Returns:
            log_probs: Log probabilities (batch_size,)
            values: State values (batch_size,)
            entropy: Policy entropy (batch_size,)
        """
        action_logits, values = self.forward(states)

        # Compute action probabilities
        action_probs = torch.softmax(action_logits, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)

        log_probs = action_dist.log_prob(actions)
        entropy = action_dist.entropy()

        return log_probs, values.squeeze(-1), entropy

    def update_ppo(self, rollout_buffer):
        """
        Update agent using PPO

        Args:
            rollout_buffer: LearningBuffer with collected experiences

        Returns:
            losses: Dictionary with loss components
        """
        # Get data from buffer
        states = torch.FloatTensor(rollout_buffer.states).to(self.config.device)
        actions = torch.LongTensor(rollout_buffer.actions).to(self.config.device)
        old_log_probs = torch.FloatTensor(rollout_buffer.log_probs).to(self.config.device)
        returns = torch.FloatTensor(rollout_buffer.returns).to(self.config.device)
        advantages = torch.FloatTensor(rollout_buffer.advantages).to(self.config.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0

        # PPO epochs
        for _ in range(self.config.l_agent_ppo_epochs):
            # Evaluate actions
            log_probs, values, entropy = self.evaluate_actions(states, actions)

            # Compute ratio
            ratio = torch.exp(log_probs - old_log_probs)

            # Compute surrogate losses
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages

            # Policy loss (negative because we want to maximize)
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = (returns - values).pow(2).mean()

            # Total loss
            loss = (
                policy_loss +
                self.value_coef * value_loss -
                self.entropy_coef * entropy.mean()
            )

            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.config.l_agent_max_grad_norm)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.mean().item()
            num_updates += 1

        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates
        }


class LearningBuffer:
    """Rollout buffer for L-Agent with GAE"""

    def __init__(self, capacity, gamma, gae_lambda):
        """
        Args:
            capacity: Buffer capacity
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        """
        self.capacity = capacity
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

        self.returns = []
        self.advantages = []

    def push(self, state, action, reward, value, log_prob, done):
        """Add experience to buffer"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value.item() if torch.is_tensor(value) else value)
        self.log_probs.append(log_prob.item() if torch.is_tensor(log_prob) else log_prob)
        self.dones.append(done)

    def compute_returns_and_advantages(self, last_value=0):
        """
        Compute returns and advantages using GAE

        Args:
            last_value: Value of the last state (for bootstrapping)
        """
        # Convert to numpy arrays
        rewards = np.array(self.rewards)
        values = np.array(self.values + [last_value])
        dones = np.array(self.dones)

        # Compute GAE
        advantages = np.zeros_like(rewards)
        last_gae = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]

            # TD error
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]

            # GAE
            last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae

        # Compute returns
        returns = advantages + values[:-1]

        self.returns = returns.tolist()
        self.advantages = advantages.tolist()

    def get_data(self):
        """Get all data from buffer"""
        return {
            'states': np.array(self.states),
            'actions': np.array(self.actions),
            'rewards': np.array(self.rewards),
            'values': np.array(self.values),
            'log_probs': np.array(self.log_probs),
            'dones': np.array(self.dones),
            'returns': np.array(self.returns),
            'advantages': np.array(self.advantages)
        }

    def __len__(self):
        return len(self.states)

    def clear(self):
        """Clear buffer"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        self.returns = []
        self.advantages = []


class StateEncoder:
    """
    Encode environment state for L-Agent
    """

    def __init__(self, config):
        self.config = config
        self.num_skills = config.num_learning_items

    def encode(self, env_state):
        """
        Encode environment state into feature vector

        Args:
            env_state: Dictionary with environment state

        Returns:
            state_vector: Encoded state (numpy array)
        """
        # Extract components
        knowledge_state = env_state['knowledge_state'].flatten()
        skill_mastery = np.array([
            env_state['skill_mastery'].get(i, 0.0)
            for i in range(self.num_skills)
        ])
        step_normalized = env_state['step'] / self.config.max_steps_per_episode

        # Recent practice statistics
        if len(env_state['practice_history']) > 0:
            recent_correctness = np.mean([
                p['correctness'] for p in env_state['practice_history'][-10:]
            ])
            recent_difficulty = np.mean([
                p['difficulty'] for p in env_state['practice_history'][-10:]
            ]) / 50.0  # Normalize difficulty
        else:
            recent_correctness = 0.0
            recent_difficulty = 0.0

        # Concatenate features
        state_vector = np.concatenate([
            knowledge_state,
            skill_mastery,
            [step_normalized, recent_correctness, recent_difficulty]
        ])

        return state_vector.astype(np.float32)
