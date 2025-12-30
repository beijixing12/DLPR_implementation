import torch
import torch.nn as nn
import numpy as np


class PracticeToleranceControl(nn.Module):
    """
    Practice Tolerance Control Mechanism
    Dynamically determines how many practice items to attempt before returning to L-Agent
    τ_i = f(p_{i-1}, h_{i-1}, τ_{i-1}, DL_i)
    """

    def __init__(self, input_size, hidden_size, min_tolerance=1, max_tolerance=10):
        """
        Args:
            input_size: Input feature dimension
            hidden_size: Hidden layer dimension
            min_tolerance: Minimum practice tolerance
            max_tolerance: Maximum practice tolerance
        """
        super(PracticeToleranceControl, self).__init__()

        self.min_tolerance = min_tolerance
        self.max_tolerance = max_tolerance

        # MLP for tolerance prediction
        self.mlp = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )

    def forward(self, prev_performance, knowledge_state, prev_tolerance, difficulty_level):
        """
        Compute practice tolerance

        Args:
            prev_performance: Previous practice performance (scalar or batch)
            knowledge_state: Current knowledge state embedding
            prev_tolerance: Previous tolerance value
            difficulty_level: Difficulty level of learning item

        Returns:
            tolerance: Practice tolerance (integer)
        """
        # Concatenate inputs
        if isinstance(prev_performance, (int, float)):
            prev_performance = torch.tensor([prev_performance], dtype=torch.float32, device=knowledge_state.device)

        if isinstance(prev_tolerance, (int, float)):
            prev_tolerance = torch.tensor([prev_tolerance], dtype=torch.float32, device=knowledge_state.device)

        if isinstance(difficulty_level, (int, float)):
            difficulty_level = torch.tensor([difficulty_level], dtype=torch.float32, device=knowledge_state.device)

        # Ensure correct shapes
        if prev_performance.dim() == 0:
            prev_performance = prev_performance.unsqueeze(0)
        if prev_tolerance.dim() == 0:
            prev_tolerance = prev_tolerance.unsqueeze(0)
        if difficulty_level.dim() == 0:
            difficulty_level = difficulty_level.unsqueeze(0)

        # Expand dimensions to match knowledge_state
        prev_performance = prev_performance.unsqueeze(-1)
        prev_tolerance = prev_tolerance.unsqueeze(-1)
        difficulty_level = difficulty_level.unsqueeze(-1)

        # Concatenate features
        features = torch.cat([
            prev_performance,
            knowledge_state,
            prev_tolerance,
            difficulty_level
        ], dim=-1)

        # Predict tolerance
        tolerance_normalized = self.mlp(features).squeeze(-1)

        # Scale to [min_tolerance, max_tolerance]
        tolerance = self.min_tolerance + tolerance_normalized * (self.max_tolerance - self.min_tolerance)

        # Round to integer
        tolerance = torch.round(tolerance).long()

        return tolerance


class InitialDifficultyControl:
    """
    Initial Difficulty Control Mechanism
    Provides initial difficulty reference for P-Agent when starting practice
    d_i = h_i + ln(Prob_i / (1 - Prob_i))
    """

    def __init__(self, temperature=1.0, topk=20):
        """
        Args:
            temperature: Temperature for softmax sampling
            topk: Number of top candidate questions to sample from
        """
        self.temperature = temperature
        self.topk = topk

    def compute_initial_difficulty(self, knowledge_level, success_prob):
        """
        Compute initial difficulty reference

        Args:
            knowledge_level: Current knowledge level (0-1)
            success_prob: Predicted success probability (0-1)

        Returns:
            difficulty_reference: Difficulty level reference
        """
        # Avoid division by zero
        success_prob = np.clip(success_prob, 0.01, 0.99)

        # Logit transformation
        logit = np.log(success_prob / (1 - success_prob))

        # Combine with knowledge level
        difficulty_ref = knowledge_level + logit

        return difficulty_ref

    def select_initial_questions(self, skill_questions, question_difficulties, difficulty_ref, num_select=None):
        """
        Select initial practice questions based on difficulty reference

        Args:
            skill_questions: List of question IDs for the skill
            question_difficulties: Array of difficulty levels for all questions
            difficulty_ref: Target difficulty reference
            num_select: Number of questions to select (if None, use topk)

        Returns:
            selected_questions: List of selected question IDs
        """
        if len(skill_questions) == 0:
            return []

        if num_select is None:
            num_select = min(self.topk, len(skill_questions))

        # Get difficulties for skill questions
        skill_difficulties = question_difficulties[skill_questions]

        # Compute distance to reference difficulty
        distances = np.abs(skill_difficulties - difficulty_ref)

        # Select top-k closest questions
        top_indices = np.argsort(distances)[:num_select]
        selected_questions = [skill_questions[i] for i in top_indices]

        return selected_questions

    def sample_question(self, candidate_questions, question_difficulties, difficulty_ref):
        """
        Sample one question from candidates using temperature-based softmax

        Args:
            candidate_questions: List of candidate question IDs
            question_difficulties: Array of difficulty levels
            difficulty_ref: Target difficulty reference

        Returns:
            sampled_question: Selected question ID
        """
        if len(candidate_questions) == 0:
            return None

        if len(candidate_questions) == 1:
            return candidate_questions[0]

        # Get difficulties
        difficulties = question_difficulties[candidate_questions]

        # Compute similarity scores (inverse of distance)
        distances = np.abs(difficulties - difficulty_ref)
        scores = np.exp(-distances / self.temperature)

        # Normalize to probabilities
        probs = scores / scores.sum()

        # Sample
        sampled_idx = np.random.choice(len(candidate_questions), p=probs)
        sampled_question = candidate_questions[sampled_idx]

        return sampled_question


class AgentCommunication:
    """
    Communication mechanism between L-Agent and P-Agent
    Manages information flow and goal passing
    """

    def __init__(self, config):
        """
        Args:
            config: Configuration object
        """
        self.config = config

        # Initialize communication buffers
        self.current_learning_goal = None
        self.current_difficulty_ref = None
        self.current_tolerance = None
        self.practice_history = []

        # Initialize controllers
        self.difficulty_control = InitialDifficultyControl(
            temperature=config.initial_difficulty_temperature,
            topk=config.initial_difficulty_topk
        )

        # Input size for tolerance control: 1 (prev_perf) + hidden_size (knowledge) + 1 (prev_tol) + 1 (difficulty)
        tolerance_input_size = config.dimkt_hidden_size + 3

        self.tolerance_control = PracticeToleranceControl(
            input_size=tolerance_input_size,
            hidden_size=config.tolerance_mlp_hidden,
            min_tolerance=config.min_practice_tolerance,
            max_tolerance=config.max_practice_tolerance
        )

    def set_learning_goal(self, learning_item_id, knowledge_state, success_prob):
        """
        L-Agent sets learning goal for P-Agent

        Args:
            learning_item_id: Selected learning item (skill) ID
            knowledge_state: Current knowledge state embedding
            success_prob: Predicted success probability
        """
        self.current_learning_goal = learning_item_id

        # Compute initial difficulty reference
        knowledge_level = success_prob  # Use success probability as knowledge level proxy
        self.current_difficulty_ref = self.difficulty_control.compute_initial_difficulty(
            knowledge_level, success_prob
        )

        # Initialize practice tolerance
        if len(self.practice_history) == 0:
            prev_performance = 0.5
            prev_tolerance = self.config.min_practice_tolerance
        else:
            prev_performance = self.practice_history[-1]['avg_correctness']
            prev_tolerance = self.practice_history[-1]['tolerance']

        # Compute tolerance
        difficulty_level = torch.tensor([self.current_difficulty_ref], dtype=torch.float32)
        prev_perf_tensor = torch.tensor([prev_performance], dtype=torch.float32)
        prev_tol_tensor = torch.tensor([prev_tolerance], dtype=torch.float32)

        if isinstance(knowledge_state, np.ndarray):
            knowledge_state = torch.from_numpy(knowledge_state).float()

        if knowledge_state.dim() == 1:
            knowledge_state = knowledge_state.unsqueeze(0)

        self.current_tolerance = self.tolerance_control(
            prev_perf_tensor,
            knowledge_state,
            prev_tol_tensor,
            difficulty_level
        ).item()

        # Clear practice history for new goal
        self.current_practice_session = []

    def get_practice_goal(self):
        """
        P-Agent retrieves practice goal

        Returns:
            Dictionary with learning goal, difficulty reference, and tolerance
        """
        return {
            'learning_item_id': self.current_learning_goal,
            'difficulty_ref': self.current_difficulty_ref,
            'tolerance': self.current_tolerance
        }

    def record_practice_result(self, question_id, correctness, difficulty):
        """
        Record practice result

        Args:
            question_id: Practice question ID
            correctness: Whether the answer was correct
            difficulty: Difficulty level of the question
        """
        self.current_practice_session.append({
            'question_id': question_id,
            'correctness': correctness,
            'difficulty': difficulty
        })

    def complete_practice_session(self):
        """
        Complete current practice session and compute statistics

        Returns:
            Dictionary with practice session statistics
        """
        if len(self.current_practice_session) == 0:
            return None

        # Compute statistics
        correctness_list = [p['correctness'] for p in self.current_practice_session]
        avg_correctness = np.mean(correctness_list)
        num_practices = len(self.current_practice_session)

        session_stats = {
            'learning_item_id': self.current_learning_goal,
            'num_practices': num_practices,
            'avg_correctness': avg_correctness,
            'tolerance': self.current_tolerance,
            'practices': self.current_practice_session.copy()
        }

        # Add to history
        self.practice_history.append(session_stats)

        # Clear current session
        self.current_practice_session = []

        return session_stats

    def compute_internal_reward(self):
        """
        Compute internal reward for P-Agent based on difficulty smoothness

        Returns:
            internal_reward: Reward value
        """
        if len(self.current_practice_session) < 2:
            return 0.0

        # Compute difficulty smoothness
        difficulties = [p['difficulty'] for p in self.current_practice_session]
        difficulty_changes = np.abs(np.diff(difficulties))

        # Reward smooth difficulty progression (negative of variance)
        smoothness_reward = -np.var(difficulty_changes)

        return smoothness_reward

    def get_external_reward(self, final_performance):
        """
        Get external reward based on final performance

        Args:
            final_performance: Final performance metric (e.g., test accuracy)

        Returns:
            external_reward: Reward value
        """
        return final_performance
