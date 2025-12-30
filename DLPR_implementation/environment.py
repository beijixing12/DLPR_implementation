import torch
import numpy as np
from dimkt_model import DIMKT, DKT


def rasch_difficulty_estimation(question_history):
    """
    Estimate initial difficulty using Rasch model
    d_i = ln(n_wrong / n_correct)

    Args:
        question_history: Dict mapping question_id to {'correct': count, 'wrong': count}

    Returns:
        difficulties: Dict mapping question_id to difficulty estimate
    """
    difficulties = {}
    for q_id, stats in question_history.items():
        n_correct = stats.get('correct', 0) + 1  # Add 1 for smoothing
        n_wrong = stats.get('wrong', 0) + 1
        difficulties[q_id] = np.log(n_wrong / n_correct)
    return difficulties


class LearningEnvironment:
    """
    Environment for DLPR reinforcement learning
    Simulates student learning with knowledge tracing models
    """

    def __init__(self, config, simulator, hierarchical_graph, question_difficulties):
        """
        Args:
            config: Configuration object
            simulator: Knowledge tracing model (DIMKT or DKT) used as simulator
            hierarchical_graph: HierarchicalGraph object
            question_difficulties: Array of difficulty levels for questions
        """
        self.config = config
        self.simulator = simulator
        self.hierarchical_graph = hierarchical_graph
        self.question_difficulties = question_difficulties

        # Episode state
        self.current_step = 0
        self.max_steps = config.max_steps_per_episode

        # Student state
        self.student_knowledge = None  # Knowledge state from simulator
        self.learning_history = []  # History of learning items
        self.practice_history = []  # History of practice items

        # Performance tracking
        self.cumulative_reward = 0.0
        self.skill_mastery = {}  # Track mastery of each skill

        # Dual-loop tracking
        self.initial_skill_mastery = {}  # E_s: initial mastery before episode
        self.current_learning_goal = None  # Current L selected by L-Agent
        self.practice_count_for_goal = 0  # P counter for current goal
        self.mastery_threshold = config.success_threshold  # Mastery threshold
        self.tolerance_threshold = config.max_practice_tolerance  # Max practice tolerance

    def reset(self, initial_sequence=None):
        """
        Reset environment for new episode

        Args:
            initial_sequence: Optional initial sequence for warm-up

        Returns:
            state: Initial state
        """
        self.current_step = 0
        self.cumulative_reward = 0.0
        self.learning_history = []
        self.practice_history = []
        self.skill_mastery = {i: 0.0 for i in range(self.config.num_learning_items)}
        self.current_learning_goal = None
        self.practice_count_for_goal = 0

        # Initialize student knowledge state
        if initial_sequence is not None:
            self._warm_up_simulator(initial_sequence)
        else:
            # Initialize with zero knowledge
            self.student_knowledge = torch.zeros(
                1, self.config.dimkt_hidden_size,
                device=self.config.device
            )

        # Store initial mastery for terminal reward calculation
        self.initial_skill_mastery = self.skill_mastery.copy()

        state = self._get_state()
        return state

    def _warm_up_simulator(self, sequence):
        """
        Warm up simulator with initial sequence

        Args:
            sequence: Dictionary with sequence data
        """
        with torch.no_grad():
            # Prepare inputs - convert to tensors properly
            question_ids = torch.LongTensor(np.array([sequence['question_ids']])).to(self.config.device)
            skill_ids = torch.LongTensor(np.array([sequence['skill_ids']])).to(self.config.device)
            correctness = torch.FloatTensor(np.array([sequence['correctness']])).to(self.config.device)
            difficulties = torch.LongTensor(np.array([sequence['difficulty']]).astype(np.int64)).to(self.config.device)

            # Run simulator
            if isinstance(self.simulator, DIMKT):
                _, knowledge_states = self.simulator(
                    question_ids, skill_ids, difficulties, correctness
                )
                self.student_knowledge = knowledge_states[:, -1, :]
            elif isinstance(self.simulator, DKT):
                _, h_n = self.simulator(skill_ids, correctness)
                self.student_knowledge = h_n[-1]  # Last layer hidden state

            # Update skill mastery
            for skill_id in sequence['skill_ids']:
                if skill_id not in self.skill_mastery:
                    self.skill_mastery[skill_id] = 0.0

    def _get_state(self):
        """
        Get current environment state

        Returns:
            state: Dictionary containing current state information
        """
        state = {
            'knowledge_state': self.student_knowledge.cpu().numpy(),
            'skill_mastery': self.skill_mastery.copy(),
            'step': self.current_step,
            'learning_history': self.learning_history.copy(),
            'practice_history': self.practice_history[-10:] if len(self.practice_history) > 0 else []
        }
        return state

    def step_learning_item(self, learning_item_id):
        """
        Step: Select a learning item (by L-Agent)
        Implements outer loop of dual-loop structure

        Args:
            learning_item_id: Selected learning item (skill) ID

        Returns:
            state: Next state after selection
            info: Additional information
        """
        self.current_step += 1
        self.current_learning_goal = learning_item_id
        self.practice_count_for_goal = 0  # Reset P counter

        self.learning_history.append({
            'step': self.current_step,
            'learning_item_id': learning_item_id
        })

        # Get success probability for this learning item
        success_prob = self._predict_skill_mastery(learning_item_id)

        # Compute Rasch-based initial difficulty reference
        d_i = self._compute_rasch_difficulty_reference(learning_item_id, success_prob)

        state = self._get_state()
        info = {
            'learning_item_id': learning_item_id,
            'success_prob': success_prob,
            'difficulty_ref': d_i,
            'requires_practice_loop': True
        }

        return state, info

    def _compute_rasch_difficulty_reference(self, skill_id, success_prob):
        """
        Compute Rasch-based difficulty reference
        d_i = h_i + ln(Prob_i / (1 - Prob_i))

        Args:
            skill_id: Skill ID
            success_prob: Success probability

        Returns:
            difficulty_ref: Difficulty reference value
        """
        # Clip probability to avoid log(0)
        success_prob = np.clip(success_prob, 0.01, 0.99)

        # Knowledge level (use current mastery as proxy)
        h_i = self.skill_mastery.get(skill_id, 0.0)

        # Logit transformation
        logit = np.log(success_prob / (1 - success_prob))

        # Combine
        d_i = h_i + logit

        return d_i

    def step_practice_item(self, question_id, tolerance):
        """
        Step: Practice a question (by P-Agent)
        Implements inner loop of dual-loop structure

        Args:
            question_id: Selected practice question ID
            tolerance: Practice tolerance τ_i

        Returns:
            state: Next state
            correctness: Whether answer was correct
            done: Whether episode is complete
            should_return_to_l_agent: Whether to return to L-Agent
            info: Additional information
        """
        # Simulate student answer using knowledge tracing model
        correctness, updated_knowledge = self._simulate_practice(question_id)

        # Update student knowledge
        self.student_knowledge = updated_knowledge

        # Increment practice counter
        self.practice_count_for_goal += 1

        # Record practice
        self.practice_history.append({
            'step': self.current_step,
            'question_id': question_id,
            'correctness': correctness,
            'difficulty': self.question_difficulties[question_id],
            'learning_goal': self.current_learning_goal
        })

        # Update skill mastery
        # Find which skill this question belongs to
        for skill_id, questions in self.hierarchical_graph.skill_to_questions.items():
            if question_id in questions:
                # Update mastery with moving average
                alpha = 0.3
                self.skill_mastery[skill_id] = (
                    alpha * correctness + (1 - alpha) * self.skill_mastery[skill_id]
                )

        # Check termination conditions for inner loop
        current_mastery = self.skill_mastery.get(self.current_learning_goal, 0.0)
        mastery_achieved = current_mastery >= self.mastery_threshold
        tolerance_exceeded = self.practice_count_for_goal >= tolerance

        # Return to L-Agent if mastery achieved or tolerance exceeded
        should_return_to_l_agent = mastery_achieved or tolerance_exceeded

        state = self._get_state()
        done = self.current_step >= self.max_steps

        info = {
            'question_id': question_id,
            'correctness': correctness,
            'difficulty': self.question_difficulties[question_id],
            'current_mastery': current_mastery,
            'mastery_achieved': mastery_achieved,
            'tolerance_exceeded': tolerance_exceeded,
            'practice_count': self.practice_count_for_goal
        }

        return state, correctness, done, should_return_to_l_agent, info

    def _simulate_practice(self, question_id):
        """
        Simulate student practice on a question

        Args:
            question_id: Question ID

        Returns:
            correctness: Simulated correctness (0 or 1)
            updated_knowledge: Updated knowledge state
        """
        with torch.no_grad():
            # Find skill for this question
            skill_id = self._get_skill_for_question(question_id)

            if skill_id is None:
                # If no skill found, random answer
                correctness = np.random.rand() > 0.5
                return float(correctness), self.student_knowledge

            # Prepare inputs
            question_ids = torch.LongTensor([[question_id]]).to(self.config.device)
            skill_ids = torch.LongTensor([[skill_id]]).to(self.config.device)
            difficulties = torch.LongTensor([[self.question_difficulties[question_id]]]).to(self.config.device)

            # Predict success probability
            if isinstance(self.simulator, DIMKT):
                # First predict with zero correctness to get probability
                dummy_correctness = torch.FloatTensor([[0.0]]).to(self.config.device)
                predictions, _ = self.simulator(
                    question_ids, skill_ids, difficulties, dummy_correctness
                )
                success_prob = predictions[0, 0].item()

                # Sample correctness
                correctness = float(np.random.rand() < success_prob)

                # Update with actual correctness
                actual_correctness = torch.FloatTensor([[correctness]]).to(self.config.device)
                _, knowledge_states = self.simulator(
                    question_ids, skill_ids, difficulties, actual_correctness
                )
                updated_knowledge = knowledge_states[:, -1, :]

            elif isinstance(self.simulator, DKT):
                # DKT prediction
                dummy_correctness = torch.FloatTensor([[0.0]]).to(self.config.device)
                predictions, _ = self.simulator(skill_ids, dummy_correctness)
                success_prob = predictions[0, 0, skill_id].item()

                # Sample correctness
                correctness = float(np.random.rand() < success_prob)

                # Update with actual correctness
                actual_correctness = torch.FloatTensor([[correctness]]).to(self.config.device)
                _, h_n = self.simulator(skill_ids, actual_correctness)
                updated_knowledge = h_n[-1]

            return correctness, updated_knowledge

    def _get_skill_for_question(self, question_id):
        """Find which skill a question belongs to"""
        for skill_id, questions in self.hierarchical_graph.skill_to_questions.items():
            if question_id in questions:
                return skill_id
        return None

    def _predict_skill_mastery(self, skill_id):
        """
        Predict mastery level for a skill

        Args:
            skill_id: Skill ID

        Returns:
            mastery_prob: Predicted mastery probability
        """
        # Use current skill mastery as proxy
        if skill_id in self.skill_mastery:
            return self.skill_mastery[skill_id]
        return 0.0

    def compute_episode_reward(self):
        """
        Compute terminal learning effect E_p as final reward
        E_p = (E_e - E_s) / (E_sup - E_s)
        where:
        - E_s: initial skill mastery (before episode)
        - E_e: final skill mastery (after episode)
        - E_sup: superior mastery level (1.0)

        Returns:
            reward: Terminal learning effect
        """
        if len(self.practice_history) == 0:
            return 0.0

        # Compute E_s: average initial mastery
        E_s = np.mean(list(self.initial_skill_mastery.values()))

        # Compute E_e: average final mastery
        E_e = np.mean(list(self.skill_mastery.values()))

        # E_sup: superior level (perfect mastery)
        E_sup = 1.0

        # Avoid division by zero
        if E_sup - E_s < 1e-6:
            return 1.0 if E_e >= E_sup else 0.0

        # Terminal learning effect
        E_p = (E_e - E_s) / (E_sup - E_s)

        # Clip to [0, 1]
        E_p = np.clip(E_p, 0.0, 1.0)

        return E_p

    def is_done(self):
        """Check if episode is complete"""
        return self.current_step >= self.max_steps

    def get_statistics(self):
        """
        Get episode statistics

        Returns:
            Dictionary with statistics
        """
        if len(self.practice_history) == 0:
            return {
                'avg_correctness': 0.0,
                'num_practices': 0,
                'num_learning_items': 0,
                'mastery_rate': 0.0
            }

        correctness_list = [p['correctness'] for p in self.practice_history]
        avg_correctness = np.mean(correctness_list)

        num_practices = len(self.practice_history)
        num_learning_items = len(self.learning_history)

        mastered_skills = sum(1 for m in self.skill_mastery.values() if m >= self.config.success_threshold)
        mastery_rate = mastered_skills / max(1, len(self.skill_mastery))

        return {
            'avg_correctness': avg_correctness,
            'num_practices': num_practices,
            'num_learning_items': num_learning_items,
            'mastery_rate': mastery_rate,
            'episode_reward': self.compute_episode_reward()
        }
