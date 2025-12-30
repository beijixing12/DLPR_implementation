import torch
import numpy as np
import os

class Config:
    """Configuration for DLPR implementation"""

    def __init__(self, dataset_name='assist09'):
        self.dataset_name = dataset_name
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Dataset paths - use absolute path relative to this file's location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(script_dir, '..', 'dataset')
        self.data_path = os.path.join(self.data_dir, f'{dataset_name}.npz')

        # Dataset-specific parameters
        if dataset_name == 'assist09':
            self.num_questions = 17751
            self.num_skills = 123
            self.num_learning_items = 123  # Use skills as learning items
        elif dataset_name == 'assist12':
            self.num_questions = 53091
            self.num_skills = 265
            self.num_learning_items = 265
        elif dataset_name == 'OLI':
            self.num_questions = 8000
            self.num_skills = 200
            self.num_learning_items = 200
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        # Difficulty parameters
        self.num_difficulty_levels = 50
        self.lambda_difficulty = 50  # Scaling factor for difficulty computation

        # DIMKT parameters
        self.dimkt_hidden_size = 128
        self.dimkt_embedding_size = 128
        self.dimkt_dropout = 0.2
        self.dimkt_learning_rate = 0.001
        self.dimkt_batch_size = 64
        self.dimkt_epochs = 5

        # Hierarchical Graph parameters
        self.hgnn_hidden_size = 128
        self.hgnn_num_layers = 2
        self.hgnn_dropout = 0.1
        self.graph_neighbor_size = 10

        # High-level agent (L-Agent) parameters
        self.l_agent_hidden_size = 256
        self.l_agent_learning_rate = 0.0003
        self.l_agent_gamma = 0.99  # Discount factor
        self.l_agent_gae_lambda = 0.95  # GAE lambda
        self.l_agent_clip_epsilon = 0.2  # PPO clipping
        self.l_agent_value_coef = 0.5
        self.l_agent_entropy_coef = 0.01
        self.l_agent_max_grad_norm = 0.5
        self.l_agent_ppo_epochs = 4

        # Low-level agent (P-Agent) parameters
        self.p_agent_hidden_size = 256
        self.p_agent_learning_rate = 0.0003
        self.p_agent_gamma = 0.99
        self.p_agent_internal_reward_weight = 0.3  # Weight for internal reward
        self.p_agent_external_reward_weight = 0.7  # Weight for external reward
        self.p_agent_max_grad_norm = 0.5

        # P-Agent reward design parameters (Eq.12-14)
        self.p_agent_difficulty_jump_penalty = 0.5  # Alpha for difficulty jump penalty
        self.p_agent_knowledge_gain_threshold = 0.1  # Threshold for knowledge gain reward

        # Initial Difficulty Control parameters
        self.initial_difficulty_temperature = 1.0
        self.initial_difficulty_topk = 20

        # Practice Tolerance Control parameters
        self.min_practice_tolerance = 1
        self.max_practice_tolerance = 10
        self.tolerance_mlp_hidden = 128

        # Environment parameters
        self.max_sequence_length = 100
        self.max_steps_per_episode = 50
        self.success_threshold = 0.7  # Mastery threshold

        # Training parameters
        self.num_episodes = 100
        self.batch_size = 32
        self.buffer_size = 10000
        self.eval_interval = 20
        self.save_interval = 50
        self.log_interval = 10

        # Checkpoint and results directories
        self.checkpoint_dir = './checkpoints'
        self.result_dir = './results'
        self.log_dir = './logs'

        # Random seed
        self.seed = 42

    def set_seed(self):
        """Set random seed for reproducibility"""
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)

    def __str__(self):
        """String representation of config"""
        config_str = "DLPR Configuration:\n"
        config_str += f"  Dataset: {self.dataset_name}\n"
        config_str += f"  Device: {self.device}\n"
        config_str += f"  Num Questions: {self.num_questions}\n"
        config_str += f"  Num Skills: {self.num_skills}\n"
        config_str += f"  Num Learning Items: {self.num_learning_items}\n"
        config_str += f"  Difficulty Levels: {self.num_difficulty_levels}\n"
        return config_str
