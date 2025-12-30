import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class HierarchicalGraph:
    """
    Hierarchical Graph structure for DLPR
    Two-level graph: learning items (skills) and practice items (questions)
    """

    def __init__(self, num_learning_items, num_practice_items, skill_to_questions):
        """
        Args:
            num_learning_items: Number of learning items (skills)
            num_practice_items: Number of practice items (questions)
            skill_to_questions: Dictionary mapping skill_id to list of question_ids
        """
        self.num_learning_items = num_learning_items
        self.num_practice_items = num_practice_items
        self.skill_to_questions = skill_to_questions

        # Build adjacency structures
        self._build_adjacency()

    def _build_adjacency(self):
        """Build adjacency structures for hierarchical graph"""
        # Learning item adjacency (skill-skill based on shared questions)
        self.learning_adj = self._build_learning_adjacency()

        # Practice item adjacency (question-question based on shared skills)
        self.practice_adj = self._build_practice_adjacency()

        # Cross-level adjacency (skill-question)
        self.cross_level_adj = self._build_cross_level_adjacency()

    def _build_learning_adjacency(self):
        """Build adjacency matrix for learning items (skills)"""
        adj = torch.zeros(self.num_learning_items, self.num_learning_items)

        # Skills are connected if they share questions
        for skill_i in range(self.num_learning_items):
            if skill_i not in self.skill_to_questions:
                continue
            questions_i = set(self.skill_to_questions[skill_i])

            for skill_j in range(self.num_learning_items):
                if skill_j not in self.skill_to_questions or skill_i == skill_j:
                    continue
                questions_j = set(self.skill_to_questions[skill_j])

                # Jaccard similarity
                intersection = len(questions_i & questions_j)
                union = len(questions_i | questions_j)
                if union > 0:
                    adj[skill_i, skill_j] = intersection / union

        return adj

    def _build_practice_adjacency(self):
        """Build adjacency matrix for practice items (questions) - using dictionary for memory efficiency"""
        # Question to skill mapping (inverse of skill_to_questions)
        question_to_skills = {}
        for skill, questions in self.skill_to_questions.items():
            for q in questions:
                if q not in question_to_skills:
                    question_to_skills[q] = []
                question_to_skills[q].append(skill)

        # Use dictionary to store only non-zero entries (sparse representation)
        adj = {}

        # Build only for questions that actually exist in the data
        actual_questions = list(question_to_skills.keys())

        # For memory efficiency, only store k nearest neighbors per question
        k = 50

        for q_i in actual_questions:
            skills_i = set(question_to_skills[q_i])
            similarities = []

            for q_j in actual_questions:
                if q_i == q_j:
                    continue
                skills_j = set(question_to_skills[q_j])

                # Jaccard similarity
                intersection = len(skills_i & skills_j)
                union = len(skills_i | skills_j)
                if union > 0:
                    sim = intersection / union
                    similarities.append((q_j, sim))

            # Keep only top-k
            similarities.sort(key=lambda x: x[1], reverse=True)
            adj[q_i] = {q: sim for q, sim in similarities[:k]}

        return adj

    def _build_cross_level_adjacency(self):
        """Build adjacency matrix between skills and questions - using dictionary"""
        # Store as dictionary: skill -> list of questions
        adj = {}
        for skill, questions in self.skill_to_questions.items():
            adj[skill] = set(questions)

        return adj

    def get_learning_neighbors(self, skill_id, k=10):
        """Get top-k neighboring learning items"""
        if skill_id >= self.num_learning_items:
            return []

        similarities = self.learning_adj[skill_id]
        topk_values, topk_indices = torch.topk(similarities, min(k, self.num_learning_items))

        # Filter out zero similarities
        neighbors = []
        for idx, val in zip(topk_indices, topk_values):
            if val > 0 and idx != skill_id:
                neighbors.append(idx.item())

        return neighbors

    def get_practice_neighbors(self, question_id, k=10):
        """Get top-k neighboring practice items"""
        if question_id not in self.practice_adj:
            return []

        # Get neighbors from sparse adjacency dictionary
        neighbors_dict = self.practice_adj[question_id]
        neighbors = sorted(neighbors_dict.items(), key=lambda x: x[1], reverse=True)[:k]

        return [n[0] for n in neighbors]

    def get_practice_items_for_skill(self, skill_id):
        """Get all practice items (questions) for a given skill"""
        if skill_id in self.skill_to_questions:
            return self.skill_to_questions[skill_id]
        return []


class GraphConvolution(nn.Module):
    """Graph Convolution Layer"""

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        """
        Args:
            x: (num_nodes, in_features)
            adj: (num_nodes, num_nodes) adjacency matrix

        Returns:
            output: (num_nodes, out_features)
        """
        # Normalize adjacency matrix
        adj = self._normalize_adj(adj)

        # Graph convolution: A * X * W
        support = torch.mm(x, self.weight)
        output = torch.mm(adj, support)

        if self.bias is not None:
            output = output + self.bias

        return output

    def _normalize_adj(self, adj):
        """Normalize adjacency matrix with self-loops"""
        # Add self-loops
        adj = adj + torch.eye(adj.size(0), device=adj.device)

        # Degree matrix
        degree = adj.sum(1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.

        # Symmetric normalization
        degree_mat_inv_sqrt = torch.diag(degree_inv_sqrt)
        adj_normalized = torch.mm(torch.mm(degree_mat_inv_sqrt, adj), degree_mat_inv_sqrt)

        return adj_normalized


class HGNN_Embedding(nn.Module):
    """
    Difficulty-aware embedding module implementing Eq.3-5 from paper
    Combines ID embedding, difficulty embedding, and neighbor aggregation
    """
    def __init__(self, num_items, embed_dim, difficulty_dim=16):
        super(HGNN_Embedding, self).__init__()
        self.num_items = num_items
        self.embed_dim = embed_dim

        # ID embedding (Eq.3)
        self.id_embedding = nn.Embedding(num_items, embed_dim)

        # Difficulty embedding (Eq.4)
        self.difficulty_embedding = nn.Linear(1, difficulty_dim)

        # Linear mapping for combining ID and difficulty
        self.combine_linear = nn.Linear(embed_dim + difficulty_dim, embed_dim)

    def forward(self, item_ids, difficulties, adj_matrix=None):
        """
        Args:
            item_ids: (batch_size,) or (num_items,) item IDs
            difficulties: (batch_size,) or (num_items,) difficulty values
            adj_matrix: (num_items, num_items) adjacency matrix for neighbor aggregation

        Returns:
            embeddings: (batch_size, embed_dim) or (num_items, embed_dim) difficulty-aware embeddings
        """
        # Eq.3: ID embedding
        id_emb = self.id_embedding(item_ids)

        # Eq.4: Difficulty embedding
        if difficulties.dim() == 1:
            difficulties = difficulties.unsqueeze(-1)
        diff_emb = self.difficulty_embedding(difficulties)

        # Combine ID and difficulty embeddings
        combined = torch.cat([id_emb, diff_emb], dim=-1)
        x_p = self.combine_linear(combined)
        x_p = torch.tanh(x_p)

        # Eq.5: Neighbor mean aggregation
        if adj_matrix is not None:
            # Normalize adjacency matrix (row-wise)
            row_sum = adj_matrix.sum(dim=1, keepdim=True)
            row_sum = torch.where(row_sum > 0, row_sum, torch.ones_like(row_sum))
            adj_normalized = adj_matrix / row_sum

            # Aggregate neighbor embeddings
            if item_ids.dim() == 0 or len(item_ids) == adj_matrix.size(0):
                # Full batch case
                x_p = torch.matmul(adj_normalized, x_p)
            else:
                # Partial batch case - gather relevant rows
                adj_subset = adj_normalized[item_ids]
                neighbor_embs = self.id_embedding.weight
                x_p = torch.matmul(adj_subset, neighbor_embs)

        return x_p


class HierarchicalGNN(nn.Module):
    """
    Hierarchical Graph Neural Network
    Processes both learning-level and practice-level graphs
    """

    def __init__(self, input_size, hidden_size, num_layers=2, dropout=0.1):
        """
        Args:
            input_size: Input feature dimension
            hidden_size: Hidden dimension
            num_layers: Number of GNN layers
            dropout: Dropout rate
        """
        super(HierarchicalGNN, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout
        self.hidden_size = hidden_size

        # GCN layers for learning items
        self.learning_gcn_layers = nn.ModuleList()
        self.learning_gcn_layers.append(GraphConvolution(input_size, hidden_size))
        for _ in range(num_layers - 1):
            self.learning_gcn_layers.append(GraphConvolution(hidden_size, hidden_size))

        # GCN layers for practice items
        self.practice_gcn_layers = nn.ModuleList()
        self.practice_gcn_layers.append(GraphConvolution(input_size, hidden_size))
        for _ in range(num_layers - 1):
            self.practice_gcn_layers.append(GraphConvolution(hidden_size, hidden_size))

        # Cross-level attention
        self.cross_attention = nn.MultiheadAttention(hidden_size, num_heads=4, dropout=dropout)

        # Layer normalization
        self.learning_layer_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_layers)])
        self.practice_layer_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_layers)])

        # Difficulty fusion projection for practice items
        self.difficulty_projection = nn.Sequential(
            nn.Linear(hidden_size + 1, hidden_size),
            nn.Tanh()
        )

    def forward(self, learning_features, practice_features, learning_adj, practice_adj,
                question_difficulties=None, cross_adj=None):
        """
        Forward pass through hierarchical GNN

        Args:
            learning_features: (num_learning_items, input_size)
            practice_features: (num_practice_items, input_size)
            learning_adj: (num_learning_items, num_learning_items)
            practice_adj: (num_practice_items, num_practice_items)
            question_difficulties: (num_practice_items,) difficulty values for fusion
            cross_adj: (num_learning_items, num_practice_items) optional

        Returns:
            learning_embeddings: (num_learning_items, hidden_size)
            practice_embeddings: (num_practice_items, hidden_size)
        """
        # Process learning items
        h_learning = learning_features
        for i, gcn_layer in enumerate(self.learning_gcn_layers):
            h_learning = gcn_layer(h_learning, learning_adj)
            h_learning = self.learning_layer_norms[i](h_learning)
            h_learning = F.relu(h_learning)
            h_learning = F.dropout(h_learning, p=self.dropout, training=self.training)

        # Process practice items
        h_practice = practice_features
        for i, gcn_layer in enumerate(self.practice_gcn_layers):
            h_practice = gcn_layer(h_practice, practice_adj)
            h_practice = self.practice_layer_norms[i](h_practice)
            h_practice = F.relu(h_practice)
            h_practice = F.dropout(h_practice, p=self.dropout, training=self.training)

        # Fuse difficulty information into practice embeddings
        if question_difficulties is not None:
            if isinstance(question_difficulties, np.ndarray):
                question_difficulties = torch.from_numpy(question_difficulties).float()
            if question_difficulties.device != h_practice.device:
                question_difficulties = question_difficulties.to(h_practice.device)

            # Normalize difficulties to [0, 1]
            diff_normalized = question_difficulties / 50.0
            if diff_normalized.dim() == 1:
                diff_normalized = diff_normalized.unsqueeze(-1)

            # Concatenate and project
            h_practice_with_diff = torch.cat([h_practice, diff_normalized], dim=-1)
            h_practice = self.difficulty_projection(h_practice_with_diff)

        # Cross-level attention (optional)
        if cross_adj is not None:
            # Use cross-adjacency to enhance embeddings
            h_learning_enhanced, _ = self.cross_attention(
                h_learning.unsqueeze(0),  # (1, num_learning, hidden)
                h_practice.unsqueeze(0),  # (1, num_practice, hidden)
                h_practice.unsqueeze(0)
            )
            h_learning = h_learning + h_learning_enhanced.squeeze(0)

        return h_learning, h_practice


def build_hierarchical_graph_from_data(train_data, num_skills, num_questions):
    """
    Build hierarchical graph from training data

    Args:
        train_data: List of training sequences
        num_skills: Number of skills
        num_questions: Number of questions

    Returns:
        HierarchicalGraph object
    """
    # Build skill to questions mapping
    skill_to_questions = {i: [] for i in range(num_skills)}

    for seq in train_data:
        skill_ids = seq['skill_ids']
        question_ids = seq['question_ids']

        for skill, question in zip(skill_ids, question_ids):
            if question not in skill_to_questions[skill]:
                skill_to_questions[skill].append(int(question))

    # Convert lists to sorted lists
    for skill in skill_to_questions:
        skill_to_questions[skill] = sorted(list(set(skill_to_questions[skill])))

    return HierarchicalGraph(num_skills, num_questions, skill_to_questions)
