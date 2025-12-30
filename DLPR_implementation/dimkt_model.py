import torch
import torch.nn as nn
import torch.nn.functional as F


class DIMKT(nn.Module):
    """
    Difficulty-based Deep Knowledge Tracing Model
    PyTorch implementation based on DIMKT paper
    """

    def __init__(self, num_questions, num_skills, num_difficulties, hidden_size, dropout=0.2, hgnn_embedding=None):
        """
        Args:
            num_questions: Number of unique questions
            num_skills: Number of unique skills/concepts
            num_difficulties: Number of difficulty levels
            hidden_size: Hidden dimension size
            dropout: Dropout rate
            hgnn_embedding: Optional HGNN_Embedding module for difficulty-aware embeddings
        """
        super(DIMKT, self).__init__()

        self.num_questions = num_questions
        self.num_skills = num_skills
        self.num_difficulties = num_difficulties
        self.hidden_size = hidden_size
        self.hgnn_embedding = hgnn_embedding

        # Embeddings for input (use HGNN if provided)
        if hgnn_embedding is None:
            self.question_embed = nn.Embedding(num_questions + 1, hidden_size, padding_idx=0)
        else:
            self.question_embed = None

        self.skill_embed = nn.Embedding(num_skills + 1, hidden_size, padding_idx=0)
        self.difficulty_embed = nn.Embedding(num_difficulties + 1, hidden_size, padding_idx=0)
        self.answer_embed = nn.Embedding(2, hidden_size)

        # Input fusion layer
        self.input_fusion = nn.Linear(hidden_size * 3, hidden_size)

        # Target fusion layer
        self.target_fusion = nn.Linear(hidden_size * 3, hidden_size)

        # Knowledge state
        self.knowledge_state = nn.Parameter(torch.randn(1, hidden_size))

        # Gates for knowledge update
        self.learn_gate_w = nn.Linear(hidden_size, hidden_size)
        self.learn_content_w = nn.Linear(hidden_size, hidden_size)

        self.output_gate_w = nn.Linear(hidden_size * 2, hidden_size)
        self.output_content_w = nn.Linear(hidden_size * 2, hidden_size)

        self.update_gate_w = nn.Linear(hidden_size * 4, hidden_size)

        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

    def forward(self, question_ids, skill_ids, difficulties, correctness, lengths=None):
        """
        Forward pass

        Args:
            question_ids: (batch_size, seq_len)
            skill_ids: (batch_size, seq_len)
            difficulties: (batch_size, seq_len)
            correctness: (batch_size, seq_len)
            lengths: (batch_size,) actual sequence lengths

        Returns:
            predictions: (batch_size, seq_len) predicted probabilities
            knowledge_states: (batch_size, seq_len, hidden_size) knowledge states
        """
        batch_size, seq_len = question_ids.shape
        device = question_ids.device

        # Embed inputs
        if self.hgnn_embedding is not None:
            # Use HGNN difficulty-aware embeddings
            q_embed = self.hgnn_embedding(question_ids.view(-1), difficulties.view(-1).float())
            q_embed = q_embed.view(batch_size, seq_len, -1)
        else:
            q_embed = self.question_embed(question_ids)

        s_embed = self.skill_embed(skill_ids)
        d_embed = self.difficulty_embed(difficulties)
        a_embed = self.answer_embed(correctness.long())

        # Fuse input embeddings for current state
        input_embed = torch.cat([q_embed, s_embed, d_embed], dim=-1)
        input_embed = self.input_fusion(input_embed)  # (batch, seq_len, hidden)

        # Target embeddings for next prediction
        target_embed = torch.cat([q_embed, s_embed, d_embed], dim=-1)
        target_embed = self.target_fusion(target_embed)

        # Initialize knowledge state
        knowledge = self.knowledge_state.expand(batch_size, -1)  # (batch, hidden)

        # Store outputs
        predictions = []
        knowledge_states = []

        # Process sequence step by step
        for t in range(seq_len):
            # Current input at time t
            q_t = input_embed[:, t, :]  # (batch, hidden)
            d_t = d_embed[:, t, :]
            a_t = a_embed[:, t, :]
            s_t = s_embed[:, t, :]

            # Learning gate: what to learn from current interaction
            learn_input = knowledge - q_t  # Gap between knowledge and question
            learn_gate = torch.sigmoid(self.learn_gate_w(learn_input))
            learn_content = torch.tanh(self.learn_content_w(learn_input))
            learn_content = self.dropout(learn_content)
            learned = learn_gate * learn_content

            # Output gate: combine learned knowledge with answer
            output_input = torch.cat([learned, a_t], dim=-1)
            output_gate = torch.sigmoid(self.output_gate_w(output_input))
            output_content = torch.tanh(self.output_content_w(output_input))
            output = output_gate * output_content

            # Update gate: decide how much to update knowledge
            update_input = torch.cat([knowledge, a_t, s_t, d_t], dim=-1)
            update_gate = torch.sigmoid(self.update_gate_w(update_input))

            # Update knowledge state
            knowledge = update_gate * knowledge + (1 - update_gate) * output

            # Make prediction for next step using updated knowledge
            target_t = target_embed[:, t, :]
            pred_t = torch.sigmoid(torch.sum(knowledge * target_t, dim=-1))  # (batch,)

            predictions.append(pred_t)
            knowledge_states.append(knowledge)

        # Stack outputs
        predictions = torch.stack(predictions, dim=1)  # (batch, seq_len)
        knowledge_states = torch.stack(knowledge_states, dim=1)  # (batch, seq_len, hidden)

        return predictions, knowledge_states

    def get_knowledge_state(self, question_ids, skill_ids, difficulties, correctness):
        """
        Get final knowledge state after processing sequence

        Args:
            question_ids: (batch_size, seq_len)
            skill_ids: (batch_size, seq_len)
            difficulties: (batch_size, seq_len)
            correctness: (batch_size, seq_len)

        Returns:
            Final knowledge state: (batch_size, hidden_size)
        """
        with torch.no_grad():
            _, knowledge_states = self.forward(question_ids, skill_ids, difficulties, correctness)
            # Return last knowledge state
            return knowledge_states[:, -1, :]

    def compute_loss(self, predictions, targets, masks):
        """
        Compute binary cross-entropy loss with masking

        Args:
            predictions: (batch_size, seq_len) predicted probabilities
            targets: (batch_size, seq_len) target labels
            masks: (batch_size, seq_len) mask for valid positions

        Returns:
            loss: Scalar loss value
        """
        # BCE loss
        loss = F.binary_cross_entropy(predictions, targets, reduction='none')

        # Apply mask
        loss = loss * masks

        # Average over valid positions
        loss = loss.sum() / masks.sum()

        return loss


class DKT(nn.Module):
    """
    Standard Deep Knowledge Tracing (without difficulty modeling)
    Used as simulator for learning item recommendation
    """

    def __init__(self, num_skills, hidden_size, num_layers=1, dropout=0.2):
        """
        Args:
            num_skills: Number of unique skills
            hidden_size: Hidden dimension size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(DKT, self).__init__()

        self.num_skills = num_skills
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Input embedding: skill * 2 (skill + correctness)
        self.input_embed = nn.Embedding(num_skills * 2 + 1, hidden_size, padding_idx=0)

        # LSTM for knowledge tracing
        self.lstm = nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Output layer
        self.output_layer = nn.Linear(hidden_size, num_skills)

        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

    def forward(self, skill_ids, correctness, lengths=None):
        """
        Forward pass

        Args:
            skill_ids: (batch_size, seq_len)
            correctness: (batch_size, seq_len)
            lengths: (batch_size,) actual sequence lengths

        Returns:
            predictions: (batch_size, seq_len, num_skills) predicted probabilities
            hidden_states: Final hidden state
        """
        batch_size, seq_len = skill_ids.shape

        # Create input: skill_id + num_skills * correctness
        inputs = skill_ids + self.num_skills * correctness.long()
        inputs = inputs.clamp(0, self.num_skills * 2)

        # Embed inputs
        x = self.input_embed(inputs)  # (batch, seq_len, hidden)
        x = self.dropout(x)

        # LSTM forward
        if lengths is not None:
            # Pack padded sequence
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            lstm_out, (h_n, c_n) = self.lstm(x)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        else:
            lstm_out, (h_n, c_n) = self.lstm(x)

        # Predict for all skills
        predictions = self.output_layer(lstm_out)  # (batch, seq_len, num_skills)
        predictions = torch.sigmoid(predictions)

        return predictions, h_n

    def predict_skill(self, skill_ids, correctness, target_skill_ids, lengths=None):
        """
        Predict specific skills

        Args:
            skill_ids: (batch_size, seq_len)
            correctness: (batch_size, seq_len)
            target_skill_ids: (batch_size, seq_len) target skills to predict
            lengths: (batch_size,) actual sequence lengths

        Returns:
            predictions: (batch_size, seq_len) predicted probabilities for target skills
        """
        predictions, _ = self.forward(skill_ids, correctness, lengths)

        # Gather predictions for target skills
        batch_size, seq_len, _ = predictions.shape
        target_skill_ids = target_skill_ids.unsqueeze(-1)  # (batch, seq_len, 1)
        target_preds = torch.gather(predictions, 2, target_skill_ids).squeeze(-1)

        return target_preds

    def compute_loss(self, predictions, target_skill_ids, targets, masks):
        """
        Compute loss for specific target skills

        Args:
            predictions: (batch_size, seq_len, num_skills) predicted probabilities
            target_skill_ids: (batch_size, seq_len) target skill indices
            targets: (batch_size, seq_len) target labels
            masks: (batch_size, seq_len) mask for valid positions

        Returns:
            loss: Scalar loss value
        """
        # Gather predictions for target skills
        batch_size, seq_len, _ = predictions.shape
        target_skill_ids = target_skill_ids.unsqueeze(-1)  # (batch, seq_len, 1)
        target_preds = torch.gather(predictions, 2, target_skill_ids).squeeze(-1)

        # BCE loss
        loss = F.binary_cross_entropy(target_preds, targets, reduction='none')

        # Apply mask
        loss = loss * masks

        # Average over valid positions
        loss = loss.sum() / (masks.sum() + 1e-8)

        return loss
