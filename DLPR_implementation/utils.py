import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class KTDataset(Dataset):
    """Dataset for knowledge tracing"""

    def __init__(self, sequences, max_length=100):
        """
        Args:
            sequences: List of student sequences
            max_length: Maximum sequence length for padding
        """
        self.sequences = sequences
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        return {
            'question_ids': seq['question_ids'],
            'skill_ids': seq['skill_ids'],
            'correctness': seq['correctness'],
            'difficulty': seq['difficulty'],
            'length': seq['length']
        }


def load_data(data_path, train_ratio=0.7, val_ratio=0.15):
    """
    Load and preprocess dataset

    Args:
        data_path: Path to .npz file
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data

    Returns:
        train_data, val_data, test_data, metadata
    """
    print(f"Loading data from {data_path}...")
    data = np.load(data_path, allow_pickle=True)

    question_ids = data['question_id']
    skill_ids = data['skill']
    correctness = data['y']
    real_lengths = data['real_len']

    num_students = len(question_ids)
    num_questions = max([max(q) for q in question_ids]) + 1
    num_skills = max([max(s) for s in skill_ids]) + 1

    print(f"Number of students: {num_students}")
    print(f"Number of questions: {num_questions}")
    print(f"Number of skills: {num_skills}")

    # Compute difficulty for each question based on error rate
    question_error_rates = compute_question_difficulty(question_ids, correctness, num_questions)

    # Build sequences
    sequences = []
    for i in range(num_students):
        seq_len = int(real_lengths[i])
        if seq_len < 3:  # Skip too short sequences
            continue

        q_seq = np.array(question_ids[i][:seq_len], dtype=np.int64)
        s_seq = np.array(skill_ids[i][:seq_len], dtype=np.int64)
        c_seq = np.array(correctness[i][:seq_len], dtype=np.float32)

        # Get difficulty for each question
        d_seq = np.array([question_error_rates[q] for q in q_seq], dtype=np.float32)

        sequences.append({
            'question_ids': q_seq,
            'skill_ids': s_seq,
            'correctness': c_seq,
            'difficulty': d_seq,
            'length': seq_len
        })

    # Split data
    num_seqs = len(sequences)
    indices = np.random.permutation(num_seqs)

    train_end = int(num_seqs * train_ratio)
    val_end = int(num_seqs * (train_ratio + val_ratio))

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    train_data = [sequences[i] for i in train_indices]
    val_data = [sequences[i] for i in val_indices]
    test_data = [sequences[i] for i in test_indices]

    metadata = {
        'num_questions': num_questions,
        'num_skills': num_skills,
        'question_error_rates': question_error_rates,
        'train_size': len(train_data),
        'val_size': len(val_data),
        'test_size': len(test_data)
    }

    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

    return train_data, val_data, test_data, metadata


def compute_question_difficulty(question_ids, correctness, num_questions):
    """
    Compute difficulty for each question based on error rate
    Difficulty = error_rate * lambda, discretized into levels

    Args:
        question_ids: List of question sequences
        correctness: List of correctness sequences
        num_questions: Total number of questions

    Returns:
        Array of difficulty values for each question
    """
    question_counts = np.zeros(num_questions)
    question_errors = np.zeros(num_questions)

    for q_seq, c_seq in zip(question_ids, correctness):
        for q, c in zip(q_seq, c_seq):
            if q < num_questions:
                question_counts[q] += 1
                question_errors[q] += (1 - c)

    # Compute error rate with smoothing
    error_rates = np.zeros(num_questions)
    for q in range(num_questions):
        if question_counts[q] > 0:
            # Laplace smoothing
            error_rates[q] = (question_errors[q] + 1) / (question_counts[q] + 2)
        else:
            error_rates[q] = 0.5  # Default to medium difficulty

    # Scale to [0, 50] and discretize
    difficulties = np.clip(error_rates * 50, 0, 49).astype(np.int64)

    return difficulties


def collate_fn(batch, max_length=100):
    """
    Collate function for DataLoader with padding

    Args:
        batch: List of sequences
        max_length: Maximum sequence length

    Returns:
        Padded batch dictionary
    """
    batch_size = len(batch)

    # Find max length in this batch
    max_len = min(max([item['length'] for item in batch]), max_length)

    # Initialize padded arrays
    question_ids = np.zeros((batch_size, max_len), dtype=np.int64)
    skill_ids = np.zeros((batch_size, max_len), dtype=np.int64)
    correctness = np.zeros((batch_size, max_len), dtype=np.float32)
    difficulty = np.zeros((batch_size, max_len), dtype=np.float32)
    lengths = np.zeros(batch_size, dtype=np.int64)
    masks = np.zeros((batch_size, max_len), dtype=np.float32)

    for i, item in enumerate(batch):
        seq_len = min(item['length'], max_len)
        question_ids[i, :seq_len] = item['question_ids'][:seq_len]
        skill_ids[i, :seq_len] = item['skill_ids'][:seq_len]
        correctness[i, :seq_len] = item['correctness'][:seq_len]
        difficulty[i, :seq_len] = item['difficulty'][:seq_len]
        lengths[i] = seq_len
        masks[i, :seq_len] = 1.0

    return {
        'question_ids': torch.LongTensor(question_ids),
        'skill_ids': torch.LongTensor(skill_ids),
        'correctness': torch.FloatTensor(correctness),
        'difficulty': torch.FloatTensor(difficulty),
        'lengths': torch.LongTensor(lengths),
        'masks': torch.FloatTensor(masks)
    }


def create_dataloader(sequences, batch_size=32, max_length=100, shuffle=True):
    """
    Create DataLoader for sequences

    Args:
        sequences: List of sequences
        batch_size: Batch size
        max_length: Maximum sequence length
        shuffle: Whether to shuffle

    Returns:
        DataLoader
    """
    dataset = KTDataset(sequences, max_length)

    def collate_wrapper(batch):
        return collate_fn(batch, max_length)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_wrapper,
        num_workers=0
    )


def compute_accuracy(predictions, targets, masks):
    """
    Compute accuracy with masking

    Args:
        predictions: Predicted probabilities (batch_size, seq_len)
        targets: Target labels (batch_size, seq_len)
        masks: Masks (batch_size, seq_len)

    Returns:
        Accuracy
    """
    pred_labels = (predictions >= 0.5).float()
    correct = (pred_labels == targets).float() * masks
    accuracy = correct.sum() / masks.sum()
    return accuracy.item()


def compute_auc(predictions, targets, masks):
    """
    Compute AUC with masking

    Args:
        predictions: Predicted probabilities (batch_size, seq_len)
        targets: Target labels (batch_size, seq_len)
        masks: Masks (batch_size, seq_len)

    Returns:
        AUC score
    """
    from sklearn.metrics import roc_auc_score

    predictions = predictions.detach().cpu().numpy().flatten()
    targets = targets.detach().cpu().numpy().flatten()
    masks = masks.detach().cpu().numpy().flatten()

    # Filter by mask
    valid_indices = masks > 0
    predictions = predictions[valid_indices]
    targets = targets[valid_indices]

    if len(np.unique(targets)) < 2:
        return 0.5  # Cannot compute AUC with single class

    try:
        auc = roc_auc_score(targets, predictions)
    except:
        auc = 0.5

    return auc


def ensure_dir(directory):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)


def save_checkpoint(model, optimizer, epoch, path):
    """Save model checkpoint"""
    ensure_dir(os.path.dirname(path))
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model, optimizer, path):
    """Load model checkpoint"""
    if not os.path.exists(path):
        print(f"Checkpoint not found at {path}")
        return 0

    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    print(f"Checkpoint loaded from {path}, epoch {epoch}")
    return epoch
