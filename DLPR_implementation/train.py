import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import json

from config import Config
from utils import (
    load_data, create_dataloader, compute_accuracy, compute_auc,
    ensure_dir, save_checkpoint, load_checkpoint
)
from dimkt_model import DIMKT, DKT
from hierarchical_graph import build_hierarchical_graph_from_data, HierarchicalGNN
from environment import LearningEnvironment
from communication import AgentCommunication
from high_level_agent import LearningAgent, LearningBuffer, StateEncoder
from low_level_agent import PracticeAgent, PracticeBuffer


def train_simulator(config, train_data, val_data, model_type='dimkt'):
    """
    Train knowledge tracing simulator (DIMKT or DKT)

    Args:
        config: Configuration
        train_data: Training data
        val_data: Validation data
        model_type: 'dimkt' or 'dkt'

    Returns:
        Trained model
    """
    print(f"\nTraining {model_type.upper()} simulator...")

    if model_type == 'dimkt':
        model = DIMKT(
            num_questions=config.num_questions,
            num_skills=config.num_skills,
            num_difficulties=config.num_difficulty_levels,
            hidden_size=config.dimkt_hidden_size,
            dropout=config.dimkt_dropout
        ).to(config.device)
    else:  # dkt
        model = DKT(
            num_skills=config.num_skills,
            hidden_size=config.dimkt_hidden_size,
            dropout=config.dimkt_dropout
        ).to(config.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.dimkt_learning_rate)

    train_loader = create_dataloader(
        train_data, batch_size=config.dimkt_batch_size, max_length=config.max_sequence_length, shuffle=True
    )
    val_loader = create_dataloader(
        val_data, batch_size=config.dimkt_batch_size, max_length=config.max_sequence_length, shuffle=False
    )

    best_auc = 0.0

    for epoch in range(config.dimkt_epochs):
        model.train()
        train_loss = 0.0
        train_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.dimkt_epochs}"):
            question_ids = batch['question_ids'].to(config.device)
            skill_ids = batch['skill_ids'].to(config.device)
            correctness = batch['correctness'].to(config.device)
            difficulty = batch['difficulty'].long().to(config.device)
            masks = batch['masks'].to(config.device)
            lengths = batch['lengths']

            # Shift for prediction (predict t+1 from t)
            input_correctness = correctness[:, :-1]
            target_correctness = correctness[:, 1:]
            input_masks = masks[:, :-1]
            target_masks = masks[:, 1:]

            optimizer.zero_grad()

            if model_type == 'dimkt':
                predictions, _ = model(
                    question_ids[:, :-1], skill_ids[:, :-1],
                    difficulty[:, :-1], input_correctness, lengths - 1
                )
                loss = model.compute_loss(predictions, target_correctness, target_masks)
            else:  # dkt
                target_skill_ids = skill_ids[:, 1:]
                predictions, _ = model(skill_ids[:, :-1], input_correctness, lengths - 1)
                loss = model.compute_loss(predictions, target_skill_ids, target_correctness, target_masks)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1

        avg_train_loss = train_loss / train_batches

        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        all_preds = []
        all_targets = []
        all_masks = []

        with torch.no_grad():
            for batch in val_loader:
                question_ids = batch['question_ids'].to(config.device)
                skill_ids = batch['skill_ids'].to(config.device)
                correctness = batch['correctness'].to(config.device)
                difficulty = batch['difficulty'].long().to(config.device)
                masks = batch['masks'].to(config.device)
                lengths = batch['lengths']

                input_correctness = correctness[:, :-1]
                target_correctness = correctness[:, 1:]
                target_masks = masks[:, 1:]

                if model_type == 'dimkt':
                    predictions, _ = model(
                        question_ids[:, :-1], skill_ids[:, :-1],
                        difficulty[:, :-1], input_correctness, lengths - 1
                    )
                    loss = model.compute_loss(predictions, target_correctness, target_masks)
                else:
                    target_skill_ids = skill_ids[:, 1:]
                    predictions, _ = model(skill_ids[:, :-1], input_correctness, lengths - 1)
                    # Get predictions for target skills
                    batch_size, seq_len, _ = predictions.shape
                    target_skill_ids_expanded = target_skill_ids.unsqueeze(-1)
                    predictions = torch.gather(predictions, 2, target_skill_ids_expanded).squeeze(-1)
                    loss = ((predictions - target_correctness) ** 2 * target_masks).sum() / target_masks.sum()

                val_loss += loss.item()
                val_batches += 1

                all_preds.append(predictions)
                all_targets.append(target_correctness)
                all_masks.append(target_masks)

        avg_val_loss = val_loss / val_batches

        # Compute metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_masks = torch.cat(all_masks, dim=0)

        val_acc = compute_accuracy(all_preds, all_targets, all_masks)
        val_auc = compute_auc(all_preds, all_targets, all_masks)

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, "
              f"Val ACC={val_acc:.4f}, Val AUC={val_auc:.4f}")

        # Save best model
        if val_auc > best_auc:
            best_auc = val_auc
            save_path = f'{config.checkpoint_dir}/{model_type}_best.pth'
            save_checkpoint(model, optimizer, epoch, save_path)

    print(f"Best validation AUC: {best_auc:.4f}")
    return model


def train_dlpr(config, train_data, val_data, test_data, metadata):
    """
    Train DLPR framework with hierarchical RL

    Args:
        config: Configuration
        train_data: Training data
        val_data: Validation data
        test_data: Test data
        metadata: Dataset metadata
    """
    print("\n" + "="*50)
    print("Training DLPR Framework")
    print("="*50)

    # Build hierarchical graph
    print("\nBuilding hierarchical graph...")
    h_graph = build_hierarchical_graph_from_data(
        train_data, config.num_skills, config.num_questions
    )

    # Initialize HGNN embedding module
    print("\nInitializing HGNN embedding...")
    from hierarchical_graph import HGNN_Embedding
    hgnn_embedding = HGNN_Embedding(
        num_items=config.num_questions,
        embed_dim=config.dimkt_embedding_size,
        difficulty_dim=16
    ).to(config.device)

    # Train simulators with HGNN integration
    print("\n1. Training DIMKT simulator (for practice item recommendation)...")
    dimkt_simulator = train_simulator(config, train_data, val_data, model_type='dimkt')
    # Integrate HGNN embedding into DIMKT
    dimkt_simulator.hgnn_embedding = hgnn_embedding

    print("\n2. Training DKT simulator (for learning item recommendation)...")
    dkt_simulator = train_simulator(config, train_data, val_data, model_type='dkt')

    # Initialize environment
    print("\n3. Initializing learning environment...")
    env = LearningEnvironment(
        config, dimkt_simulator, h_graph, metadata['question_error_rates']
    )

    # Initialize communication
    print("\n4. Initializing agent communication...")
    communication = AgentCommunication(config)

    # Initialize agents with concept graph for dynamic action space
    print("\n5. Initializing agents...")
    state_encoder = StateEncoder(config)

    # Compute state dimension
    dummy_state = env.reset(train_data[0])
    encoded_state = state_encoder.encode(dummy_state)
    state_dim = len(encoded_state)

    # Get concept graph adjacency matrix for L-Agent
    concept_graph_adj = h_graph.learning_adj if hasattr(h_graph, 'learning_adj') else None

    l_agent = LearningAgent(config, state_dim, config.num_learning_items, concept_graph_adj).to(config.device)
    p_agent = PracticeAgent(config, state_dim, config.num_questions).to(config.device)

    # Buffers
    l_buffer = LearningBuffer(config.buffer_size, config.l_agent_gamma, config.l_agent_gae_lambda)
    p_buffer = PracticeBuffer(config.buffer_size)

    # Training loop
    print("\n6. Training hierarchical agents...")
    episode_rewards = []
    episode_stats = []

    for episode in range(config.num_episodes):
        # Sample initial sequence for environment warm-up
        init_seq = train_data[np.random.choice(len(train_data))]
        state = env.reset(init_seq)

        done = False
        episode_reward = 0.0
        epsilon = max(0.1, 1.0 - episode / (config.num_episodes * 0.5))

        while not done:
            # Encode state
            encoded_state = state_encoder.encode(state)

            # L-Agent selects learning item with dynamic action space
            current_concept = env.current_learning_goal if env.current_learning_goal is not None else 0
            goal_concept = np.random.choice(config.num_learning_items)  # Could be set by curriculum
            mastered_concepts = set([i for i, m in env.skill_mastery.items() if m > config.success_threshold])

            action_mask = l_agent.get_dynamic_action_space(current_concept, goal_concept, mastered_concepts)
            learning_item, log_prob_l, value_l = l_agent.select_action(encoded_state, action_mask, epsilon)

            # Store initial mastery for terminal reward calculation
            initial_mastery = env.skill_mastery[learning_item]

            # Step environment with learning item selection
            state, info = env.step_learning_item(learning_item)

            # Set learning goal for P-Agent
            knowledge_state = env.student_knowledge.cpu().numpy().flatten()
            success_prob = info['success_prob']
            communication.set_learning_goal(learning_item, knowledge_state, success_prob)

            # Get practice goal
            practice_goal = communication.get_practice_goal()
            tolerance = practice_goal['tolerance']

            # P-Agent practices with termination condition
            practice_count = 0
            practice_session_reward = 0.0
            prev_difficulty = 0.0

            while practice_count < tolerance and not env.is_done():
                # Get available practice items for current learning item
                available_questions = h_graph.get_practice_items_for_skill(learning_item)
                if len(available_questions) == 0:
                    break

                # P-Agent selects practice item
                practice_item, log_prob_p = p_agent.select_action(encoded_state, available_questions, epsilon)

                if practice_item is None:
                    break

                # Execute practice
                prev_state = state
                state, correctness, done, should_return_to_l_agent, practice_info = env.step_practice_item(practice_item, tolerance)

                # Record practice result
                communication.record_practice_result(
                    practice_item, correctness, practice_info['difficulty']
                )

                # Compute rewards for P-Agent using Eq.12-14
                curr_difficulty = practice_info['difficulty']
                knowledge_gain = practice_info.get('knowledge_gain', 0.0)
                internal_reward = p_agent.compute_internal_reward(prev_difficulty, curr_difficulty, knowledge_gain)
                external_reward = correctness

                # Combined reward for P-Agent
                p_reward = (config.p_agent_internal_reward_weight * internal_reward +
                           config.p_agent_external_reward_weight * external_reward)

                # Store P-Agent experience
                next_encoded_state = state_encoder.encode(state)
                p_buffer.push(
                    encoded_state, practice_item, p_reward,
                    external_reward, next_encoded_state, done
                )

                practice_session_reward += correctness
                practice_count += 1
                encoded_state = next_encoded_state
                prev_difficulty = curr_difficulty

                # Check termination condition
                if should_return_to_l_agent or done:
                    break

            # Complete practice session
            session_stats = communication.complete_practice_session()

            # Compute terminal learning effect E_p for L-Agent
            final_mastery = env.skill_mastery[learning_item]
            terminal_learning_effect = (final_mastery - initial_mastery) / (1.0 - initial_mastery + 1e-8)
            l_reward = np.clip(terminal_learning_effect, 0.0, 1.0)

            # Store L-Agent experience
            l_buffer.push(encoded_state, learning_item, l_reward, value_l, log_prob_l, done)

            episode_reward += l_reward

            # Check if done
            done = env.is_done()

        # Compute returns and advantages for L-Agent
        l_buffer.compute_returns_and_advantages(last_value=0)

        # Update agents
        if len(l_buffer) >= config.batch_size:
            l_losses = l_agent.update_ppo(l_buffer)
            l_buffer.clear()

        if len(p_buffer) >= config.batch_size:
            batch = p_buffer.sample(config.batch_size)
            p_loss = p_agent.update(*batch)
            p_buffer.clear()

        # Record statistics
        episode_rewards.append(episode_reward)
        stats = env.get_statistics()
        episode_stats.append(stats)

        # Logging
        if (episode + 1) % config.log_interval == 0:
            avg_reward = np.mean(episode_rewards[-config.log_interval:])
            avg_correctness = np.mean([s['avg_correctness'] for s in episode_stats[-config.log_interval:]])
            avg_mastery = np.mean([s['mastery_rate'] for s in episode_stats[-config.log_interval:]])

            print(f"Episode {episode+1}/{config.num_episodes}: "
                  f"Avg Reward={avg_reward:.4f}, "
                  f"Avg Correctness={avg_correctness:.4f}, "
                  f"Mastery Rate={avg_mastery:.4f}")

        # Save checkpoint
        if (episode + 1) % config.save_interval == 0:
            save_path_l = f'{config.checkpoint_dir}/l_agent_ep{episode+1}.pth'
            save_path_p = f'{config.checkpoint_dir}/p_agent_ep{episode+1}.pth'
            save_checkpoint(l_agent, l_agent.optimizer, episode, save_path_l)
            save_checkpoint(p_agent, p_agent.optimizer, episode, save_path_p)

    # Save final models
    save_checkpoint(l_agent, l_agent.optimizer, config.num_episodes,
                   f'{config.checkpoint_dir}/l_agent_final.pth')
    save_checkpoint(p_agent, p_agent.optimizer, config.num_episodes,
                   f'{config.checkpoint_dir}/p_agent_final.pth')

    return l_agent, p_agent, dimkt_simulator, dkt_simulator


def main():
    """Main training function"""
    import argparse
    parser = argparse.ArgumentParser(description='Train DLPR model')
    parser.add_argument('--dataset', type=str, default='assist09',
                        choices=['assist09', 'assist12', 'OLI'],
                        help='Dataset name')
    args = parser.parse_args()
    dataset_name = args.dataset

    # Load configuration
    config = Config(dataset_name)
    config.set_seed()

    print(config)

    # Create directories
    ensure_dir(config.checkpoint_dir)
    ensure_dir(config.result_dir)
    ensure_dir(config.log_dir)

    # Load data
    train_data, val_data, test_data, metadata = load_data(config.data_path)

    # Update config with actual numbers
    config.num_questions = metadata['num_questions']
    config.num_skills = metadata['num_skills']
    config.num_learning_items = metadata['num_skills']

    print(f"\nDataset: {dataset_name}")
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    print(f"Questions: {config.num_questions}, Skills: {config.num_skills}")

    # Train DLPR
    l_agent, p_agent, dimkt_sim, dkt_sim = train_dlpr(
        config, train_data, val_data, test_data, metadata
    )

    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)


if __name__ == '__main__':
    main()
