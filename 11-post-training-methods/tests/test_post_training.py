"""Tests for post-training methods."""

import copy
import math

import pytest
import torch
import torch.nn as nn

import sys
sys.path.insert(0, '/Users/djoshi/Desktop/Codebase/ai-research-portfolio/11-post-training-methods')

from src.sft import SupervisedFineTuner, InstructionDataset
from src.rlhf import RewardModel, RewardModelTrainer, PreferenceDataset
from src.dpo import DirectPreferenceOptimization, DPOPreferenceDataset


# Dummy models and tokenizer for testing
class DummyModel(nn.Module):
    def __init__(self, vocab_size=1000, d_model=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.transformer = nn.TransformerEncoderLayer(d_model, nhead=4, batch_first=True)
        self.output = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        x = self.transformer(x)
        return self.output(x)


class DummyTokenizer:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size

    def __call__(self, text, max_length=512, padding='max_length',
                 truncation=True, return_tensors=None, add_special_tokens=True):
        # Simple tokenization: hash text to get token IDs
        if isinstance(text, list):
            text = text[0]

        tokens = [hash(text) % (self.vocab_size - 100) + 1 for _ in range(min(20, max_length))]
        tokens += [0] * (max_length - len(tokens))  # Pad

        result = {
            'input_ids': tokens,
            'attention_mask': [1] * min(20, max_length) + [0] * (max_length - min(20, max_length))
        }

        if return_tensors == 'pt':
            result = {k: torch.tensor([v]) for k, v in result.items()}

        return result


class WordTokenizer:
    """One token per word, so length depends on the text and prompts are prefixes."""

    pad_id = 0

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, max_length=None, padding=False,
                 truncation=False, return_tensors=None, add_special_tokens=True):
        ids = [self.vocab.setdefault(w, len(self.vocab) + 1) for w in text.split()]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        mask = [1] * len(ids)
        if padding == 'max_length':
            pad = max_length - len(ids)
            ids = ids + [self.pad_id] * pad
            mask = mask + [0] * pad

        result = {'input_ids': ids, 'attention_mask': mask}
        if return_tensors == 'pt':
            result = {k: torch.tensor([v]) for k, v in result.items()}
        return result


class TestSupervisedFineTuning:
    """Test SFT trainer."""

    def test_loss_computation(self):
        """Test that SFT can compute loss."""
        model = DummyModel()
        tokenizer = DummyTokenizer()
        sft = SupervisedFineTuner(model, tokenizer)

        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        labels = input_ids.clone()
        labels[:, :10] = -100  # Mask first 10 tokens (prompt)

        loss, metrics = sft.compute_loss(input_ids, attention_mask, labels)

        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
        assert loss.item() > 0

        assert 'loss' in metrics
        assert 'accuracy' in metrics

    def test_instruction_dataset(self):
        """Test instruction dataset creation."""
        tokenizer = DummyTokenizer()

        instructions = ["What is 2+2?", "Explain gravity"]
        responses = ["2+2 equals 4", "Gravity is a force"]

        dataset = InstructionDataset(
            instructions,
            responses,
            tokenizer,
            max_length=128
        )

        assert len(dataset) == 2

        example = dataset[0]
        assert 'input_ids' in example
        assert 'attention_mask' in example
        assert 'labels' in example

        # Labels should have some masked tokens (prompt)
        assert (example['labels'] == -100).sum() > 0

    def test_gradient_flow(self):
        """Test that gradients flow through SFT."""
        model = DummyModel()
        tokenizer = DummyTokenizer()
        sft = SupervisedFineTuner(model, tokenizer)

        input_ids = torch.randint(0, 1000, (2, 32))
        attention_mask = torch.ones(2, 32)
        labels = input_ids.clone()
        labels[:, :10] = -100

        loss, _ = sft.compute_loss(input_ids, attention_mask, labels)
        loss.backward()

        # Check gradients exist
        has_grad = False
        for param in model.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad


    def test_labels_cover_only_response_tokens(self):
        """Neither prompt nor padding tokens are training targets."""
        tokenizer = WordTokenizer()
        dataset = InstructionDataset(
            ["Name a color"], ["Red is one"], tokenizer, max_length=10
        )
        example = dataset[0]
        expected = [-100] * 3 + example['input_ids'][3:6].tolist() + [-100] * 4
        assert example['labels'].tolist() == expected

        sft = SupervisedFineTuner(DummyModel(), tokenizer)
        batch = sft.prepare_training_batch("Name a color", "Red is one", max_length=10)
        assert batch['labels'].tolist() == [expected]

    def test_loss_is_finite_without_response_tokens(self):
        """A batch whose response was truncated away must not produce NaN."""
        sft = SupervisedFineTuner(DummyModel(), WordTokenizer())
        input_ids = torch.randint(1, 1000, (1, 8))
        labels = torch.full_like(input_ids, -100)

        loss, _ = sft.compute_loss(input_ids, torch.ones(1, 8), labels)
        loss.backward()

        assert loss.item() == 0.0


class TestRewardModel:
    """Test reward model."""

    def test_forward_pass(self):
        """Test reward model forward pass."""
        base_model = DummyModel()
        reward_model = RewardModel(base_model, d_model=128)

        batch_size, seq_len = 4, 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)

        rewards = reward_model(input_ids, attention_mask)

        assert rewards.shape == (batch_size,)
        assert rewards.dtype == torch.float32

    def test_pairwise_loss(self):
        """Test pairwise ranking loss."""
        base_model = DummyModel()
        reward_model = RewardModel(base_model, d_model=128)
        trainer = RewardModelTrainer(reward_model)

        batch_size, seq_len = 2, 32
        chosen_ids = torch.randint(0, 1000, (batch_size, seq_len))
        chosen_mask = torch.ones(batch_size, seq_len)
        rejected_ids = torch.randint(0, 1000, (batch_size, seq_len))
        rejected_mask = torch.ones(batch_size, seq_len)

        loss, metrics = trainer.compute_loss(
            chosen_ids, chosen_mask,
            rejected_ids, rejected_mask
        )

        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
        assert loss.item() > 0

        assert 'loss' in metrics
        assert 'accuracy' in metrics
        assert 'margin' in metrics

    def test_preference_dataset(self):
        """Test preference dataset."""
        tokenizer = DummyTokenizer()

        prompts = ["What is AI?"]
        chosen = ["AI is artificial intelligence"]
        rejected = ["AI is magic"]

        dataset = PreferenceDataset(
            prompts, chosen, rejected,
            tokenizer,
            max_length=128
        )

        assert len(dataset) == 1

        example = dataset[0]
        assert 'chosen_input_ids' in example
        assert 'rejected_input_ids' in example

    def test_chosen_gets_higher_reward_after_training(self):
        """Test that reward model learns to prefer chosen responses."""
        base_model = DummyModel()
        reward_model = RewardModel(base_model, d_model=128)
        trainer = RewardModelTrainer(reward_model, learning_rate=0.01)

        # Create simple synthetic data where chosen is always longer
        batch_size = 8
        chosen_ids = torch.randint(1, 1000, (batch_size, 32))
        chosen_mask = torch.ones(batch_size, 32)
        rejected_ids = torch.randint(1, 1000, (batch_size, 20))
        rejected_mask = torch.ones(batch_size, 20)

        # Pad rejected to same length
        rejected_ids = torch.cat([
            rejected_ids,
            torch.zeros(batch_size, 12, dtype=torch.long)
        ], dim=1)
        rejected_mask = torch.cat([
            rejected_mask,
            torch.zeros(batch_size, 12)
        ], dim=1)

        # Train for a few steps
        for _ in range(10):
            batch = {
                'chosen_input_ids': chosen_ids,
                'chosen_attention_mask': chosen_mask,
                'rejected_input_ids': rejected_ids,
                'rejected_attention_mask': rejected_mask
            }
            trainer.train_step(batch)

        # Check that margin improved
        with torch.no_grad():
            reward_chosen = reward_model(chosen_ids, chosen_mask)
            reward_rejected = reward_model(rejected_ids, rejected_mask)
            accuracy = (reward_chosen > reward_rejected).float().mean().item()

        # Should prefer chosen more often than random (>0.5)
        assert accuracy > 0.5


class TestDirectPreferenceOptimization:
    """Test DPO trainer."""

    def test_logprob_computation(self):
        """Test log probability computation."""
        model = DummyModel()
        ref_model = DummyModel()
        dpo = DirectPreferenceOptimization(model, ref_model)

        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        labels = input_ids.clone()

        logprobs = dpo.get_logprobs(model, input_ids, attention_mask, labels)

        assert logprobs.shape == (batch_size,)
        assert logprobs.dtype == torch.float32

    def test_dpo_loss_computation(self):
        """Test DPO loss computation."""
        model = DummyModel()
        ref_model = DummyModel()
        dpo = DirectPreferenceOptimization(model, ref_model, beta=0.1)

        batch_size, seq_len = 2, 32
        chosen_ids = torch.randint(0, 1000, (batch_size, seq_len))
        chosen_mask = torch.ones(batch_size, seq_len)
        chosen_labels = chosen_ids.clone()

        rejected_ids = torch.randint(0, 1000, (batch_size, seq_len))
        rejected_mask = torch.ones(batch_size, seq_len)
        rejected_labels = rejected_ids.clone()

        loss, metrics = dpo.compute_loss(
            chosen_ids, chosen_mask, chosen_labels,
            rejected_ids, rejected_mask, rejected_labels
        )

        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
        assert loss.item() > 0

        assert 'loss' in metrics
        assert 'accuracy' in metrics
        assert 'reward_chosen' in metrics
        assert 'reward_rejected' in metrics
        assert 'kl_chosen' in metrics

    def test_dpo_preference_dataset(self):
        """Test DPO preference dataset with labels."""
        tokenizer = DummyTokenizer()

        prompts = ["What is ML?"]
        chosen = ["ML is machine learning"]
        rejected = ["ML is mindless logic"]

        dataset = DPOPreferenceDataset(
            prompts, chosen, rejected,
            tokenizer,
            max_length=128
        )

        assert len(dataset) == 1

        example = dataset[0]
        assert 'chosen_input_ids' in example
        assert 'chosen_labels' in example
        assert 'rejected_input_ids' in example
        assert 'rejected_labels' in example

        # Labels should have masked prompt tokens
        assert (example['chosen_labels'] == -100).sum() > 0
        assert (example['rejected_labels'] == -100).sum() > 0

    def test_gradient_flow(self):
        """Test that gradients flow through DPO."""
        model = DummyModel()
        ref_model = DummyModel()
        dpo = DirectPreferenceOptimization(model, ref_model)

        batch_size, seq_len = 2, 32
        chosen_ids = torch.randint(0, 1000, (batch_size, seq_len))
        chosen_mask = torch.ones(batch_size, seq_len)
        chosen_labels = chosen_ids.clone()

        rejected_ids = torch.randint(0, 1000, (batch_size, seq_len))
        rejected_mask = torch.ones(batch_size, seq_len)
        rejected_labels = rejected_ids.clone()

        loss, _ = dpo.compute_loss(
            chosen_ids, chosen_mask, chosen_labels,
            rejected_ids, rejected_mask, rejected_labels
        )
        loss.backward()

        # Check gradients exist for policy model
        has_grad = False
        for param in model.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad

        # Check no gradients for reference model
        for param in ref_model.parameters():
            assert param.grad is None or param.grad.abs().sum() == 0


    def _preference_dataset(self):
        # Two pairs of different lengths, so batches mix padding amounts
        return DPOPreferenceDataset(
            prompts=["What is ML?", "Name a primary color"],
            chosen_responses=["ML is machine learning", "Red"],
            rejected_responses=["Magic", "Seven is a prime number"],
            tokenizer=WordTokenizer(),
            max_length=16
        )

    def test_labels_cover_only_response_tokens(self):
        """Neither prompt nor padding tokens are scored."""
        example = self._preference_dataset()[0]

        for side, response_len in (('chosen', 4), ('rejected', 1)):
            ids = example[f'{side}_input_ids'].tolist()
            end = 3 + response_len
            expected = [-100] * 3 + ids[3:end] + [-100] * (16 - end)
            assert example[f'{side}_labels'].tolist() == expected

    @pytest.mark.parametrize("mask_padding_labels", [True, False])
    def test_logprobs_sum_only_response_tokens(self, mask_padding_labels):
        """Padding is excluded even if the caller left it in the labels."""
        model = DummyModel().eval()
        dpo = DirectPreferenceOptimization(model, copy.deepcopy(model))
        example = self._preference_dataset()[0]
        ids = example['chosen_input_ids'].unsqueeze(0)
        mask = example['chosen_attention_mask'].unsqueeze(0)
        labels = example['chosen_labels'].unsqueeze(0)
        if not mask_padding_labels:
            labels = torch.where(mask == 0, ids, labels)

        with torch.no_grad():
            actual = dpo.get_logprobs(model, ids, mask, labels)
            log_probs = torch.log_softmax(model(ids), dim=-1)
        # Response occupies positions 3-6; each is predicted from the one before
        expected = sum(log_probs[0, t - 1, ids[0, t]] for t in range(3, 7))

        assert actual.item() == pytest.approx(expected.item(), abs=1e-4)

    def test_train_on_preference_dataset(self):
        """Regression: train() crashed on -100 labels from DPOPreferenceDataset."""
        torch.manual_seed(0)
        model = DummyModel()
        ref_model = copy.deepcopy(model)
        dpo = DirectPreferenceOptimization(model, ref_model, beta=0.1, learning_rate=1e-3)
        dataset = self._preference_dataset()

        trained = dpo.train(dataset, epochs=10, batch_size=2)

        assert all(torch.isfinite(p).all() for p in trained.parameters())

        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
        trained.eval()
        with torch.no_grad():
            loss, metrics = dpo.compute_loss(*(
                batch[f'{side}_{field}']
                for side in ('chosen', 'rejected')
                for field in ('input_ids', 'attention_mask', 'labels')
            ))
        # log(2) is the loss when policy == reference
        assert loss.item() < math.log(2)
        assert metrics['accuracy'] == 1.0


class TestMethodComparison:
    """Compare different post-training methods."""

    def test_all_methods_compute_loss(self):
        """Test that all methods can compute loss."""
        model = DummyModel()
        ref_model = DummyModel()
        tokenizer = DummyTokenizer()

        # SFT
        sft = SupervisedFineTuner(model, tokenizer)
        input_ids = torch.randint(0, 1000, (2, 32))
        attention_mask = torch.ones(2, 32)
        labels = input_ids.clone()
        labels[:, :10] = -100
        sft_loss, _ = sft.compute_loss(input_ids, attention_mask, labels)

        # Reward Model
        reward_model = RewardModel(model, d_model=128)
        trainer = RewardModelTrainer(reward_model)
        chosen_ids = torch.randint(0, 1000, (2, 32))
        rejected_ids = torch.randint(0, 1000, (2, 32))
        masks = torch.ones(2, 32)
        rm_loss, _ = trainer.compute_loss(chosen_ids, masks, rejected_ids, masks)

        # DPO
        dpo = DirectPreferenceOptimization(model, ref_model)
        dpo_loss, _ = dpo.compute_loss(
            chosen_ids, masks, chosen_ids,
            rejected_ids, masks, rejected_ids
        )

        # All should compute loss
        assert sft_loss.item() > 0
        assert rm_loss.item() > 0
        assert dpo_loss.item() > 0
