from collections import namedtuple
from sklearn.metrics import precision_score, f1_score, accuracy_score
import torch
from torch.utils.data import DataLoader
from training.models import MultiModalEncoder, MultiModalTrainer
import os

def test_logging():
    Batch = namedtuple('Batch', ['input_ids', 'attention_mask', 'video_path', 'audio_features', 'emotion_label', 'sentiment_label'])

    mock_batch = [
        Batch(
            input_ids=torch.ones(1, 3),  # Dummy input_ids
            attention_mask=torch.ones(1, 3),  # Dummy attention_mask
            video_path="dummy_path.mp4",      # Provide a dummy string or tensor if needed
            audio_features=torch.ones(1),
            emotion_label=torch.tensor([1]),
            sentiment_label=torch.tensor([0])
        )
    ]

    mock_loader = DataLoader(mock_batch, batch_size=1)
    model = MultiModalEncoder()
    trainer = MultiModalTrainer(model, mock_loader, mock_loader)

    train_losses = {'emotion': 0.5, 'sentiment': 0.3, 'total': 0.8}
    trainer.log_metrics(train_losses, phase='train')
    val_losses = {'emotion': 0.4, 'sentiment': 0.2, 'total': 0.6}
    val_metrics = {
        'emotion_precision': 0.7,
        'emotion_f1': 0.6,
        'emotion_accuracy': 0.75,
        'sentiment_precision': 0.65,
        'sentiment_f1': 0.55,
        'sentiment_accuracy': 0.70
    }
    trainer.log_metrics(val_losses, phase='val', metrics=val_metrics)

    losses = {'emotion': 0.5, 'sentiment': 0.3, 'total': 0.8}
    metrics = {
        'emotion_precision': 0.7,
        'emotion_f1': 0.6,
        'emotion_accuracy': 0.75,
        'sentiment_precision': 0.65,
        'sentiment_f1': 0.55,
        'sentiment_accuracy': 0.70
    }
    trainer.log_metrics(losses, phase='train', metrics=metrics)
    assert trainer.current_train_losses == losses
    assert hasattr(trainer, 'current_train_metrics')
    assert trainer.current_train_metrics == metrics

if __name__ == "__main__":
    test_logging()