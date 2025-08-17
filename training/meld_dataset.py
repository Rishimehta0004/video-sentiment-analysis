import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer
import pandas as pd
import cv2
import numpy as np
import torch
import subprocess
import torchaudio

class MeldDataset(Dataset):
    def __init__(self, csv_path, video_dir):
        # Check if files exist and print debug info
        print(f"Looking for CSV at: {os.path.abspath(csv_path)}")
        print(f"Looking for video dir at: {os.path.abspath(video_dir)}")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {os.path.abspath(csv_path)}")
        if not os.path.exists(video_dir):
            raise FileNotFoundError(f"Video directory not found: {os.path.abspath(video_dir)}")
            
        self.data = pd.read_csv(csv_path)
        self.video_dir = video_dir
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.emotion_map = {
            "anger": 0, "disgust": 1, "fear": 2, "joy": 3,
            "neutral": 4, "sadness": 5, "surprise": 6
        }
        self.sentiment_map = {
            "positive": 2, "negative": 0, "neutral": 1
        }

    def _extract_audio_features(self, video_path):
        audio_path = video_path.replace('.mp4', '.wav')
        mel_spec = None
        
        try: 
            # Extract audio using ffmpeg
            subprocess.run([
                'ffmpeg', '-i', video_path, 
                '-vn', '-acodec', 'pcm_s16le', 
                '-ar', '16000', '-ac', '1', '-y', audio_path
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Load and process audio
            waveform, sample_rate = torchaudio.load(audio_path)
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
                waveform = resampler(waveform)
            
            # Create mel spectrogram
            mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000,
                n_fft=1024,
                win_length=400,
                hop_length=512,
                n_mels=64
            )
            
            mel_spec = mel_transform(waveform)
            
            # Pad or truncate to fixed length (300 time steps)
            if mel_spec.size(2) < 300:
                padding = 300 - mel_spec.size(2)
                mel_spec = torch.nn.functional.pad(mel_spec, (0, padding))
            else:
                mel_spec = mel_spec[:, :, :300]

            return mel_spec  # Return the actual mel spectrogram
        
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"ffmpeg failed: {e}")
        except Exception as e:
            raise RuntimeError(f"Error extracting audio features: {e}")
        finally:
            # Clean up temporary audio file
            if os.path.exists(audio_path):
                os.remove(audio_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if isinstance(idx, torch.Tensor):
            idx = idx.item()
        row = self.data.iloc[idx]
        text = row['Utterance']
        try:
            video_filename = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
            video_path = os.path.join(self.video_dir, video_filename)
            
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"Video file {video_filename} not found in {self.video_dir}")
            
            emotion = self.emotion_map[row['Emotion']]
            sentiment = self.sentiment_map[row['Sentiment']]

            text_inputs = self.tokenizer(
                text, return_tensors='pt', padding='max_length', truncation=True, max_length=128)
            
            # Extract audio features (mel spectrogram)
            audio_features = self._extract_audio_features(video_path)
            
            return {
                'input_ids': text_inputs['input_ids'].squeeze(),
                'attention_mask': text_inputs['attention_mask'].squeeze(),
                'video_path': video_path,
                'audio_features': audio_features,  # Return mel spectrogram
                'emotion_label': torch.tensor(emotion),
                'sentiment_label': torch.tensor(sentiment)
            }
        except Exception as e:
            raise RuntimeError(f"Error processing item {path}: {str(e)}")
        
    def colllate_fn(self, batch):
        batch = list(filter(None,batch))

    def prepare_dataloaders(train_csv, train_video_dir, dev_csv, dev_video_dir,
                            val_csv=None, val_video_dir=None,
                            batch_size=32, num_workers=4):
        train_dataset = MeldDataset(train_csv, train_video_dir)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        
        # Create dev dataset using dev_csv and dev_video_dir
        dev_dataset = MeldDataset(dev_csv, dev_video_dir)
        dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        if val_csv and val_video_dir:
            val_dataset = MeldDataset(val_csv, val_video_dir)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            return train_loader, dev_loader, val_loader
        else:
            return train_loader, dev_loader


if __name__ == "__main__":
    train_loader,dev_loader,test_loader = MeldDataset.prepare_dataloaders(
        "../dataset/train/train_sent_emo.csv", "../dataset/train/train_splits",
        "../dataset/dev/dev_sent_emo.csv", "../dataset/dev/dev_splits_complete",
        "../dataset/test/test_sent_emo.csv", "../dataset/test/test_splits_complete")
    for batch in train_loader:
        print(batch['input_ids'].shape, batch['audio_features'].shape, batch['emotion_label'], batch['sentiment_label'])
        break
 
    
   
