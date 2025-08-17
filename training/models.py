import torch.nn as nn
import torch
from transformers import BertModel 
import torchvision.models.video as video_models
from sklearn.metrics import f1_score, accuracy_score,precision_score
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import os 

# ...existing code...
from training.meld_dataset import MeldDataset
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        for param in self.bert.parameters():
            param.requires_grad = False
        
        self.projection = nn.Linear(768,128) # Adjust output size as needed

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooler_output = outputs.pooler_output  # Get the pooled output (CLS token representation)

        return self.projection(pooler_output)  # Return the final encoded text 
    



class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = video_models.r3d_18(pretrained=True)

        for param in self.backbone.parameters():
            param.requires_grad = False

        num_features = self.backbone.fc.in_features
        self.backbone.Sequential = nn.Sequential(
            nn.Linear(num_features, 128),  # Adjust output size as needed
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        def forward(self, x):
            x = x.transpose(1, 2)  # Change shape from (B, T, C, H, W) to (B, C, T, H, W)
            return self.backbone(x)  # Forward pass through the backbone
        

class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv1d(64,64,kernel_size=3), #lower level convolutional layers
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            #higher level convolutional layers
            nn.Conv1d(64, 128, kernel_size=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  # Adjust output size as needed
        )

        for param in self.conv_layer.parameters():
            param.requires_grad = False

        self.projection = nn.Sequential(
            nn.Linear(128, 128),  # Adjust output size as needed
            nn.ReLU(),
            nn.Dropout(0.2)
        )  # Adjust output size as needed

        def forward(self, x):
            x=x.squeeze_(1)
            features = self.conv_layer(x)
            return self.projection(features)  # Remove any singleton dimensions

class MultiModalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_encoder = TextEncoder()
        self.video_encoder = VideoEncoder()
        self.audio_encoder = AudioEncoder()
    
        self.fusion_layer = nn.Sequential(
            nn.Linear(128 * 3, 256),
            nn.BatchNorm1d(256),  # Adjust input size based on text, video, and audio encoders
            nn.ReLU(),
            nn.Dropout(0.2),  # Final output size
        )
        self.emotion_classifier = nn.Sequential(
            nn.Linear(256, 64),  # Assuming 8 emotion classes
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,7)  # Final output size
        )
        self.sentiment_classifier = nn.Sequential(  # <-- ADD THIS
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 3)  # Adjust output size for sentiment classes
        )
    def forward(self, input_ids, attention_mask, video_frames, audio_features):
        text_features = self.text_encoder(input_ids, attention_mask)
        video_features = self.video_encoder(video_frames)
        audio_features = self.audio_encoder(audio_features)

        # Concatenate features from all modalities
        combined_features = torch.cat((text_features, video_features, audio_features), dim=1)

        # Pass through fusion layer
        fused_features = self.fusion_layer(combined_features)

        # Classify emotions
        emotion_output = self.emotion_classifier(fused_features)
        sentiment_output = self.sentiment_classifier(fused_features)

        return {
            'emotion_output': emotion_output,
            'sentiment_output': sentiment_output
        }
    
class MultiModalTrainer:
    def __init__(self, model, train_loader, val_loader):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        train_size = len(train_loader.dataset)
        val_size = len(val_loader.dataset)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.writer = SummaryWriter(log_dir=f"runs/{timestamp}_train_size_{train_size }_val_size_{val_size}")

        base_dir = '../dataset/train/train_splits' if 'SM_MODEL_DIR' in os.environ else 'runs'
        log_dir = f"{base_dir}/run_{timestamp}"
        self.global_step = 0
        self.writer = SummaryWriter(log_dir=log_dir)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            [
                {'params': model.text_encoder.parameters(),'lr':8e-6},
                {'params': model.video_encoder.parameters(),'lr':8e-5},
                {'params': model.audio_encoder.parameters(),'lr':8e-5},
                {'params': model.fusion_layer.parameters(),'lr':5e-4},
                {'params': model.emotion_classifier.parameters(),'lr':5e-4},
                {'params': model.sentiment_classifier.parameters(),'lr':5e-4}]
        ,weight_decay=1e-5)

        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.1)
        self.emotion_criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.sentiment_criterion=nn.CrossEntropyLoss(label_smoothing=0.05)

    def log_metrics(self, losses, phase='train', metrics=None):        
            if phase == 'train':
                self.current_train_losses = losses
            else:
                self.writer.add_scalar('loss/total/train',self.current_train_losses['total'], self.global_step)
                self.writer.add_scalar('loss/total/train',losses['total'], self.global_step)
                self.writer.add_scalar('')
                self.writer.add_scalar('loss/emotion/train',self.current_train_losses['emotion'], self.global_step)
                self.writer.add_scalar('loss/emotion/train',losses['emotion'], self.global_step)
                self.writer.add_scalar('loss/sentiment/train',self.current_train_losses['sentiment'], self.global_step)   
                self.writer.add_scalar('loss/sentiment/train',losses['sentiment'], self.global_step)

            if metrics:
                self.writer.add_scalar(f"{phase}/emotion_precision", metrics['emotion_precision'], self.global_step)
                self.writer.add_scalar(f"{phase}/emotion_f1", metrics['emotion_f1'], self.global_step)
                self.writer.add_scalar(f"{phase}/emotion_accuracy", metrics['emotion_accuracy'], self.global_step)
                self.writer.add_scalar(f"{phase}/sentiment_precision", metrics['sentiment_precision'], self.global_step)
                self.writer.add_scalar(f"{phase}/sentiment_f1", metrics['sentiment_f1'], self.global_step)
                self.writer.add_scalar(f"{phase}/sentiment_accuracy", metrics['sentiment_accuracy'], self.global_step)
                  

            




    def train_one_epoch(self):
            self.model.train()
            running_loss ={'emotion':0.0,'sentiment':0.0,'total':0.0}
            for batch in self.train_loader:
                device = next(self.model.parameters()).device
                text_inputs = {
                    'input_ids': batch['input_ids'].to(device),
                    'attention_mask': batch['attention_mask'].to(device)
                }
                video_frames = batch['video_frames'].to(device)     
                audio_features = batch['audio_features'].to(device)                     
                emotion_labels = batch['emotion_label'].to(device)
                sentiment_labels = batch['sentiment_label'].to(device)
                self.optimizer.zero_grad()
                outputs = self.model(
                    input_ids=text_inputs['input_ids'],
                    attention_mask=text_inputs['attention_mask'],
                    video_frames=video_frames,
                    audio_features=audio_features
                )
                emotion_loss = self.emotion_criterion(outputs['emotion_output'], emotion_labels)
                sentiment_loss = self.sentiment_criterion(outputs['sentiment_output'], sentiment_labels)
                total_loss = emotion_loss + sentiment_loss
                total_loss.backward()
                self.optimizer.step()


                running_loss['emotion'] += emotion_loss.item()
                running_loss['sentiment'] += sentiment_loss.item()  
                running_loss['total'] += total_loss.item()

                self.log_metrics({
                    'emotion_loss': emotion_loss.item(),
                    'sentiment_loss': sentiment_loss.item(),
                    'total_loss': total_loss.item()
                }  )

               

            return {
                k: v / len(self.train_loader) for k, v in running_loss.items()
            }
        
    def evaluate(self,data_loader,phase="val"):
        self.model.eval()  
        losses = {'emotion': 0.0, 'sentiment': 0.0, 'total': 0.0}
        all_emotion_preds=[]
        all_emotion_labels=[]
        all_sentiment_preds=[]
        all_sentiment_labels=[]

        with torch.no_grad():
            for batch in data_loader:
                device = next(self.model.parameters()).device
                text_inputs = {
                    'input_ids': batch['input_ids'].to(device),
                    'attention_mask': batch['attention_mask'].to(device)
                }
                video_frames = batch['video_frames'].to(device)     
                audio_features = batch['audio_features'].to(device)                     
                emotion_labels = batch['emotion_label'].to(device)
                sentiment_labels = batch['sentiment_label'].to(device)

                outputs = self.model(
                    input_ids=text_inputs['input_ids'],
                    attention_mask=text_inputs['attention_mask'],
                    video_frames=video_frames,
                    audio_features=audio_features
                )
                
                emotion_loss = self.emotion_criterion(outputs['emotion_output'], emotion_labels)
                sentiment_loss = self.sentiment_criterion(outputs['sentiment_output'], sentiment_labels)
                total_loss = emotion_loss + sentiment_loss

                all_emotion_preds.extend(torch.argmax(outputs['emotion_output'], dim=1).cpu().numpy())
                all_emotion_labels.extend(emotion_labels.cpu().numpy())
                all_sentiment_preds.extend(torch.argmax(outputs['sentiment_output'], dim=1).cpu().numpy())
                all_sentiment_labels.extend(sentiment_labels.cpu().numpy())

                losses['sentiment'] += sentiment_loss.item()  
                losses['total'] += total_loss.item()
                losses['emotion'] += emotion_loss.item()

        avg_loss = {
            k: v / len(data_loader) for k, v in data_loader.items()
        }
        emotion_precision = precision_score(all_emotion_labels, all_emotion_preds, average='weighted')
        emotion_f1 = f1_score(all_emotion_labels, all_emotion_preds, average='weighted')
        emotion_accuracy = accuracy_score(all_emotion_labels, all_emotion_preds)
        sentiment_precision = precision_score(all_sentiment_labels, all_sentiment_preds, average='weighted')
        sentiment_f1 = f1_score(all_sentiment_labels, all_sentiment_preds, average ='weighted')
        sentiment_accuracy = accuracy_score(all_sentiment_labels, all_sentiment_preds)

        self.log_metrics(avg_loss, phase=phase, metrics={
            'emotion_precision': emotion_precision,
            'emotion_f1': emotion_f1,
            'emotion_accuracy': emotion_accuracy,
            'sentiment_precision': sentiment_precision,
            'sentiment_f1': sentiment_f1,
            'sentiment_accuracy': sentiment_accuracy
        })

        if phase == 'val':
            self.scheduler.step(avg_loss['total'])

        return avg_loss, {
            'emotion_precision': emotion_precision,
            'emotion_f1': emotion_f1,
            'emotion_accuracy': emotion_accuracy,
            'sentiment_precision': sentiment_precision,
            'sentiment_f1': sentiment_f1,
            'sentiment_accuracy': sentiment_accuracy
        }



        

if __name__ == "__main__":
    dataset = MeldDataset(
        '../dataset/train/train_sent_emo.csv',
        '../dataset/train/train_splits',
    )
    sample = dataset[0]

    model = MultiModalEncoder()
    model.eval()


    text_inputs = {
        'input_ids': sample['input_ids'].unsqueeze(0),
        'attention_mask': sample['attention_mask'].unsqueeze(0)
    }
    video_frames = sample['video_frames'].unsqueeze(0)  # Assuming video frames are in the correct shape
    audio_features = sample['audio_features'].unsqueeze(0)
    
    with torch.inference_mode():
        outputs = model(
            input_ids=text_inputs['input_ids'],
            attention_mask=text_inputs['attention_mask'],
            video_frames=video_frames,
            audio_features=audio_features
        )
        emotion_probs = torch.softmax(outputs['emotion_output'], dim=1)
        sentiment_probs = torch.softmax(outputs['sentiment_output'], dim=1)

    print("Emotion probabilities:", emotion_probs)


       