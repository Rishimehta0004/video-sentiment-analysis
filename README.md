# Video Sentiment Analysis

A comprehensive machine learning project for analyzing sentiment and emotions in video data using multimodal deep learning approaches. This project combines visual, audio, and textual features to perform sentiment classification on conversational video datasets, with a primary focus on the MELD (Multimodal EmotionLines Dataset).

## 🎯 Overview

This repository implements state-of-the-art multimodal sentiment analysis techniques that can process video conversations and classify emotions/sentiments across multiple modalities. The project is designed to handle real-world conversational scenarios where understanding context, tone, and visual cues are crucial for accurate sentiment prediction.

## ✨ Key Features

- **Multimodal Architecture**: Integrates visual, audio, and text features for comprehensive sentiment analysis
- **MELD Dataset Support**: Optimized for the Multimodal EmotionLines Dataset with conversation-aware processing
- **Modular Design**: Clean, extensible codebase with separate modules for different functionalities
- **Experiment Tracking**: TensorBoard integration for monitoring training progress and metrics
- **Flexible Training Pipeline**: Configurable training scripts with validation and testing utilities

## 📁 Project Structure

- `training/` - Core training infrastructure and model implementations
  - `models.py` - Neural network architectures for multimodal sentiment analysis
  - `meld_dataset.py` - Custom PyTorch dataset class for MELD data handling
  - `test_validation.py` - Comprehensive validation and testing utilities
  - `class_example.py` - Usage examples and demonstration scripts

- `dataset/` - Dataset organization and processing utilities
  - `train/` - Training data splits with video files and annotations
  - `dev/` - Development/validation data splits for hyperparameter tuning
  - `test/` - Test data splits for final model evaluation
  - `README.txt` - Dataset documentation and usage guidelines

- `caloriepredication/` - Additional experiments in health-related prediction tasks
- `fake-news-detection/` - Supplementary text classification experiments
- `runs/` - TensorBoard logs, model checkpoints, and experiment outputs

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch 1.8+
- CUDA-compatible GPU (recommended)
- FFmpeg for video processing

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/video-sentiment-analysis.git
   cd video-sentiment-analysis
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install torch torchvision torchaudio
   pip install transformers opencv-python librosa
   pip install tensorboard pandas numpy scikit-learn
   # Add other requirements as needed
   ```

### Quick Start

1. **Prepare your dataset**: Place video files and annotations in the `dataset/` directory following the MELD format
2. **Configure training**: Modify parameters in the training scripts as needed
3. **Start training**: Run the training pipeline with your desired configuration
4. **Monitor progress**: Use TensorBoard to track training metrics and visualizations

## 🎯 Use Cases

- **Emotion Recognition**: Classify emotions in conversational videos
- **Sentiment Analysis**: Determine positive/negative sentiment in video content
- **Multimodal Research**: Benchmark different fusion strategies for video understanding
- **Real-time Applications**: Deploy models for live video sentiment analysis

## 📊 Dataset Information

This project primarily uses the **MELD (Multimodal EmotionLines Dataset)**, which contains:
- **13,000+ video clips** from TV series conversations
- **Multi-speaker dialogues** with contextual emotion labels
- **7 emotion classes**: Neutral, Joy, Sadness, Anger, Surprise, Fear, Disgust
- **Multimodal features**: Video frames, audio tracks, and transcribed text

### Data Format
- Video files: MP4 format with consistent resolution and frame rate
- Annotations: CSV files with speaker information, dialogue context, and emotion labels
- Preprocessing: Automated extraction of visual, audio, and textual features

## 🔬 Technical Approach

### Architecture Components
1. **Visual Feature Extraction**: CNN-based feature extraction from video frames
2. **Audio Processing**: Spectral and prosodic feature analysis
3. **Text Understanding**: Transformer-based language model integration
4. **Multimodal Fusion**: Advanced fusion strategies for combining modalities
5. **Temporal Modeling**: Sequence modeling for conversation context

### Model Pipeline
```
Video Input → [Visual CNN] → Visual Features
Audio Input → [Audio CNN] → Audio Features  } → Fusion Layer → Classifier → Emotion/Sentiment
Text Input  → [Transformer] → Text Features
```

## 📈 Performance & Results

- **Accuracy**: Competitive performance on MELD benchmark
- **Multimodal Advantage**: Significant improvement over single-modality approaches
- **Robustness**: Effective handling of noisy real-world conversational data
- **Efficiency**: Optimized for both training and inference

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- MELD Dataset creators for providing high-quality multimodal data
- PyTorch community for excellent deep learning framework
- Research community working on multimodal sentiment analysis

## 📧 Contact

For questions, suggestions, or collaborations, please open an issue or reach out via GitHub.

---

⭐ **Star this repository if you find it helpful!** ⭐
