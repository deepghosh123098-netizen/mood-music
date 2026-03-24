# 🎵 Mood Music DJ

> Real-time facial emotion detection that automatically plays matching Spotify music — controlled by hand gestures.

---

## 🧠 How It Works

1. **Webcam** captures your face in real-time
2. **CNN model** classifies your emotion (7 classes)
3. **Show your palm** → app pauses and opens Spotify with a matching playlist
4. **Show palm again** → resumes detection

---

## 🎭 Emotion → Music Mapping

| Emotion | Spotify Query |
|---------|--------------|
| 😊 Happy | happy upbeat songs |
| 😢 Sad | sad emotional songs |
| 😠 Angry | rock metal songs |
| 😨 Fear | calm relaxing songs |
| 😲 Surprise | party hits |
| 🤢 Disgust | chill vibes |
| 😐 Neutral | lofi chill beats |

---

## 📁 Project Structure

```
├── goodui.py          # Main app (polished UI) ← run this
├── program.py         # Minimal version
├── train_model.py     # Train the CNN from scratch
├── emotion_model.h5   # Pre-trained model
├── aaa.py             # Extract fer2013.zip dataset
└── requirements.txt   # Dependencies
```

---

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run
```bash
python goodui.py
```

### Controls
- ✋ **Show palm** → pause detection + open Spotify for current emotion
- ✋ **Show palm again** → resume detection
- **Q** → quit

---

## 🏋️ Train Your Own Model

1. Download [FER-2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013) and place `fer2013.zip` in the project folder
2. Extract:
   ```bash
   python aaa.py
   ```
3. Train:
   ```bash
   python train_model.py
   ```
Model saves as `emotion_model.h5`.

**Architecture:** Conv2D(32) → Pool → Conv2D(64) → Pool → Dense(128) → Dropout(0.5) → Softmax

---

## ⚙️ Requirements

```
tensorflow
keras
opencv-python
mediapipe
numpy
```

> ⚠️ **TensorFlow version issue?** If you get `Unrecognized keyword arguments: ['batch_shape']`, pin TF:
> ```bash
> pip install tensorflow==2.12.0
> ```

---

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| Model fails to load | `pip install tensorflow==2.12.0` |
| Webcam not opening | Close other apps using the camera |
| Wrong emotions detected | Ensure good lighting, face camera directly |
| Palm not detected | Hold palm open and flat toward camera |
| Spotify doesn't open | Check default browser + internet connection |

---

## 🙏 Credits

- [FER-2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013)
- [MediaPipe](https://mediapipe.dev/) — hand detection
- [OpenCV](https://opencv.org/) — computer vision
- [TensorFlow/Keras](https://www.tensorflow.org/) — deep learning
