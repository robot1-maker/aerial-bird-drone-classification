# 🦅 Aerial Object Classification: Bird vs Drone

A deep learning project that classifies aerial images as **Bird** or **Drone**.
It compares a custom CNN with a MobileNetV2 transfer learning model and deploys the best model
as a **Streamlit** web app.

## 📌 Problem Statement
Birds and drones can look similar in aerial footage, but they need very different responses.
Telling them apart accurately matters for:
- **Security & defense:** detecting drones in restricted airspace
- **Airport safety:** preventing bird strikes near runways
- **Wildlife protection:** monitoring birds near wind farms
- **Environmental research:** tracking bird populations without misclassification

## 📂 Dataset
Binary image classification dataset of RGB `.jpg` images.

| Split | Bird | Drone | Total |
|---|---|---|---|
| Train | 1414 | 1248 | 2662 |
| Validation | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |

The classes are only mildly imbalanced (ratio ≈ 1.13), so no special handling was needed.

🔗 Dataset: [classification_dataset (Google Drive)](https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh?usp=sharing)

## ⚙️ Approach
1. **Exploratory data analysis:** class counts, imbalance check, sample images
2. **Preprocessing:** images resized to 224×224 and pixel values normalized to [0, 1]
3. **Data augmentation:** random flip, rotation, zoom, translation and brightness
4. **Model 1, Custom CNN:** 4 convolutional blocks (Conv2D → BatchNorm → ReLU → MaxPool),
   global average pooling, dropout and a sigmoid output
5. **Model 2, Transfer learning (MobileNetV2):** ImageNet-pretrained backbone, trained in two phases
   (frozen base, then fine-tuning of the last 30 layers)
6. **Training:** Adam optimizer, binary cross-entropy loss, EarlyStopping, ModelCheckpoint and ReduceLROnPlateau
7. **Evaluation:** accuracy, precision, recall, F1-score, confusion matrix, classification report,
   accuracy/loss curves
8. **Deployment:** the best model is served through a Streamlit app

## 📊 Results
Evaluated on the held-out test set of 215 images:

| Model | Accuracy | Precision | Recall | F1-score | Train time (min) | Epochs |
|---|---|---|---|---|---|---|
| Custom CNN | 83.26% | 80.21% | 81.91% | 81.05% | 6.6 | 31 |
| **MobileNetV2 (Transfer Learning)** | **97.21%** | **98.89%** | **94.68%** | **96.74%** | **3.5** | **25** |

**🏆 Best model: MobileNetV2.** It got 209 of 215 test images correct, with only 1 false drone alarm,
trained about twice as fast as the custom CNN, and showed almost no overfitting (0.16% train–validation gap).

See [model_comparison_report.md](model_comparison_report.md) for the full analysis.

## 🖥️ Streamlit App
Upload an aerial image and the app shows:
- the predicted class (Bird / Drone)
- the confidence score and the probability for each class
- an alert when a drone is detected
- an adjustable decision threshold in the sidebar

### Demo
**Bird prediction**
![Bird prediction](demo_bird.jpg)

**Drone prediction**
![Drone prediction](demo_drone.jpg)

## 📁 Project Structure
```
aerial-bird-drone-classification/
├── aerialdetection.ipynb          # EDA, preprocessing, training, evaluation, comparison
├── app.py                         # Streamlit web app
├── best_model.keras               # Best trained model (MobileNetV2)
├── model_comparison_report.md     # Model comparison report
├── requirements.txt               # Python dependencies
├── demo_bird.jpg                  # App screenshot (bird)
├── demo_drone.jpg                 # App screenshot (drone)
└── README.md
```

## 🚀 How to Run
Requires **Python 3.10–3.12** (TensorFlow does not yet support newer versions).

🎈Training notebook on Kaggle: https://www.kaggle.com/code/flowerbot/aerialdetection

```bash
# 1. Clone the repository
git clone https://github.com/robot1-maker/aerial-bird-drone-classification.git
cd aerial-bird-drone-classification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```
The app opens at `http://localhost:8501`.

To retrain the models, open `aerialdetection.ipynb` in Kaggle or Google Colab with a GPU,
update the dataset paths, and run all cells.

## 🛠️ Tech Stack
Python · TensorFlow / Keras · MobileNetV2 · scikit-learn · NumPy · Pandas · Matplotlib · Streamlit · Kaggle (GPU T4)

## 🔮 Future Improvements
- Compare with EfficientNetB0 and ResNet50
- Add YOLOv8 object detection to locate multiple birds or drones in a scene
- Tune the decision threshold to favour recall in high-security settings
- Deploy publicly on Streamlit Community Cloud
