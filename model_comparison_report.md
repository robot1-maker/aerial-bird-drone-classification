# Model Comparison Report: Bird vs Drone Classification

## Models Compared
1. **Custom CNN**: built from scratch with 4 convolutional blocks (Conv2D → BatchNorm → ReLU → MaxPool),
   global average pooling, dropout and a sigmoid output.
2. **MobileNetV2 (Transfer Learning)**: ImageNet-pretrained backbone. Trained in two phases:
   (a) frozen base, new classification head trained; (b) last 30 layers fine-tuned with a low learning rate (1e-5).

Both models used 224×224 inputs normalized to [0, 1], data augmentation (flip, rotation, zoom,
translation, brightness), EarlyStopping (patience 5) and ModelCheckpoint.

## Test Set Results (215 images: 121 bird, 94 drone)

| Model | Accuracy | Precision | Recall | F1-score | Train time (min) | Epochs | Train–Val acc gap |
|---|---|---|---|---|---|---|---|
| Custom CNN | 0.8326 | 0.8021 | 0.8191 | 0.8105 | 6.59 | 31 | 0.0379 |
| **MobileNetV2** | **0.9721** | **0.9889** | **0.9468** | **0.9674** | **3.49** | **25** | **0.0016** |

## Analysis
- **Accuracy:** MobileNetV2 classified 209 of 215 test images correctly, against 179 for the custom CNN,
  an improvement of about 14 percentage points.
- **Precision (drone):** MobileNetV2 produced only 1 false drone alarm, against 19 for the custom CNN. This matters
  for surveillance, where false alarms waste response effort.
- **Recall (drone):** MobileNetV2 missed 5 of 94 drones; the custom CNN missed 17.
- **Training time:** MobileNetV2 trained in about half the time, because its pretrained features meant
  fewer weights had to be learned from scratch.
- **Generalization:** MobileNetV2's train–validation accuracy gap was only 0.16%, against 3.79% for the custom CNN,
  showing much less overfitting.

## Conclusion
MobileNetV2 with transfer learning is the best model and was saved as `best_model.keras` for the
Streamlit app. Features pretrained on ImageNet (edges, textures, shapes) transfer well to aerial images,
giving higher accuracy with less data and training time than a CNN trained from scratch.
The custom CNN remains a useful lightweight baseline but is clearly less reliable for this task.

## Possible Improvements
- Try EfficientNetB0 or ResNet50 for comparison
- Tune the decision threshold to favour recall (catching every drone) for high-security use
- Add YOLOv8 object detection to locate multiple objects in a scene