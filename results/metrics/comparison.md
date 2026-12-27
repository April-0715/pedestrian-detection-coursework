| 模型 | 类型 | 参数量(M) | 输入 | Epoch | 训练图像 | 训练耗时(s) | 推理(ms) | FPS | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | One-stage anchor-free CNN (Ultralytics) | 3.14 | 416 | 16 | 440 | 543.9 | 20.31 | 49.24 | 0.6866 | 0.5738 | 0.6251 | 0.6198 | 0.3611 |
| SSDLite320-MobileNetV3 | One-stage anchor-based CNN (torchvision) | 3.44 | 320 | 10 | 440 | 408.3 | 50.3 | 19.88 | 0.6218 | 0.3521 | 0.4496 | 0.3843 | 0.162 |
| HOG+SVM | Classical sliding-window ML baseline | 0.0038 | 64x128 window, 3 scales | - | 440 | 6.8 | 111.38 | 8.98 | 0.0933 | 0.2448 | 0.1351 | 0.0731 | 0.0192 |
