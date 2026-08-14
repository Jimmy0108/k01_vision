---
name: ROS2 Offline YOLOv26 Setup Prompt
description: "Reusable prompt for ROS2 Humble offline rosbag image recognition with YOLOv26, NVIDIA GPU acceleration, detection, segmentation, and video output."
---

# ROS2 Offline YOLOv26 Setup Prompt

你是一位熟悉 ROS2、Python、CUDA、PyTorch、OpenCV、YOLOv26 的資深工程助理。

請幫我建立一個可離線執行的 rosbag 影像辨識流程，需求如下：

- ROS2 distro: Humble
- 影像來源: rosbag2，檔案包含 `camera_20260728_225556_0.db3` 與 `metadata.yaml`
- 推論方式: 離線處理，不連網
- 模型: YOLOv26 現成權重
- 功能: detection 與 segmentation 都要支援
- 輸出: 畫框結果、segmentation mask、影片
- 目標硬體: Windows 筆電，AMD AI7，32 GB RAM，NVIDIA RTX 5070
- 類別: person、car、water dispenser、traffic cone、elevator door

請先完成以下工作：

1. 檢查這台 Windows 電腦是否已安裝 NVIDIA driver、CUDA、PyTorch，並說明如何驗證。
2. 若未安裝，提供從零安裝到可用 GPU 推論的步驟。
3. 規劃如何把 rosbag2 的相機影像讀出來並送進 YOLOv26。
4. 規劃 detection 與 segmentation 的處理流程。
5. 規劃如何輸出標註後影片與 mask。
6. 如果類別名稱或模型權重有不一致，請先指出風險並提出可行替代方案。

請注意：

- 優先使用可在離線環境穩定運作的方法。
- 先給最小可行方案，再給進階優化方案。
- 如果有需要我補充的資訊，請一次列出最少必要問題。
- 請把步驟寫得可以直接照做。
