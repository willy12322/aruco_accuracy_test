# 📷 ArUco 6D Pose Accuracy Test Tool

這是一個純粹針對「相機至標籤 (Camera to Marker)」進行 6D Pose 精準度與穩定度測試的獨立工具。完全沿用原始產線系統的 6 Pose 計算邏輯，去除了機械手臂座標轉換，專門用來評估因相機解析度造成的視覺誤差。

##  1. 環境安裝指南

強烈建議使用 Conda 建立獨立環境，避免與原本的 ROS 2 系統衝突。

```bash
# 建立專用虛擬環境
conda env create -f environment.yaml

# 啟動環境
conda activate aruco_test_env

2. 參數設定 (config.json)
在執行測試前，請依據測試情境修改 config.json：

測試單一標籤 (Single)：
設定 "is_board": false，並將 "target_marker_id": 5 設為整數。

測試陣列標籤 (GridBoard)：
設定 "is_board": true，並將 "target_marker_id": [0, 1, 2, 3] 設為陣列，確認 board_config 的長寬配置。

收集數量：
調整 "target_frames" 參數（預設為 200 筆）。

3. 執行測試
啟動相機 ROS Node 後，直接執行主程式：

Bash
python3 accuracy_test.py
運作流程
程式會接收影像，並在畫面上顯示 3D 座標軸以及目前進度（如 Progress: 50 / 200）。

當收齊指定數量的成功幀後，相機視窗將自動關閉。

程式會彈出包含 6 個維度 (X, Y, Z, Roll, Pitch, Yaw) 的收斂圖與統計資料，提供直觀的視覺除錯。

所有測試產出（原始影像紀錄 .avi、歷史數據 .csv、文本報告 .txt）會自動儲存在 ./test_results 目錄下，檔名皆帶有防呆時間戳記。