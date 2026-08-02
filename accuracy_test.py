import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
import cv2
import numpy as np
import math
import json
import csv
import os
import time
import matplotlib.pyplot as plt

# ==========================================================
# 原本系統的數學轉換函數 (保證 6 Pose 計算邏輯 100% 一致)
# ==========================================================
def quaternion_from_matrix(matrix):
    q = np.empty((4, ), dtype=np.float64)
    M = np.array(matrix, dtype=np.float64, copy=False)[:4, :4]
    t = np.trace(M)
    if t > M[3, 3]:
        q[3], q[2], q[1], q[0] = t, M[1, 0] - M[0, 1], M[0, 2] - M[2, 0], M[2, 1] - M[1, 2]
    else:
        i, j, k = 0, 1, 2
        if M[1, 1] > M[0, 0]: i, j, k = 1, 2, 0
        if M[2, 2] > M[i, i]: i, j, k = 2, 0, 1
        t = M[i, i] - (M[j, j] + M[k, k]) + M[3, 3]
        q[i], q[j], q[k], q[3] = t, M[i, j] + M[j, i], M[k, i] + M[i, k], M[k, j] - M[j, k]
    q *= 0.5 / math.sqrt(t * M[3, 3])
    return q 

def euler_from_quaternion(q):
    x, y, z, w = q[0], q[1], q[2], q[3]
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp) 
    else:
        pitch = math.asin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

# ==========================================================
# 測試主節點
# ==========================================================
class AccuracyTester(Node):
    def __init__(self, config):
        super().__init__('accuracy_tester')
        
        # 1. 讀取設定檔
        self.cam_img_topic = config['camera']['image_topic']
        self.cam_info_topic = config['camera']['info_topic']
        
        ts = config['tag_settings']
        self.dict_type = ts['dictionary_type']
        self.marker_len_m = ts['marker_length_mm'] / 1000.0
        self.is_board = ts['is_board']
        self.target_id = tuple(ts['target_marker_id']) if self.is_board else int(ts['target_marker_id'])
        
        self.target_frames = config['test_settings']['target_frames']
        self.output_dir = config['test_settings']['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)

        # 2. 初始化 ArUco 參數
        dict_constant = getattr(cv2.aruco, self.dict_type, cv2.aruco.DICT_5X5_250)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_constant)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.aruco_params.adaptiveThreshWinSizeMin = 3
        self.aruco_params.adaptiveThreshWinSizeMax = 23
        
        if self.is_board:
            bc = ts['board_config']
            self.board = cv2.aruco.GridBoard(
                size=(bc['grid_width'], bc['grid_height']),
                markerLength=self.marker_len_m,
                markerSeparation=bc['marker_separation_mm'] / 1000.0,
                dictionary=self.aruco_dict,
                ids=np.array(self.target_id, dtype=np.int32)
            )

        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # 3. 狀態與數據儲存
        self.camera_matrix = None
        self.dist_coeffs = None
        self.is_finished = False
        self.collected_data = { 'x': [], 'y': [], 'z': [], 'roll': [], 'pitch': [], 'yaw': [] }
        
        # 4. 檔案與錄影初始化
        self.timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.csv_file = open(os.path.join(self.output_dir, f"raw_data_{self.timestamp}.csv"), 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(['frame', 'x', 'y', 'z', 'roll', 'pitch', 'yaw'])
        self.video_writer = None

        # 5. ROS 訂閱
        self.info_sub = self.create_subscription(CameraInfo, self.cam_info_topic, self.info_callback, 10)
        self.img_sub = self.create_subscription(Image, self.cam_img_topic, self.img_callback, 10)
        
        mode_str = "多標籤 (Board)" if self.is_board else "單一標籤 (Single)"
        self.get_logger().info(f"啟動 {mode_str} 純視覺測試，目標收集 {self.target_frames} 筆 Frame。")

    def info_callback(self, msg):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d)
            self.get_logger().info("已收到相機內參！")

    def img_callback(self, msg):
        if self.camera_matrix is None or self.is_finished: return

        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            cv_img = arr.reshape(msg.height, msg.width, 3)
            if msg.encoding == 'rgb8': cv_img = cv2.cvtColor(cv_img, cv2.COLOR_RGB2BGR)
        except Exception: return

        if self.video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_path = os.path.join(self.output_dir, f"record_{self.timestamp}.avi")
            self.video_writer = cv2.VideoWriter(video_path, fourcc, 15.0, (msg.width, msg.height))

        annotated_img = cv_img.copy()
        self.video_writer.write(annotated_img) 

        blurred = cv2.GaussianBlur(cv_img, (3, 3), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        gray_enhanced = self.clahe.apply(gray)
        corners, ids, _ = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params).detectMarkers(gray_enhanced)

        current_count = len(self.collected_data['x'])
        m_cam_mark = None
        rvec = None
        tvec = None

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(annotated_img, corners, ids)
            
            # --- Board 邏輯 ---
            if self.is_board:
                target_ids = list(self.target_id)
                filtered_corners, filtered_ids = [], []
                
                for i, det_id in enumerate(ids.flatten()):
                    if det_id in target_ids:
                        filtered_corners.append(corners[i])
                        filtered_ids.append(det_id)

                if len(filtered_ids) == len(target_ids) and all(tid in filtered_ids for tid in target_ids):
                    board_corners_np = np.array(filtered_corners, dtype=np.float32).reshape(-1, 1, 4, 2)
                    board_ids_np = np.array(filtered_ids, dtype=np.int32).reshape(-1, 1)
                    obj_points, img_points = self.board.matchImagePoints(board_corners_np, board_ids_np)
                    
                    if obj_points is not None and len(obj_points) >= 4:
                        suc, rvec, tvec = cv2.solvePnP(obj_points, img_points, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
                        if suc:
                            rmat, _ = cv2.Rodrigues(rvec)
                            m_cam_mark = np.eye(4)
                            m_cam_mark[:3,:3] = rmat
                            m_cam_mark[:3,3] = tvec.flatten()

            # --- 單一標籤邏輯 ---
            else:
                for i in range(len(ids)):
                    if ids[i][0] == self.target_id:
                        half = self.marker_len_m / 2.0 
                        obj_pts = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=float)
                        suc, rvec, tvec = cv2.solvePnP(obj_pts, corners[i], self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
                        if suc:
                            rmat, _ = cv2.Rodrigues(rvec)
                            m_cam_mark = np.eye(4)
                            m_cam_mark[:3,:3] = rmat
                            m_cam_mark[:3,3] = tvec.flatten()
                            break

            # --- 數據記錄與顯示 ---
            if m_cam_mark is not None:
                cv2.drawFrameAxes(annotated_img, self.camera_matrix, self.dist_coeffs, rvec, tvec, self.marker_len_m)
                
                q_current = quaternion_from_matrix(m_cam_mark)
                roll, pitch, yaw = euler_from_quaternion(q_current)
                
                x, y, z = m_cam_mark[0,3], m_cam_mark[1,3], m_cam_mark[2,3]
                roll_deg, pitch_deg, yaw_deg = math.degrees(roll), math.degrees(pitch), math.degrees(yaw)

                self.collected_data['x'].append(x)
                self.collected_data['y'].append(y)
                self.collected_data['z'].append(z)
                self.collected_data['roll'].append(roll_deg)
                self.collected_data['pitch'].append(pitch_deg)
                self.collected_data['yaw'].append(yaw_deg)

                current_count = len(self.collected_data['x'])
                self.csv_writer.writerow([current_count, x, y, z, roll_deg, pitch_deg, yaw_deg])

        # 顯示 UI 與進度
        h, w, _ = annotated_img.shape
        text = f"Progress: {current_count} / {self.target_frames}"
        cv2.rectangle(annotated_img, (w-350, h-40), (w, h), (0,0,0), -1)
        cv2.putText(annotated_img, text, (w-340, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Accuracy Test (Press Ctrl+C to abort)", annotated_img)
        cv2.waitKey(1)

        if current_count >= self.target_frames:
            self.get_logger().info("收集完成！準備輸出圖表...")
            self.is_finished = True

    def cleanup_and_report(self):
        if self.video_writer: self.video_writer.release()
        self.csv_file.close()
        cv2.destroyAllWindows()

        if len(self.collected_data['x']) == 0:
            print("未收集到任何有效資料。")
            return

        stats = {}
        for key, vals in self.collected_data.items():
            arr = np.array(vals)
            stats[key] = { 'median': np.median(arr), 'std': np.std(arr) }

        report_path = os.path.join(self.output_dir, f"report_{self.timestamp}.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=== 6D Pose Accuracy Test Report ===\n")
            f.write(f"收集資料數: {self.target_frames}\n")
            f.write("-" * 45 + "\n")
            f.write(f"{'Axis':<8} | {'Median':<15} | {'Std Dev':<15}\n")
            f.write("-" * 45 + "\n")
            for k in ['x', 'y', 'z', 'roll', 'pitch', 'yaw']:
                unit = "m" if k in ['x','y','z'] else "deg"
                f.write(f"{k.upper():<8} | {stats[k]['median']:<10.5f} {unit:<4} | {stats[k]['std']:<10.5f}\n")
            f.write("-" * 45 + "\n")
        
        print(f"報告已儲存至: {report_path}")
        self.plot_results(stats)

    def plot_results(self, stats):
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        fig.suptitle('6D Pose Stability Trend', fontsize=16)
        keys = ['x', 'y', 'z', 'roll', 'pitch', 'yaw']
        units = ['m', 'm', 'm', 'deg', 'deg', 'deg']
        
        for i, key in enumerate(keys):
            ax = axs[i // 3, i % 3]
            ax.plot(self.collected_data[key], label=key.upper(), color='tab:blue', linewidth=1)
            med = stats[key]['median']
            std = stats[key]['std']
            ax.axhline(med, color='r', linestyle='--', label='Median')
            ax.set_title(f"{key.upper()} (Med: {med:.4f} {units[i]}, Std: {std:.4f})", fontsize=10)
            ax.set_xlabel("Frame")
            ax.set_ylabel(units[i])
            ax.grid(True, alpha=0.3)
            ax.legend()
        plt.tight_layout()
        plt.show()

def main(args=None):
    rclpy.init(args=args)
    with open(os.path.join(os.path.dirname(__file__), 'config.json'), 'r') as f:
        config = json.load(f)
    node = AccuracyTester(config)
    try:
        while rclpy.ok() and not node.is_finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup_and_report()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()