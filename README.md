# Multi-IMU Proprioceptive Odometry — Pineapple

A MuJoCo-based reinforcement learning simulation for a wheeled biped robot, featuring multi-IMU proprioceptive odometry (MIPO).

## 專案結構

```
├── mujoco_rl_him.py          # 主模擬程式
├── mipo_filter_biped.py      # MIPO 濾波器
├── keyboard_controller.py    # 鍵盤控制器
├── config/
│   └── biped_wheel_him.yaml  # 模擬參數設定
├── pre_train/
│   └── him/
│       └── policy_*.pt       # 預訓練策略模型
├── xml/
│   └── him/
│       ├── scene.xml         # MuJoCo 場景描述
│       └── quick_biped_wheel.xml
└── urdf/
    └── quick_bipedal.urdf
```

## 環境需求

- Python 3.8+
- [MuJoCo](https://mujoco.org/)
- PyTorch
- NumPy
- SciPy
- Matplotlib
- PyYAML

安裝相依套件：

```bash
pip install mujoco torch numpy scipy matplotlib pyyaml
```

## 使用方法

```bash
python3 mujoco_rl_him.py config/biped_wheel_him.yaml
```

## 鍵盤控制

模擬視窗開啟後，可使用鍵盤即時調整機器人指令速度（詳見 `keyboard_controller.py`）。

## 設定檔說明（`config/biped_wheel_him.yaml`）

| 參數 | 說明 |
|---|---|
| `policy_path` | 預訓練策略模型路徑 |
| `xml_path` | MuJoCo 場景 XML 路徑 |
| `simulation_duration` | 模擬總時長（秒） |
| `simulation_dt` | 模擬時間步長（秒） |
| `control_decimation` | 控制更新頻率倍數（50 Hz） |
| `kps` / `kds` | 各關節 PD 控制增益 |
| `default_angles` | 關節預設角度 |
| `cmd_init` | 初始指令速度 `[vx, vy, wz]` |
