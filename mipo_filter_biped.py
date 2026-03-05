"""
MIPO Filter - Biped Wheel Robot Adaptation
原始版本針對四足機器人 (FL/FR/RL/RR, 3-DOF legs with foot contact)
本版本改編為雙足輪機器人 (L/R, 3-DOF legs: thigh+calf+wheel)

主要差異：
  - 腿數: 4 -> 2 (L / R)
  - 關節: hip+thigh+calf -> thigh+calf+wheel (無 hip abduction)
  - 接觸點: 點接觸足端 -> 輪子接觸 (wheel radius = 0.07m)
  - 狀態維度: 52 -> 33
    pos(3) + vel(3) + euler(3) +
    wheel1_pos(3) + wheel1_vel(3) +
    wheel2_pos(3) + wheel2_vel(3) +
    body_ba(3) + body_bg(3) +
    wheel1_ba(3) + wheel2_ba(3) = 33
  - 控制輸入: 19 -> 13
    body_gyro(3) + body_acc(3) + wheel1_acc(3) + wheel2_acc(3) + hk(1) = 13
  - 量測維度: 45 -> 23
    2 腿 × 11 + 1 yaw = 23
"""

import numpy as np
import casadi as ca
import pinocchio


class MIPOFilterBiped:
    """
    Multi-IMU Proprioceptive Odometry Filter for Biped Wheel Robot

    Robot: Pineapple biped wheel robot
      - 2 legs: L (Left) and R (Right)
      - Each leg: thigh_joint + calf_joint + wheel_joint (all revolute, Y-axis)
      - Wheel radius: 0.07 m
      - No hip abduction joint (sagittal plane motion only)

    URDF joint hierarchy (from pineapple_6dof.urdf):
      base_link
        └─ R_thigh_joint (y=-0.085)  → R_thigh_link
              └─ R_calf_joint (z=-0.180)    → R_calf_link
                    └─ R_wheel_joint (z=-0.180)  → R_wheel_link
        └─ L_thigh_joint (y=+0.085)  → L_thigh_link
              └─ L_calf_joint (z=-0.180)    → L_calf_link
                    └─ L_wheel_joint (z=-0.180)  → L_wheel_link
    """

    # Wheel radius [m]
    WHEEL_RADIUS = 0.07

    def __init__(self, config, urdf_path):
        """
        Args:
            config: dict with filter parameters (see default_config() for keys)
            urdf_path: path to pineapple_6dof.urdf
        """
        self.config = config
        self.mipo_use_wheel_ang_contact_model = self.config.get('mipo_use_wheel_ang_contact_model', 1)

        # Load Pinocchio model
        self.pin_model = pinocchio.buildModelFromUrdf(urdf_path)
        self.pin_data = self.pin_model.createData()

        self._extract_robot_parameters()
        self._setup_casadi_kinematics()
        self.mipo_conf_init()

    def _extract_robot_parameters(self):
        """
        從 Pinocchio model 提取雙足輪機器人的運動學參數。

        對應四足版本的 _extract_robot_parameters，但：
          - 無 hip abduction joint (d=0, ox/oy 直接是 thigh joint offset)
          - 末端是 wheel_joint，而非 foot frame
          
        參數提取邏輯：
          1. thigh_joint placement  → (ox, oy, oz_t): thigh joint 相對 base 的位置
          2. calf_joint placement   → (dy_c, lt): calf joint 相對 thigh 的位置
          3. wheel_joint placement  → (dy_w, lc): wheel joint 相對 calf 的位置
        """
        # Leg order: index 0 = L (Left), index 1 = R (Right)
        # (匹配 XML sensor 及 joint state 的順序: L前R後)
        leg_prefixes = ['L', 'R']

        self.ox_list   = []   # thigh joint X offset from base
        self.oy_list   = []   # thigh joint Y offset from base
        self.oz_t_list = []   # thigh joint Z offset from base (small, ~0.049 m)
        self.lt_list   = []   # thigh length   = |z| of calf  joint in thigh frame
        self.dy_c_list = []   # calf  Y offset =  y  of calf  joint in thigh frame
        self.lc_list   = []   # calf  length   = |z| of wheel joint in calf  frame
        self.dy_w_list = []   # wheel Y offset =  y  of wheel joint in calf  frame

        for prefix in leg_prefixes:
            # 1. 獲取 thigh joint 的位置（相對於 base_link）
            thigh_jname = f"{prefix}_thigh_joint"
            if self.pin_model.existJointName(thigh_jname):
                jid = self.pin_model.getJointId(thigh_jname)
                placement = self.pin_model.jointPlacements[jid]
                self.ox_list.append(float(placement.translation[0]))
                self.oy_list.append(float(placement.translation[1]))
                self.oz_t_list.append(float(placement.translation[2]))
        
            # 2. 獲取 calf joint 的位置（thigh length & calf Y offset）
            calf_joint_name = f"{prefix}_calf_joint"
            if self.pin_model.existJointName(calf_joint_name):
                jid = self.pin_model.getJointId(calf_joint_name)
                placement = self.pin_model.jointPlacements[jid]
                self.lt_list.append(abs(float(placement.translation[2])))
                self.dy_c_list.append(float(placement.translation[1]))
            
            # 3. 獲取 wheel joint 的位置（calf length & wheel Y offset）
            wheel_joint_name = f"{prefix}_wheel_joint"
            if self.pin_model.existJointName(wheel_joint_name):
                jid = self.pin_model.getJointId(wheel_joint_name)
                placement = self.pin_model.jointPlacements[jid]
                # Calf length 通常在 Z 方向（負值）
                self.lc_list.append(abs(float(placement.translation[2])))
                self.dy_w_list.append(float(placement.translation[1]))

        # Average (L/R should be symmetric in magnitude)
        self.lt   = float(np.mean(self.lt_list))
        self.lc   = float(np.mean(self.lc_list))

        print("Extracted biped robot parameters from URDF:")
        print(f"  Leg order          : {leg_prefixes}")
        print(f"  Thigh X offsets ox : {self.ox_list}")
        print(f"  Thigh Y offsets oy : {self.oy_list}")
        print(f"  Thigh Z offsets oz : {self.oz_t_list}")
        print(f"  Calf  Y offsets dy_c: {self.dy_c_list}")
        print(f"  Wheel Y offsets dy_w: {self.dy_w_list}")
        print(f"  Thigh lengths lt   : {self.lt_list}  (avg={self.lt:.4f})")
        print(f"  Calf  lengths lc   : {self.lc_list}  (avg={self.lc:.4f})")
        print(f"  Wheel radius       : {self.WHEEL_RADIUS}")

    # ------------------------------------------------------------------
    # 2. Build CasADi FK & Jacobian for each leg
    # ------------------------------------------------------------------
    def _setup_casadi_kinematics(self):
        """
        建立每條腿的 CasADi 符號 FK 和 Jacobian。

        雙足機器人 FK 推導（所有關節軸為 Y 軸，無 hip abduction）:

          URDF 關節鏈 (R 腿, 各 joint 的 local offset):
            R_thigh_joint: [ox,   oy,    oz_t]  (from base)
            R_calf_joint:  [~0,   dy_c,  -lt]   (in thigh frame)
            R_wheel_joint: [0,    dy_w,  -lc]   (in calf  frame)

          p_wheel = p_thigh + R_y(q1) @ ( [0, dy_c, -lt] + R_y(q2) @ [0, dy_w, -lc] )

          展開後（Y 軸旋轉不改變 Y 分量）:
            inner = [-lc*s2,  dy_c+dy_w,  -lt-lc*c2]
            R_y(q1) @ inner:
              x: -lc*s2*c1 - (lt+lc*c2)*s1
              y: dy_c + dy_w                  (Y invariant under R_y)
              z:  lc*s2*s1 - (lt+lc*c2)*c1

          最終：
            x_bf = ox - lc*s2*c1 - (lt+lc*c2)*s1
            y_bf = oy + dy_c + dy_w             (constant)
            z_bf = oz_t + lc*s1*s2 - (lt+lc*c2)*c1

          已驗證：與 Pinocchio FK 誤差 < 0.0001 m。
        """
        self.fk_casadi_funcs = []
        self.jac_casadi_funcs = []

        for leg_id in range(2):
            # Symbolic joint angles
            # q3 (wheel spin) does not affect wheel-center position
            q = ca.SX.sym('q', 3)   # [thigh, calf, wheel]

            ox   = self.ox_list[leg_id]
            oy   = self.oy_list[leg_id]
            oz_t = self.oz_t_list[leg_id]
            dy_c = self.dy_c_list[leg_id]
            dy_w = self.dy_w_list[leg_id]
            lt   = self.lt
            lc   = self.lc

            q1 = q[0]   # thigh angle
            q2 = q[1]   # calf angle
            # q3 = q[2]  # wheel angle (unused in position FK)

            s1, c1 = ca.sin(q1), ca.cos(q1)
            s2, c2 = ca.sin(q2), ca.cos(q2)

            # Wheel-center position in body frame
            # Derived from: p = p_thigh + R_y(q1) @ ([0,dy_c,-lt] + R_y(q2)@[0,dy_w,-lc])
            x_bf = ox + (-lc * s2) * c1 - (lt + lc * c2) * s1
            y_bf = oy + dy_c + dy_w           # Y is invariant under R_y rotations
            z_bf = oz_t + lc * s1 * s2 - (lt + lc * c2) * c1

            wheel_center_pos = ca.vertcat(x_bf, y_bf, z_bf)

            # CasADi Function: FK (wheel center)
            fk_func = ca.Function(f'fk_leg{leg_id}', [q], [wheel_center_pos])
            self.fk_casadi_funcs.append(fk_func)

            # Jacobian ∂pos/∂q  (3×3; column 2 = 0 since q3 doesn't affect pos)
            jac = ca.jacobian(wheel_center_pos, q)
            jac_func = ca.Function(f'jac_leg{leg_id}', [q], [jac])
            self.jac_casadi_funcs.append(jac_func)

        print("CasADi biped kinematics functions created successfully!")

    def mipo_conf_init(self):
        """
        初始化 EKF 的狀態向量、協方差矩陣和 CasADi 符號函數。

        State vector (34 dims):
          [0:3]   position          (world frame)
          [3:6]   velocity          (world frame)
          [6:9]   euler angles      [roll, pitch, yaw]
          [9:12]  wheel1 (L) pos    (world frame)
          [12:15] wheel1 (L) vel    (world frame)
          [15:18] wheel2 (R) pos    (world frame)
          [18:21] wheel2 (R) vel    (world frame)
          [21:24] body acc bias
          [24:27] body gyro bias
          [27:30] wheel1 acc bias
          [30:33] wheel2 acc bias
          [33]    time counter

        Layout:
          pos(3) + vel(3) + euler(3) +
          w1_pos(3) + w1_vel(3) +
          w2_pos(3) + w2_vel(3) +
          body_ba(3) + body_bg(3) +
          w1_ba(3) + w2_ba(3) +
          time(1) = 34
        """
        # ----- dimensions -----
        self.state_size = 34       # 33 state + 1 time
        self.num_legs   = 2
        self.meas_per_leg = 11     # same structure as original (10 used + 1 reserved)
        self.meas_size  = self.num_legs * self.meas_per_leg + 1  # = 23 (+ 1 yaw)
        self.ctrl_size  = 13       # gyro(3)+acc(3)+w1_acc(3)+w2_acc(3)+hk(1)

        # ----- initial Q1 (process noise, dt-scaled later) -----
        self.Q1 = np.diag([
            *[1e-4] * 3,    # position
            *[1e-2] * 3,    # velocity
            *[1e-6] * 3,    # euler
            *[1e-4] * 2,    # wheel1 pos xy
            1e-4,           # wheel1 pos z
            *[1e-4] * 2,    # wheel1 vel xy
            1e-4,           # wheel1 vel z
            *[1e-4] * 2,    # wheel2 pos xy
            1e-4,           # wheel2 pos z
            *[1e-4] * 2,    # wheel2 vel xy
            1e-4,           # wheel2 vel z
            *[1e-4] * 3,    # body acc bias
            *[1e-4] * 3,    # body gyro bias
            *[1e-4] * 3,    # wheel1 acc bias
            *[1e-4] * 3,    # wheel2 acc bias
            0,              # time
        ])

        # ----- Q2 (control noise) -----
        self.Q2 = np.diag([
            *[1e-4] * 3,    # body gyro
            *[1e-4] * 3,    # body acc
            *[1e-4] * 3,    # wheel1 acc
            *[1e-4] * 3,    # wheel2 acc
            0,              # hk
        ])

        # ----- R (measurement noise) -----
        self.R = 1e-2 * np.eye(self.meas_size)

        # ----- CasADi symbolic functions -----
        x_sym      = ca.SX.sym('x', self.state_size)
        u_k_sym    = ca.SX.sym('u_k',  self.ctrl_size)
        u_k1_sym   = ca.SX.sym('u_k1', self.ctrl_size)
        dt_sym     = ca.SX.sym('dt')

        # Process model via RK4
        x_next_sym = self._rk4_integration_casadi(x_sym, u_k_sym, u_k1_sym, dt_sym)
        self.f_casadi     = ca.Function('f',     [x_sym, u_k_sym, u_k1_sym, dt_sym], [x_next_sym])
        self.F_jac_casadi = ca.Function('F_jac', [x_sym, u_k_sym, u_k1_sym, dt_sym],
                                        [ca.jacobian(x_next_sym, x_sym)])
        self.B_jac_casadi = ca.Function('B_jac', [x_sym, u_k_sym, u_k1_sym, dt_sym],
                                        [ca.jacobian(x_next_sym, u_k_sym)])

        # Measurement model
        joint_angles_sym = ca.SX.sym('phik',     6)   # [L_thigh,L_calf,L_wheel, R_thigh,R_calf,R_wheel]
        wk_sym           = ca.SX.sym('wk',       3)   # body angular velocity
        joint_vels_sym   = ca.SX.sym('dphik',    6)   # joint velocities
        yawk_sym         = ca.SX.sym('yaw',      1)   # yaw from IMU
        gyro_wheels_sym  = ca.SX.sym('wheel_gyro', 6) # wheel IMU gyro [L(3), R(3)]

        y_sym = self._measurement_model_casadi(
            x_sym, wk_sym, joint_angles_sym, joint_vels_sym, yawk_sym, gyro_wheels_sym
        )
        self.h_casadi = ca.Function(
            'meas',
            [x_sym, wk_sym, joint_angles_sym, joint_vels_sym, yawk_sym, gyro_wheels_sym],
            [y_sym]
        )
        H_sym = ca.jacobian(y_sym, x_sym)
        self.H_jac_casadi = ca.Function(
            'meas_jac',
            [x_sym, wk_sym, joint_angles_sym, joint_vels_sym, yawk_sym, gyro_wheels_sym],
            [H_sym]
        )

        # Wheel IMU frame → body frame rotation matrices
        # R_wheel_link: IMU mounted with rotation (from xml: quat="0.0 0.0 -0.7 -0.7")
        # Approximate: wheel spins around Y; contact normal is Z.
        # Use identity as placeholder; adjust if physical IMU orientation is known.
        self.R_fm_list = [
            # L (Left) wheel IMU frame
            np.array([[-1,  0,  0],
                      [ 0,  0, -1],
                      [ 0, -1,  0]]),
            # R (Right) wheel IMU frame
            np.array([[-1,  0,  0],
                      [ 0,  0,  1],
                      [ 0,  1,  0]]),
        ]

        print(f"MIPO biped conf init: state={self.state_size}, meas={self.meas_size}, ctrl={self.ctrl_size}")

    def initialize_state(self, init_pos, init_euler, wheel_positions):
        """
        Initialize filter state and covariance.

        Args:
            init_pos:       Initial body position (3,)
            init_euler:     Initial body euler angles [roll, pitch, yaw] (3,)
            wheel_positions: Initial wheel center positions in world frame (2, 3)
        """
        self.x = np.zeros(self.state_size)
        self.x[0:3]   = init_pos
        self.x[3:6]   = np.zeros(3)            # velocity
        self.x[6:9]   = init_euler
        self.x[9:12]  = wheel_positions[0]     # wheel1 (L) pos
        self.x[12:15] = np.zeros(3)            # wheel1 (L) vel
        self.x[15:18] = wheel_positions[1]     # wheel2 (R) pos
        self.x[18:21] = np.zeros(3)            # wheel2 (R) vel
        self.x[21:33] = np.zeros(12)           # biases
        self.x[33]    = 0.0                    # time

        self.P = np.eye(self.state_size) * self.config.get('init_cov', 0.1)
        # Tighter initial covariance for biases
        self.P[21:33, 21:33] = np.eye(12) * self.config.get('init_bias_cov', 1e-4)

    def transform_wheel_imu_to_body(self, joint_angles, gyro_wheels_raw, acc_wheels_raw):
        """
        Transform wheel IMU measurements from IMU frame to body frame.

        Args:
            joint_angles:     All joint angles (6,) = [L(3), R(3)]
            gyro_wheels_raw:  Raw gyro in IMU frame (6,) = [L(3), R(3)]
            acc_wheels_raw:   Raw acc  in IMU frame (6,) = [L(3), R(3)]

        Returns:
            gyro_wheels_body: (6,)
            acc_wheels_body:  (6,)
        """
        gyro_wheels_body = np.zeros(6)
        acc_wheels_body  = np.zeros(6)

        for leg_id in range(2):
            leg_angles = joint_angles[leg_id * 3: (leg_id + 1) * 3]
            R_bf = self.get_wheel_rotation(leg_angles, leg_id)
            R_fm = self.R_fm_list[leg_id]

            gyro_imu = gyro_wheels_raw[leg_id * 3: (leg_id + 1) * 3]
            acc_imu  = acc_wheels_raw [leg_id * 3: (leg_id + 1) * 3]

            gyro_wheels_body[leg_id*3:(leg_id+1)*3] = R_bf @ R_fm @ gyro_imu
            acc_wheels_body [leg_id*3:(leg_id+1)*3] = R_bf @ R_fm @ acc_imu

        return gyro_wheels_body, acc_wheels_body

    def get_wheel_rotation(self, angles, leg_id):
        """
        Wheel link rotation matrix relative to body frame.
        Since there is no hip abduction, the rotation is purely in the sagittal plane.

        Args:
            angles: [thigh, calf, wheel] (3,)
            leg_id: 0=R, 1=L

        Returns:
            R_bf: 3×3 rotation matrix (body → wheel center frame)
        """
        q1 = angles[0]   # thigh
        q2 = angles[1]   # calf

        q12 = q1 + q2
        c12 = np.cos(q12)
        s12 = np.sin(q12)

        # Rotation around Y-axis by angle (q1+q2):
        #   R_y(theta) = [[ cos, 0,  sin],
        #                 [   0, 1,    0],
        #                 [-sin, 0,  cos]]
        R_bf = np.array([
            [ c12,  0,  s12],
            [   0,  1,    0],
            [-s12,  0,  c12],
        ])

        return R_bf

    # ------------------------------------------------------------------
    # 6. EKF predict & update
    # ------------------------------------------------------------------
    def predict(self, u_k, u_k1, dt):
        """EKF Prediction step.

        Args:
            u_k:  Control at time k  (13,): [gyro(3), acc(3), w1_acc(3), w2_acc(3), hk(1)]
            u_k1: Control at time k+1 (13,)
            dt:   Time step

        Returns:
            x_pred: Predicted state (37,)
            P_pred: Predicted covariance (37×37)
        """
        x_pred = self.state_transition(self.x, u_k, u_k1, dt)

        # Jacobian F (state transition)
        F = self.compute_F_jacobian(self.x, u_k, u_k1, dt)
        
        # Jacobian B (control noise)
        B = self.compute_B_jacobian(self.x, u_k, u_k1, dt)

        self._update_process_noise(dt)

        self._update_control_noise(dt)

        self._initialize_measurement_noise(dt)

        P_pred = F @ self.P @ F.T + self.Q1 + B @ self.Q2 @ B.T

        return x_pred, P_pred

    def state_transition(self, x, u_k, u_k1, dt):
        """
        State transition function f(x, u) - using CasADi for efficiency
        x: current state
        u_k: [gyro_body(3), acc_body(3), acc_feet(12), hk(1)] (19 dims)
        u_k1: next timestep control
        """
        # Use CasADi function for state transition
        x_new = self.f_casadi(x, u_k, u_k1, dt).full().flatten()
        return x_new
    
    def compute_F_jacobian(self, x, u_k, u_k1, dt):
        """Compute state transition Jacobian using CasADi automatic differentiation"""
        # Use CasADi automatic differentiation
        F = self.F_jac_casadi(x, u_k, u_k1, dt).full()
        return F

    def compute_B_jacobian(self, x, u_k, u_k1, dt):
        """
        Compute control Jacobian using CasADi automatic differentiation
        
        B = ∂f/∂u where u = [gyro(3), acc(3), foot_acc(12), hk(1)]
        
        Args:
            x: Current state (52,)
            u_k: Current control input (19,) - [gyro(3), acc(3), foot_acc(12), hk(1)]
            u_k1: Next control input (19,)
            dt: Time step (separate parameter, not in u_k)
            
        Returns:
            B: Control Jacobian (52, 19)
        """
        # Use CasADi automatic differentiation
        B = self.B_jac_casadi(x, u_k, u_k1, dt).full()
        return B

    def _update_process_noise(self, dt):
        cfg = self.config
        q1_diag = []

        # Position (3)
        q1_diag.extend([cfg['proc_n_pos'] * dt] * 2)   # pos x, y
        q1_diag.append( cfg['proc_n_pos'] * dt)         # pos z

        # Velocity (3)
        q1_diag.append(cfg['proc_n_vel_xy'] * dt)       # vel x
        q1_diag.append(cfg['proc_n_vel_xy'] * dt)       # vel y
        q1_diag.append(cfg['proc_n_vel_z']  * dt)       # vel z

        # Euler angles (3)
        q1_diag.extend([cfg['proc_n_ang'] * dt] * 3)

        # Wheel positions and velocities (2 wheels × 6)
        for _ in range(2):
            q1_diag.extend([cfg['proc_n_wheel_pos'] * dt] * 2)  # wheel pos x, y
            q1_diag.append( cfg['proc_n_wheel_pos'] * dt)        # wheel pos z
            q1_diag.extend([cfg['proc_n_wheel_vel'] * dt] * 2)  # wheel vel x, y
            q1_diag.append( cfg['proc_n_wheel_vel'] * dt)        # wheel vel z

        # Body biases (6)
        q1_diag.extend([cfg['proc_n_ba'] * dt] * 3)    # body acc bias
        q1_diag.extend([cfg['proc_n_bg'] * dt] * 3)    # body gyro bias

        # Wheel acc biases (2 wheels × 3)
        q1_diag.extend([cfg['proc_n_wheel1_ba'] * dt] * 3)  # wheel1 acc bias
        q1_diag.extend([cfg['proc_n_wheel2_ba'] * dt] * 3)  # wheel2 acc bias

        # Time (1)
        q1_diag.append(0)          # time

        self.Q1 = np.diag(q1_diag)

    def _update_control_noise(self, dt):
        cfg = self.config
        q2_diag = []

        q2_diag.extend([cfg['ctrl_n_gyro'] * dt] * 3)        # body gyro (3)
        q2_diag.extend([cfg['ctrl_n_acc']  * dt] * 3)        # body acc  (3)

        q2_diag.extend([cfg['ctrl_n_wheel1_acc'] * dt] * 3)  # wheel1 acc (3)
        q2_diag.extend([cfg['ctrl_n_wheel2_acc'] * dt] * 3)  # wheel2 acc (3)
        
        q2_diag.append(0)                                      # hk

        self.Q2 = np.diag(q2_diag)

    def _initialize_measurement_noise(self, dt):
        """Set tighter noise on zero-velocity and height constraints."""
        cfg = self.config

        self.R = 1e-2 * np.eye(self.meas_size)
        for i in range(self.num_legs):
            # Zero-velocity slots: indices 6,7,8 per leg
            idx_vel_start = i * self.meas_per_leg + 6
            self.R[idx_vel_start:idx_vel_start+3, idx_vel_start:idx_vel_start+3] = \
                cfg['meas_n_zero_vel'] * np.eye(3)
            # Wheel height slot: index 9 per leg
            idx_height = i * self.meas_per_leg + 9
            self.R[idx_height, idx_height] = cfg['meas_n_wheel_height']

    def update(self, x_pred, P_pred, wk, joint_angles, joint_vels, yawk, gyro_wheels):
        """EKF Update step.

        Args:
            x_pred:       Predicted state (34,)
            P_pred:       Predicted covariance (34×34)
            wk:           Body angular velocity (3,)
            joint_angles: Joint angles (6,)  [L_thigh,L_calf,L_wheel, R_thigh,R_calf,R_wheel]
            joint_vels:   Joint velocities (6,)
            yawk:         Yaw measurement (scalar or (1,))
            gyro_wheels:  Wheel gyro measurements in body frame (6,)
            
        Note:
            No Mahalanobis outlier rejection for biped wheel robot.
            Reason: Base is near ground, wheels continuously rolling.
            Unlike quadruped with stationary foot contacts, wheel rolling
            constraint is always active and should not be rejected.
        """

        y_pred = self.measurement_model(x_pred, wk, joint_angles, joint_vels, yawk, gyro_wheels)
        H      = self.compute_H_jacobian(x_pred, wk, joint_angles, joint_vels, yawk, gyro_wheels)

        S = H @ P_pred @ H.T + self.R
        y = y_pred   # residuals

        # Kalman gain (use all measurements, no outlier rejection)
        K = P_pred @ H.T @ np.linalg.inv(S)
        update = K @ y

        # State update
        # All residuals are defined as (z - h(x)), so we subtract the correction
        self.x = x_pred - update
        
        # Covariance update (Joseph form for numerical stability)
        # I_KH = np.eye(self.state_size) - K @ H
        # self.P = I_KH @ P_pred @ I_KH.T + K @ self.R @ K.T
        self.P = (np.eye(self.state_size) - P_pred @ H.T @ np.linalg.inv(S) @ H) @ P_pred
        
        # Ensure symmetry
        self.P = (self.P + self.P.T) / 2

    def measurement_model(self, x, wk, joint_angles, joint_vels, yawk, gyro_wheels):
        """NumPy wrapper around CasADi measurement model (returns residuals)."""
        y_casadi = self.h_casadi(x, wk, joint_angles, joint_vels, yawk, gyro_wheels)
        return np.array(y_casadi.full()).flatten()

    def compute_H_jacobian(self, x, wk, joint_angles, joint_vels, yawk, gyro_wheels):
        """Compute measurement Jacobian via CasADi AD."""
        H = self.H_jac_casadi(x, wk, joint_angles, joint_vels, yawk, gyro_wheels)
        return np.array(H.full())

    # ------------------------------------------------------------------
    # 9. CasADi process dynamics (RK4 + dynamics)
    # ------------------------------------------------------------------
    def _rk4_integration_casadi(self, x, u_k, u_k1, dt):
        """RK4 integration of process dynamics."""
        u_avg = 0.5 * (u_k + u_k1)

        k1 = self._process_dynamics_casadi(x,              u_k)
        k2 = self._process_dynamics_casadi(x + dt*k1/2,    u_avg)
        k3 = self._process_dynamics_casadi(x + dt*k2/2,    u_avg)
        k4 = self._process_dynamics_casadi(x + dt*k3,      u_k1)
        x_next = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return x_next

    def _process_dynamics_casadi(self, x, u):
        """
        Continuous-time dynamics dx/dt = f(x, u) for biped wheel robot.

        State layout:
          x[0:3]  = pos         x[3:6]   = vel
          x[6:9]  = euler       x[9:12]  = w1_pos
          x[12:15]= w1_vel      x[15:18] = w2_pos
          x[18:21]= w2_vel      x[21:24] = body_ba
          x[24:27]= body_bg     x[27:30] = w1_ba
          x[30:33]= w2_ba       x[33]    = time

        Control layout (13):
          u[0:3]  = gyro_body   u[3:6]   = acc_body
          u[6:9]  = w1_acc      u[9:12]  = w2_acc
          u[12]   = hk
        """
        pos    = x[0:3]
        vel    = x[3:6]
        euler  = x[6:9]

        w1_pos = x[9:12]
        w1_vel = x[12:15]
        w2_pos = x[15:18]
        w2_vel = x[18:21]

        body_ba = x[21:24]
        body_bg = x[24:27]

        w1_ba   = x[27:30]
        w2_ba   = x[30:33]

        gyro_body = u[0:3]  - body_bg
        acc_body  = u[3:6]  - body_ba

        w1_acc    = u[6:9]  - w1_ba
        w2_acc    = u[9:12] - w2_ba

        euler_dot = self._euler_rate_casadi(euler, gyro_body)
        R_wb      = self._euler_to_rot_casadi(euler)

        gravity_vec = ca.vertcat(0, 0, 9.81)
        acc_world = ca.mtimes(R_wb, acc_body) - gravity_vec

        w1_vel_dot = ca.mtimes(R_wb, w1_acc) - gravity_vec
        w2_vel_dot = ca.mtimes(R_wb, w2_acc) - gravity_vec

        x_dot = ca.vertcat(
            vel,                    # d(pos)/dt
            acc_world,              # d(vel)/dt
            euler_dot,              # d(euler)/dt
            w1_vel,                 # d(w1_pos)/dt
            w1_vel_dot,             # d(w1_vel)/dt
            w2_vel,                 # d(w2_pos)/dt
            w2_vel_dot,             # d(w2_vel)/dt
            ca.SX.zeros(3, 1),     # d(body_ba)/dt = 0
            ca.SX.zeros(3, 1),     # d(body_bg)/dt = 0
            ca.SX.zeros(3, 1),     # d(w1_ba)/dt   = 0
            ca.SX.zeros(3, 1),     # d(w2_ba)/dt   = 0
            ca.SX.ones(1, 1),      # time counter
        )

        return x_dot

    @staticmethod
    def _euler_rate_casadi(euler, omega):
        """
        Convert body angular velocity to Euler angle rates
        euler_dot = T(euler) * omega
        
        Args:
            euler: Euler angles [roll, pitch, yaw]
            omega: Body angular velocity [wx, wy, wz]
            
        Returns:
            euler_dot: Euler angle rates
        """
        roll, pitch, yaw = euler[0], euler[1], euler[2]
        
        # Transformation matrix from body rates to Euler rates
        cr = ca.cos(roll)
        sr = ca.sin(roll)
        cp = ca.cos(pitch)
        tp = ca.tan(pitch)
        
        T = ca.vertcat(
            ca.horzcat(1, sr*tp, cr*tp),
            ca.horzcat(0, cr, -sr),
            ca.horzcat(0, sr/cp, cr/cp)
        )
        
        euler_dot = ca.mtimes(T, omega)
        return euler_dot
    
    @staticmethod
    def _euler_to_rot_casadi(euler):
        """Convert euler angles to rotation matrix using CasADi"""
        roll, pitch, yaw = euler[0], euler[1], euler[2]
        
        # Roll (rotation around X-axis)
        cr = ca.cos(roll)
        sr = ca.sin(roll)
        R_x = ca.vertcat(
            ca.horzcat(1, 0, 0),
            ca.horzcat(0, cr, -sr),
            ca.horzcat(0, sr, cr)
        )
        
        # Pitch (rotation around Y-axis)
        cp = ca.cos(pitch)
        sp = ca.sin(pitch)
        R_y = ca.vertcat(
            ca.horzcat(cp, 0, sp),
            ca.horzcat(0, 1, 0),
            ca.horzcat(-sp, 0, cp)
        )
        
        # Yaw (rotation around Z-axis)
        cy = ca.cos(yaw)
        sy = ca.sin(yaw)
        R_z = ca.vertcat(
            ca.horzcat(cy, -sy, 0),
            ca.horzcat(sy, cy, 0),
            ca.horzcat(0, 0, 1)
        )
        
        # Combined rotation: R = Rz * Ry * Rx
        return ca.mtimes([R_z, R_y, R_x])
    
    @staticmethod
    def euler_to_rot(euler):
        """
        Convert euler angles to rotation matrix (NumPy version)
        Matches CasADi version: R = Rz * Ry * Rx
        
        Args:
            euler: [roll, pitch, yaw] (3,)
            
        Returns:
            R: 3×3 rotation matrix (NumPy)
        """
        roll, pitch, yaw = euler[0], euler[1], euler[2]
        
        # Roll (rotation around X-axis)
        cr = np.cos(roll)
        sr = np.sin(roll)
        R_x = np.array([
            [1, 0, 0],
            [0, cr, -sr],
            [0, sr, cr]
        ])
        
        # Pitch (rotation around Y-axis)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        R_y = np.array([
            [cp, 0, sp],
            [0, 1, 0],
            [-sp, 0, cp]
        ])
        
        # Yaw (rotation around Z-axis)
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        R_z = np.array([
            [cy, -sy, 0],
            [sy, cy, 0],
            [0, 0, 1]
        ])
        
        # Combined rotation: R = Rz * Ry * Rx (matching CasADi version)
        return R_z @ R_y @ R_x
    
    # ------------------------------------------------------------------
    # 11. CasADi measurement model
    # ------------------------------------------------------------------
    def _measurement_model_casadi(self, x, wk, joint_angles, joint_vels, yawk, gyro_wheels):
        """
        Measurement model residuals for biped wheel robot (CasADi symbolic).

        Per wheel (11 slots):
          [0:3]  = FK position residual         (body frame)
          [3:6]  = FK velocity residual         (world frame)
          [6:9]  = Zero-velocity / gyro residual (world frame)
          [9]    = Wheel height residual
          [10]   = Reserved (zero)

        Total: 2 × 11 + 1 yaw = 23
        """
        pos   = x[0:3]
        vel   = x[3:6]
        euler = x[6:9]

        R_wb = self._euler_to_rot_casadi(euler)   # world ← body
        R_bw = R_wb.T                              # body  ← world

        wheel_positions = [x[9:12],  x[15:18]]    # [L, R] world positions
        wheel_velocities= [x[12:15], x[18:21]]    # [L, R] world velocities
        bg = x[24:27]

        residual_list = []

        for i in range(2):
            angles   = joint_angles[i*3:(i+1)*3]
            ang_vels = joint_vels  [i*3:(i+1)*3]

            # FK: wheel-center position in body frame
            p_rf = self._forward_kinematics_symbolic(angles, i)

            # Jacobian ∂p_rf/∂q
            J_rf = self._forward_kinematics_jacobian(angles, i)

            # Leg velocity in body frame: v_leg = J*dq + ω × p_rf
            omega_corr = wk - bg
            skew_omega = self._skew_symmetric(omega_corr)
            leg_v = ca.mtimes(J_rf, ang_vels) + ca.mtimes(skew_omega, p_rf)

            wpos_i = wheel_positions [i]
            wvel_i = wheel_velocities[i]

            # Residual 1-3: Position FK position residual
            # Convention: z - h(x), same as vel_residual below
            # z   = p_rf (FK position in body frame, from joint angles = "measurement")
            # h(x)= R_bw * (wpos_i - pos)  (predicted body-frame position from state)
            pos_residual = p_rf - ca.mtimes(R_bw, (wpos_i - pos))
            residual_list.append(pos_residual)

            # Residual 4-6: Velocity FK velocity residual
            # For wheels: kinematic velocity != actual velocity (wheels can roll)
            # We only use rolling constraint (residual 7-9) for velocity
            # Set this residual to zero (no kinematic velocity constraint)
            vel_residual = ca.SX.zeros(3, 1)
            residual_list.append(vel_residual)

            # Residual 7-9: Wheel gyro-based rolling constraint
            wheel_w_body = gyro_wheels[i*3:(i+1)*3]
            
            if self.mipo_use_wheel_ang_contact_model == 1:
                # Rolling no-slip constraint: v_contact = v_wheel_center + ω × r_contact = 0
                # => v_wheel_center = -ω × r_contact
                # For wheels on flat ground: contact point is directly below wheel center
                wheel_w_world = ca.mtimes(R_wb, wheel_w_body)
                
                # Contact vector: from wheel center TO ground contact point
                # In world frame: [0, 0, -r] (downward)
                # No-slip: v_wheel = -ω × [0, 0, -r] = ω × [0, 0, r]
                r_contact = ca.vertcat(0, 0, self.WHEEL_RADIUS)  # Changed sign!
                
                # Expected wheel center velocity from rolling constraint
                vel_from_spin = ca.cross(wheel_w_world, r_contact)
                
                # Residual: measured velocity - predicted velocity from rolling
                gyro_vel_residual = wvel_i - vel_from_spin
            else:
                # Simple zero-velocity constraint (wheel in contact = 0 slip)
                gyro_vel_residual = wvel_i

            residual_list.append(gyro_vel_residual)

            # Residual 10: Wheel-center height = wheel_radius (when on flat ground)
            # world-frame z of wheel center should equal WHEEL_RADIUS (not 0!)
            # cf. quadruped: foot_pos_i[2] = 0 because foot touches ground
            # here wheel center is WHEEL_RADIUS above ground
            height_residual = wpos_i[2] - self.WHEEL_RADIUS
            residual_list.append(height_residual)

            # Residual 11: Reserved
            residual_list.append(ca.SX.zeros(1, 1))

        # Yaw residual: h(x) - z = euler[2] - yaw_measurement (wrapped to [-π, π])
        yaw_residual = yawk - euler[2]
        yaw_residual = ca.atan2(ca.sin(yaw_residual), ca.cos(yaw_residual))
        residual_list.append(yaw_residual)

        return ca.vertcat(*residual_list)

    # ------------------------------------------------------------------
    # 12. FK wrappers (CasADi)
    # ------------------------------------------------------------------
    def _forward_kinematics_symbolic(self, angles, leg_id):
        """Return CasADi symbolic wheel-center position."""
        return self.fk_casadi_funcs[leg_id](angles)

    def _forward_kinematics_jacobian(self, angles, leg_id):
        """Return CasADi symbolic Jacobian (3×3)."""
        return self.jac_casadi_funcs[leg_id](angles)

    def forward_kinematics(self, angles, leg_id):
        """NumPy forward kinematics using Pinocchio (for debugging)."""
        q = np.zeros(self.pin_model.nq)

        joint_names_leg = [
            ['L_thigh_joint', 'L_calf_joint', 'L_wheel_joint'],
            ['R_thigh_joint', 'R_calf_joint', 'R_wheel_joint'],
        ]

        for i, jname in enumerate(joint_names_leg[leg_id]):
            if self.pin_model.existJointName(jname):
                jid = self.pin_model.getJointId(jname)
                q[jid - 1] = angles[i]

        pinocchio.forwardKinematics(self.pin_model, self.pin_data, q)
        pinocchio.updateFramePlacements(self.pin_model, self.pin_data)

        # Get wheel link frame position (approximate wheel center)
        wheel_link_names = ['L_wheel_link', 'R_wheel_link']
        link_name = wheel_link_names[leg_id]

        # Search by frame name
        for fid in range(len(self.pin_model.frames)):
            if self.pin_model.frames[fid].name == link_name:
                return self.pin_data.oMf[fid].translation.copy()

        # Fallback: use joint placement
        jid = self.pin_model.getJointId(
            ['L_wheel_joint', 'R_wheel_joint'][leg_id]
        )
        return self.pin_data.oMi[jid].translation.copy()

    @staticmethod
    def _skew_symmetric(v):
        return ca.vertcat(
            ca.horzcat( 0,    -v[2],  v[1]),
            ca.horzcat( v[2],  0,    -v[0]),
            ca.horzcat(-v[1],  v[0],  0   ),
        )
