import time

import mujoco.viewer
import mujoco
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt
import argparse
from scipy.spatial.transform import Rotation as R
from keyboard_controller import KeyboardController
from mipo_filter_biped import MIPOFilterBiped

# from gamepaded import gamepad_reader
NUM_MOTOR = 6

names_joints = ["L_thigh_joint", "L_calf_joint", "L_wheel_joint", "R_thigh_joint", "R_calf_joint", "R_wheel_joint"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def calculate_com_in_base_frame(model, data, base_body_id):
    total_mass = 0.0
    com_sum = np.zeros(3)

    # Get base position and rotation
    base_pos = data.xipos[base_body_id]  # Position of the base in world coordinates
    base_rot = data.ximat[base_body_id].reshape(3, 3)  # Rotation matrix of the base

    for i in range(model.nbody):
        # Get body mass and world COM position
        mass = model.body_mass[i]
        world_com = data.xipos[i]

        # Transform COM to base coordinates
        local_com = world_com - base_pos  # Translate to base origin
        local_com = base_rot.T @ local_com  # Rotate into base frame

        # Accumulate mass-weighted positions
        com_sum += mass * local_com
        total_mass += mass

    # Compute overall COM in base coordinates
    center_of_mass_base = com_sum / total_mass
    return center_of_mass_base

def quat_rotate_inverse(q, v):
    """
    Rotate a vector by the inverse of a quaternion.
    Direct translation from the PyTorch version to NumPy.
    
    Args:
        q: The quaternion in (w, x, y, z) format. Shape is (..., 4).
        v: The vector in (x, y, z) format. Shape is (..., 3).
        
    Returns:
        The rotated vector in (x, y, z) format. Shape is (..., 3).
    """
    q_w = q[..., 0]
    q_vec = q[..., 1:]
    
    # Equivalent to (2.0 * q_w**2 - 1.0).unsqueeze(-1)
    term1 = 2.0 * np.square(q_w) - 1.0
    term1_expanded = np.expand_dims(term1, axis=-1)
    a = v * term1_expanded
    
    # Equivalent to torch.cross(q_vec, v, dim=-1) * q_w.unsqueeze(-1) * 2.0
    q_w_expanded = np.expand_dims(q_w, axis=-1)
    b = np.cross(q_vec, v) * q_w_expanded * 2.0
    
    # Equivalent to the torch.bmm or torch.einsum operations
    # This calculates the dot product between q_vec and v
    dot_product = np.sum(q_vec * v, axis=-1)
    dot_product_expanded = np.expand_dims(dot_product, axis=-1)
    c = q_vec * dot_product_expanded * 2.0
    
    return a - b + c

def get_gravity_orientation(quaternion):
    """
    Get the gravity vector in the robot's base frame.
    Uses the exact algorithm from your PyTorch code.
    
    Args:
        quaternion: Quaternion in (w, x, y, z) format.
        
    Returns:
        3D gravity vector in the robot's base frame.
    """
    # Ensure quaternion is a numpy array
    quaternion = np.array(quaternion)
    
    # Standard gravity vector in world frame (pointing down)
    gravity_world = np.array([0, 0, -1])
    
    # Handle both single quaternion and batched quaternions
    if quaternion.shape == (4,):
        quaternion = quaternion.reshape(1, 4)
        gravity_world = gravity_world.reshape(1, 3)
        result = quat_rotate_inverse(quaternion, gravity_world)[0]
    else:
        gravity_world = np.broadcast_to(gravity_world, quaternion.shape[:-1] + (3,))
        result = quat_rotate_inverse(quaternion, gravity_world)
    
    return result

def quat_to_rot_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert input quaternion to rotation matrix.

    Args:
        quat (np.ndarray): Input quaternion (w, x, y, z).

    Returns:
        np.ndarray: A 3x3 rotation matrix.
    """
    q = np.array(quat, dtype=np.float64, copy=True)
    nq = np.dot(q, q)
    if nq < 1e-10:
        return np.identity(3)
    q *= np.sqrt(2.0 / nq)
    q = np.outer(q, q)
    return np.array(
        (
            (1.0 - q[2, 2] - q[3, 3], q[1, 2] - q[3, 0], q[1, 3] + q[2, 0]),
            (q[1, 2] + q[3, 0], 1.0 - q[1, 1] - q[3, 3], q[2, 3] - q[1, 0]),
            (q[1, 3] - q[2, 0], q[2, 3] + q[1, 0], 1.0 - q[1, 1] - q[2, 2]),
        ),
        dtype=np.float64,
    )

def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands"""
    return (target_q - q) * kp + (target_dq - dq) * kd


def extract_sensors():
    return {
        "qpos":          np.array([get_sensor_data(f"{j}_p").cpu().numpy() for j in names_joints]).flatten(),
        "qvel":          np.array([get_sensor_data(f"{j}_v").cpu().numpy() for j in names_joints]).flatten(),
        "qtorque":       np.array([get_sensor_data(f"{j}_t").cpu().numpy() for j in names_joints]).flatten(),

        "base_quat":     get_sensor_data("orientation").cpu().numpy(),
        "base_ang_vel":  get_sensor_data("base_ang_vel").cpu().numpy(),
        "base_acc":      get_sensor_data("base_acc").cpu().numpy(),

        "lwheel_ang":    get_sensor_data("imu_Lwheel_gyro").cpu().numpy(),
        "lwheel_acc":    get_sensor_data("imu_Lwheel_acc").cpu().numpy(),
        "rwheel_ang":    get_sensor_data("imu_Rwheel_gyro").cpu().numpy(),
        "rwheel_acc":    get_sensor_data("imu_Rwheel_acc").cpu().numpy(),

        "mocap_pos_body":     get_sensor_data("frame_pos").cpu().numpy(),
        "mocap_vel_body":     get_sensor_data("frame_vel").cpu().numpy(),
        "mocap_quat_body":    get_sensor_data("orientation").cpu().numpy(),

        "mocap_pos_rwheel": get_sensor_data("frame_pos_Rwheel").cpu().numpy(),
        "mocap_quat_rwheel": get_sensor_data("imu_Rwheel_quat_norot").cpu().numpy(),
    }

def get_sensor_data(sensor_name):
    sensor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    if sensor_id == -1:
        raise ValueError(f"Sensor '{sensor_name}' not found in model!")
    start_idx = m.sensor_adr[sensor_id]
    dim = m.sensor_dim[sensor_id]
    sensor_values = d.sensordata[start_idx : start_idx + dim]
    return torch.tensor(
        sensor_values, 
        device=device, 
        dtype=torch.float32
    )


def plot_results(
    lin_vel_data_list, ang_vel_data_list, acc_data_list, gravity_b_list,
    joint_vel_list, action_list,
    rwheel_ang_vel_list, rwheel_acc_list,
    lwheel_ang_vel_list, lwheel_acc_list,
    mipo_pos_list, mipo_vel_list,
    frame_pos_data_list, frame_vel_data_list,
):
    # ------------------------------------------------------------------
    # Figure 1: IMU & joint data
    # ------------------------------------------------------------------
    plt.figure(figsize=(14, 16))

    plt.subplot(3, 2, 1)
    for i in range(3):
        plt.plot([s[i] for s in lin_vel_data_list], label=f"Lin Vel {['X','Y','Z'][i]}")
    plt.title("History Linear Velocity", fontsize=10, pad=10)
    plt.ylabel("m/s"); plt.legend(); plt.grid(True)

    plt.subplot(3, 2, 2)
    for i in range(3):
        plt.plot([s[i] for s in ang_vel_data_list], label=f"Ang Vel {['X','Y','Z'][i]}")
    plt.title("History Angular Velocity", fontsize=10, pad=10)
    plt.ylabel("rad/s"); plt.legend(); plt.grid(True)

    plt.subplot(3, 2, 3)
    for i in range(3):
        plt.plot([s[i] for s in acc_data_list], label=f"Acc {['X','Y','Z'][i]}")
    plt.title("History Acceleration", fontsize=10, pad=10)
    plt.ylabel("m/s²"); plt.legend(); plt.grid(True)

    plt.subplot(3, 2, 4)
    for i in range(3):
        plt.plot([s[i] for s in gravity_b_list], label=f"Gravity B {['X','Y','Z'][i]}")
    plt.title("History Projected Gravity", fontsize=10, pad=10)
    plt.ylabel("m/s²"); plt.legend(); plt.grid(True)

    plt.subplot(3, 2, 5)
    for i in range(6):
        plt.plot([s[i] for s in joint_vel_list], label=f"Joint {i}")
    plt.title("History Joint Velocity", fontsize=10, pad=10)
    plt.ylabel("rad/s"); plt.legend(); plt.grid(True)

    plt.subplot(3, 2, 6)
    for i in range(6):
        plt.plot([s[i] for s in action_list], label=f"Action {i}")
    plt.title("History Torque Command", fontsize=10, pad=10)
    plt.ylabel("Nm"); plt.legend(); plt.grid(True)

    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------------
    # Figure 2: Wheel IMU data
    # ------------------------------------------------------------------
    plt.figure(figsize=(14, 8))

    plt.subplot(2, 2, 1)
    for i in range(3):
        plt.plot([s[i] for s in rwheel_ang_vel_list], label=f"R {['X','Y','Z'][i]}")
    plt.title("R Wheel Angular Velocity", fontsize=10, pad=10)
    plt.ylabel("rad/s"); plt.legend(); plt.grid(True)

    plt.subplot(2, 2, 2)
    for i in range(3):
        plt.plot([s[i] for s in rwheel_acc_list], label=f"R {['X','Y','Z'][i]}")
    plt.title("R Wheel Acceleration", fontsize=10, pad=10)
    plt.ylabel("m/s²"); plt.legend(); plt.grid(True)

    plt.subplot(2, 2, 3)
    for i in range(3):
        plt.plot([s[i] for s in lwheel_ang_vel_list], label=f"L {['X','Y','Z'][i]}")
    plt.title("L Wheel Angular Velocity", fontsize=10, pad=10)
    plt.ylabel("rad/s"); plt.xlabel("Timestep"); plt.legend(); plt.grid(True)

    plt.subplot(2, 2, 4)
    for i in range(3):
        plt.plot([s[i] for s in lwheel_acc_list], label=f"L {['X','Y','Z'][i]}")
    plt.title("L Wheel Acceleration", fontsize=10, pad=10)
    plt.ylabel("m/s²"); plt.xlabel("Timestep"); plt.legend(); plt.grid(True)

    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------------
    # Figure 3: MIPO position & velocity vs ground truth
    # ------------------------------------------------------------------
    mipo_pos_array   = np.array(mipo_pos_list)
    mipo_vel_array   = np.array(mipo_vel_list)
    frame_pos_array  = np.array(frame_pos_data_list)
    frame_vel_array  = np.array(frame_vel_data_list)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    for i, lbl in enumerate(['X', 'Y', 'Z']):
        plt.plot(mipo_pos_array[:, i],  label=f'MIPO {lbl}')
        plt.plot(frame_pos_array[:, i], '--', label=f'Frame {lbl}')
    plt.title('MIPO Estimated Position vs Ground Truth')
    plt.xlabel('Time Step'); plt.ylabel('Position (m)')
    plt.legend(); plt.grid(True)

    plt.subplot(2, 1, 2)
    for i, lbl in enumerate(['X', 'Y', 'Z']):
        plt.plot(mipo_vel_array[:, i],  label=f'MIPO V{lbl}')
        plt.plot(frame_vel_array[:, i], '--', label=f'Frame V{lbl}')
    plt.title('MIPO Estimated Velocity vs Ground Truth')
    plt.xlabel('Time Step'); plt.ylabel('Velocity (m/s)')
    plt.legend(); plt.grid(True)

    plt.tight_layout()

    # ------------------------------------------------------------------
    # Figure 4: XY trajectory
    # ------------------------------------------------------------------
    plt.figure(figsize=(8, 8))
    plt.plot(frame_pos_array[:, 0], frame_pos_array[:, 1],
             'b-', linewidth=2, label='Ground Truth')
    plt.plot(mipo_pos_array[:, 0], mipo_pos_array[:, 1],
             'r--', linewidth=2, label='MIPO Estimate')
    plt.plot(frame_pos_array[0, 0], frame_pos_array[0, 1],
             'go', markersize=10, label='Start')
    plt.plot(frame_pos_array[-1, 0], frame_pos_array[-1, 1],
             'rs', markersize=10, label='End')
    plt.title('XY Trajectory Comparison', fontsize=14)
    plt.xlabel('X Position (m)', fontsize=12)
    plt.ylabel('Y Position (m)', fontsize=12)
    plt.legend(fontsize=11); plt.grid(True); plt.axis('equal')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    keyboard = KeyboardController()

    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str, help="config file name in the config folder")
    args = parser.parse_args()
    config_file = args.config_file
    with open(f"{config_file}", "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        policy_path = config["policy_path"]
        policy = torch.jit.load(policy_path)
        xml_path = config["xml_path"]
        simulation_duration = config["simulation_duration"]
        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]

        kps = np.array(config["kps"], dtype=np.float32)
        kds = np.array(config["kds"], dtype=np.float32)

        default_angles = np.array(config["default_angles"], dtype=np.float32)
        # sit_angles = np.array(config["sit_angles"], dtype=np.float32)

        ang_vel_scale = config["ang_vel_scale"]
        dof_pos_scale = config["dof_pos_scale"]
        dof_vel_scale = config["dof_vel_scale"]
        pos_action_scale = config["pos_action_scale"]
        vel_action_scale = config["vel_action_scale"]
        cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)

        num_actions = config["num_actions"]
        num_obs = config["num_obs"]
        one_step_obs_size = config["one_step_obs_size"]
        obs_buffer_size = config["obs_buffer_size"]
        
        cmd = np.array(config["cmd_init"], dtype=np.float32)


    target_dof_pos = default_angles.copy()
    target_dof_vel = np.zeros(6)
    action = np.zeros(num_actions, dtype=np.float32)
    obs = np.zeros(num_obs, dtype=np.float32)
    obs_tensor_buf = torch.zeros((1, one_step_obs_size * obs_buffer_size))

    # gamepad = gamepad_reader.Gamepad(vel_scale_x=0.5, vel_scale_y=0.5, vel_scale_rot=0.8)

    # Load robot model
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt
    base_body_id = 1

    urdf_path= "./urdf/quick_bipedal.urdf"

    # MIPO filter parameters (biped wheel robot)
    mipo_config = {
        'init_cov': 0.1,
        'init_bias_cov': 1e-4,
        'init_body_height': 0.28,
        'proc_n_pos': 0.0005,
        'proc_n_vel_xy': 0.005,
        'proc_n_vel_z': 0.005,
        'proc_n_ang': 1e-7,
        'proc_n_wheel_pos': 1e-4,
        'proc_n_wheel_vel': 2,
        'proc_n_ba': 1e-4,
        'proc_n_bg': 1e-5,
        'proc_n_wheel1_ba': 1e-4,
        'proc_n_wheel2_ba': 1e-4,
        'ctrl_n_acc': 1e-1,
        'ctrl_n_gyro': 1e-3,
        'ctrl_n_wheel1_acc': 1e-1,
        'ctrl_n_wheel2_acc': 1e-1,
        'meas_n_zero_vel': 0.01,
        'meas_n_wheel_height': 0.001,
        'mipo_use_wheel_ang_contact_model': 1,
        'land_confirm_steps': 5,   # skip update until wheels touch ground for N steps
    }
    mipo = MIPOFilterBiped(mipo_config, urdf_path)

    # Initialize MIPO state
    u_k_prev = None

    mujoco.mj_step(m, d)

    mocap_pos_body = get_sensor_data("frame_pos").cpu().numpy()

    # check mocap data validity
    if not np.all(mocap_pos_body == 0) and not np.any(np.isnan(mocap_pos_body)):
        # init_pos = mocap_pos_body
        init_pos = np.array([0, 0, mipo_config.get('init_body_height', 0.28)])
        print(f"Using mocap initial position: {init_pos}")
    else:
        init_pos = np.array([0, 0, mipo_config.get('init_body_height', 0.28)])
        print(f"Using default initial position: {init_pos}")
    
    init_euler = np.zeros(3)
    # Transform from body frame to world frame
    R_wb = mipo.euler_to_rot(init_euler)


    # Use named sensor lookup (avoid hardcoded sensordata index)
    actual_joint_angles = np.array([get_sensor_data(f"{j}_p").cpu().numpy() for j in names_joints]).flatten()

    # Compute initial wheel positions using forward kinematics
    init_wheel_pos = np.zeros(6)
    for leg_id in range(2):
        angles = actual_joint_angles[leg_id*3:(leg_id+1)*3]
        wheel_pos_body = mipo.forward_kinematics(angles, leg_id)
        wheel_pos_world = R_wb @ wheel_pos_body + init_pos
        init_wheel_pos[leg_id*3:(leg_id+1)*3] = wheel_pos_world

    print(f"Initial wheel positions computed: {init_wheel_pos}")
    mipo.initialize_state(init_pos, init_euler, init_wheel_pos.reshape(2, 3))
    
    # Lists to record MIPO estimates
    mipo_pos_list = []
    mipo_vel_list = []
    frame_pos_data_list = []
    frame_vel_data_list = []

    # Record data
    lin_vel_data_list = []
    ang_vel_data_list = []
    acc_data_list = []
    gravity_b_list = []
    joint_vel_list = []
    action_list = []

    # Wheel IMU data
    rwheel_ang_vel_list = []
    rwheel_acc_list = []
    lwheel_ang_vel_list = []
    lwheel_acc_list = []

    counter = 0

    record_lists = {
        "frame_pos": frame_pos_data_list,
        "frame_vel": frame_vel_data_list,
        "ang_vel": ang_vel_data_list,
        "acc": acc_data_list,
        "gravity_b": gravity_b_list,
        "joint_vel": joint_vel_list,
        "action": action_list,
        "rwheel_ang_vel": rwheel_ang_vel_list,
        "rwheel_acc": rwheel_acc_list,
        "lwheel_ang_vel": lwheel_ang_vel_list,
        "lwheel_acc": lwheel_acc_list,
    }

    with mujoco.viewer.launch_passive(m, d) as viewer:
        # Close the viewer automatically after simulation_duration wall-seconds.
        start = time.time()
        while viewer.is_running() and time.time() - start < simulation_duration:
            step_start = time.time()
    
            tau = pd_control(target_dof_pos, d.sensordata[:NUM_MOTOR], kps, target_dof_vel, d.sensordata[NUM_MOTOR:NUM_MOTOR + NUM_MOTOR], kds)

            d.ctrl[:] = tau

            mujoco.mj_step(m, d)

            counter += 1
            if counter % control_decimation == 0 and counter > 0:
                sensors = extract_sensors()

                gyro_feet_raw = np.concatenate([
                    sensors["lwheel_ang"],
                    sensors["rwheel_ang"],
                ])

                acc_feet_raw = np.concatenate([
                    sensors["lwheel_acc"],
                    sensors["rwheel_acc"],
                ])

                # 轉換到 body frame
                joint_angles = sensors["qpos"]
                gyro_wheels_body, acc_wheels_body = mipo.transform_wheel_imu_to_body(
                    joint_angles, gyro_feet_raw, acc_feet_raw
                )

                dt = simulation_dt * control_decimation

                # Prepare MIPO inputs (biped: 13 dims)
                u_k1 = np.concatenate([
                    sensors["base_ang_vel"],  # gyro_body (3)
                    sensors["base_acc"],      # acc_body  (3)
                    acc_wheels_body,          # wheel accelerations in body frame (6)
                    [dt]                      # hk - time step (1)
                ])  # Total: 13 dimensions
                
                if u_k_prev is not None:
                    u_k = u_k_prev  
                else:
                    u_k = u_k1.copy()  # 第一次還是用零階保持

                # MIPO prediction and update (dt is passed as separate parameter)
                x_pred, P_pred = mipo.predict(u_k, u_k1, dt)

                joint_angles = sensors["qpos"]
                joint_vels = sensors["qvel"]
                
                # Extract wk (body angular velocity) and yawk (yaw from quaternion)
                wk = sensors["base_ang_vel"]  # Body angular velocity
                
                # Extract yaw from quaternion
                quat = sensors["mocap_quat_body"]  # [w, x, y, z]
                euler_from_quat = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler('xyz')
                yawk = euler_from_quat[2]  # Yaw angle
                
                # Use transformed gyro data (in body frame)
                mipo.update(x_pred, P_pred, wk, joint_angles, joint_vels, yawk, gyro_wheels_body)

                # Record MIPO estimates
                mipo_pos_list.append(mipo.x[0:3].copy())
                mipo_vel_list.append(mipo.x[3:6].copy())
                u_k_prev = u_k1.copy()

                # Record sensor data for plotting
                frame_pos_data_list.append(sensors["mocap_pos_body"].copy())
                frame_vel_data_list.append(sensors["mocap_vel_body"].copy())
                lin_vel_data_list.append(sensors["mocap_vel_body"].copy())
                ang_vel_data_list.append(sensors["base_ang_vel"].copy())
                acc_data_list.append(sensors["base_acc"].copy())
                joint_vel_list.append(sensors["qvel"].copy())
                rwheel_ang_vel_list.append(sensors["rwheel_ang"].copy())
                rwheel_acc_list.append(sensors["rwheel_acc"].copy())
                lwheel_ang_vel_list.append(sensors["lwheel_ang"].copy())
                lwheel_acc_list.append(sensors["lwheel_acc"].copy())
                
                # create observation
                qpos = sensors["qpos"]  
                qvel = sensors["qvel"]
                ang_vel_I = sensors["base_ang_vel"]
                imu_quat = sensors["base_quat"]
                # cmd_vel = np.array(config["cmd_init"], dtype=np.float32)
                
                # lin_vel_B = quat_rotate_inverse(imu_quat, lin_vel_I)
                # ang_vel_B = quat_rotate_inverse(imu_quat, ang_vel_I)

                gravity_b = get_gravity_orientation(imu_quat)

                # qvel[2], qvel[5] = 0, 0
                cmd_vel = keyboard.read()

                obs_list = [
                    cmd_vel * cmd_scale,
                    ang_vel_I * ang_vel_scale,
                    gravity_b,
                    # (qpos - default_angles) * dof_pos_scale,
                    # (np.array([qpos[0], qpos[1], 0, qpos[3], qpos[4], 0]) - default_angles) * dof_pos_scale,
                    (qpos[:2] - default_angles[:2]) * dof_pos_scale,
                    (qpos[3:5] - default_angles[3:5]) * dof_pos_scale,
                    qvel * dof_vel_scale,
                    action.astype(np.float32)
                ]
                ## Record Data ##
                ang_vel_data_list.append(ang_vel_I * ang_vel_scale)
                gravity_b_list.append(gravity_b)
                joint_vel_list.append(qvel * dof_vel_scale)
                action_list.append(action)
                ###
                obs_list = [torch.tensor(obs, dtype=torch.float32) if isinstance(obs, np.ndarray) else obs for obs in obs_list]
                obs = torch.cat(obs_list, dim=0).unsqueeze(0)

                obs_tensor_buf = torch.cat([
                    obs,
                    obs_tensor_buf[:, :-one_step_obs_size]
                ], dim=1)

                obs_tensor_buf = torch.clip(obs_tensor_buf, -100, 100)
                # policy inference
                action = policy(obs_tensor_buf).detach().numpy().squeeze()
                # print("action :", action)

                # transform action to target_dof_pos
                # if counter < 500:
                #     target_dof_pos = sit_angles
                # else:
                #     target_dof_pos = np.array([action[0], action[1], 0, action[3], action[4], 0]) * pos_action_scale + default_angles
                #     target_dof_vel = np.array([0, 0, action[2], 0, 0, action[5]]) * vel_action_scale
                target_dof_pos = np.array([action[0], action[1], 0, action[3], action[4], 0]) * pos_action_scale + default_angles
                target_dof_vel = np.array([0, 0, action[2], 0, 0, action[5]]) * vel_action_scale

            # Pick up changes to the physics state, apply perturbations, update options from GUI.
            viewer.sync()

            # Rudimentary time keeping, will drift relative to wall clock.
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
    
    plot_results(
        lin_vel_data_list, ang_vel_data_list, acc_data_list, gravity_b_list,
        joint_vel_list, action_list,
        rwheel_ang_vel_list, rwheel_acc_list,
        lwheel_ang_vel_list, lwheel_acc_list,
        mipo_pos_list, mipo_vel_list,
        frame_pos_data_list, frame_vel_data_list,
    )