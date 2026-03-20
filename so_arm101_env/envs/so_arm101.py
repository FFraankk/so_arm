import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco

class SoArmReacherEnv(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": 100,
    }

    def __init__(
        self,
        # 确保这里指向你包含了小球的 scene.xml
        xml_file: str = "/home/gcx/so_arm/SO101_model/scene.xml", 
        frame_skip: int = 5,
        reset_noise_scale: float = 0.1,
        **kwargs
    ):
        # 1. 记录参数
        utils.EzPickle.__init__(
            self,
            xml_file,
            frame_skip,
            reset_noise_scale,
            **kwargs,
        )

        self._reset_noise_scale = reset_noise_scale
        
        # 2. 定义观测空间: 6(角度) + 6(速度) + 3(距离向量) = 15
        obs_shape = 6 + 6 + 3
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(obs_shape,), dtype=np.float64
        )

        # 3. 初始化父类
        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=self.observation_space, 
            **kwargs,
        )

    def step(self, action):
        # 1. 物理推演
        self.do_simulation(action, self.frame_skip)
        
        # 2. 获取新观测
        observation = self._get_obs()
        
        # 3. 计算奖励
        reward, reward_info = self._get_rew(action)
        
        # 4. 判断终止 (距离目标小于 2cm)
        terminated = bool(reward_info["distance"] < 0.02)
        truncated = False
        
        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, reward_info

    def _get_rew(self, action):
            ee_pos = self.data.site("gripperframe").xpos
            target_pos = self.data.body("target").xpos
            
            vec = ee_pos - target_pos
            distance = np.linalg.norm(vec)
            
            # 1. 基础惩罚：距离越近惩罚越小
            reward_dist = -distance
            # 2. 保护惩罚：防止力气太大损坏真实电机
            reward_ctrl = -0.01 * np.square(action).sum()
            
            # 3. ⏳ 时间惩罚 (大棒)：每存活一步，固定扣 0.05 分，逼它搞快点！
            reward_time = -0.05
            
            # 4. 🎯 通关奖金 (胡萝卜)：一旦距离小于 2cm，给它砸下巨额奖金！
            reward_success = 0.0
            if distance < 0.02:
                reward_success = 50.0  # 重赏之下必有勇夫
                
            # 总奖励
            reward = reward_dist + reward_ctrl + reward_time + reward_success

            reward_info = {
                "reward_dist": reward_dist,
                "reward_ctrl": reward_ctrl,
                "reward_time": reward_time,
                "reward_success": reward_success,
                "distance": distance
            }
            return reward, reward_info

    def _get_obs(self):
        position = self.data.qpos.flatten()
        velocity = self.data.qvel.flatten()
        
        ee_pos = self.data.site("gripperframe").xpos
        target_pos = self.data.body("target").xpos
        vec = ee_pos - target_pos
        
        return np.concatenate((position, velocity, vec))


    def reset_model(self):
            valid_target_found = False
            reachable_pos = None
            
            # ==========================================
            # 🌟 预处理：获取当前 XML 的安全碰撞基准线
            # ==========================================
            # 先把机械臂摆回默认的、绝对安全的初始姿势
            self.set_state(self.init_qpos, self.init_qvel)
            mujoco.mj_forward(self.model, self.data)
            # 记录安全状态下的接触点数量 (可能是 0，也可能是底座碰地板的数值)
            baseline_ncon = self.data.ncon

            # ==========================================
            # 1. FK Sampling + 原生物理碰撞过滤
            # ==========================================
            while not valid_target_found:
                # 随机抽一组关节角度
                random_qpos = self.np_random.uniform(
                    low=self.model.jnt_range[:, 0], 
                    high=self.model.jnt_range[:, 1]
                )
                
                # 瞬间摆出姿势并更新物理引擎
                self.set_state(random_qpos, self.init_qvel)
                mujoco.mj_forward(self.model, self.data)
                
                # 🛡️ 核心：使用物理引擎的碰撞结果进行裁判！
                # 如果现在的接触数 <= 基准数，说明没有发生诡异的穿模或撞地
                if self.data.ncon <= baseline_ncon:
                    reachable_pos = self.data.site("gripperframe").xpos.copy()
                    
                    # 双保险：只保留位于地板上方的点 (防止抓取点紧贴着地板导致摩擦)
                    if reachable_pos[2] > 0.02: 
                        valid_target_found = True  # 完美！找到安全点了！

            # 找到目标小球并赋予新坐标
            target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
            target_mocap_id = self.model.body_mocapid[target_body_id]
            self.data.mocap_pos[target_mocap_id] = reachable_pos

            # ==========================================
            # 2. 目标已经放好，把机械臂重置回起点
            # ==========================================
            final_qpos = self.init_qpos + self.np_random.uniform(
                low=-self._reset_noise_scale, 
                high=self._reset_noise_scale, 
                size=self.model.nq
            )
            final_qvel = self.init_qvel + self._reset_noise_scale * self.np_random.standard_normal(self.model.nv)
            
            self.set_state(final_qpos, final_qvel)
            mujoco.mj_forward(self.model, self.data)

            return self._get_obs()