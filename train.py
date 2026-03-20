import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from gymnasium.wrappers import TimeLimit

from so_arm101_env.envs.so_arm101 import SoArmReacherEnv

MODEL_PATH = "soarm_ppo_main"
OLD_MODEL_PATH = "soarm_ppo_new_position.zip" 
LOG_DIR = "./tb_logs/"
SAVE_DIR = "./models/"
BEST_MODEL_DIR = "./models/best_model/"
XML_PATH = "/home/gcx/so_arm/SO101_model/scene.xml"

NUM_CPU = 31              # 训练并行的进程数
TOTAL_TIMESTEPS = 400_000_000
EVAL_FREQ_STEP = 30_000   # 每隔多少步进行一次“考试”

def make_env(rank):
    """ 创建训练环境的工厂函数 """
    def _init():
        env = SoArmReacherEnv(xml_file=XML_PATH, render_mode=None)
        env = TimeLimit(env, max_episode_steps=1000)
        env = Monitor(env)
        env.reset(seed=rank)
        return env
    return _init

def make_eval_env():
    """ 创建评估(考试)用的独立环境 """
    env = SoArmReacherEnv(xml_file=XML_PATH, render_mode=None)
    env = TimeLimit(env, max_episode_steps=1000)
    env = Monitor(env)
    return env

if __name__ == "__main__":
    # 1. 准备文件夹
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(BEST_MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    train_env = SubprocVecEnv([make_env(i) for i in range(NUM_CPU)])
    
    # 3. 实例化评估环境
    eval_env = DummyVecEnv([make_eval_env])

    # 4. 设置 Callback (考试机制 + 定期存档)
    # 自动评估并保存最好模型
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=BEST_MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=max(EVAL_FREQ_STEP // NUM_CPU, 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    
    # 每 50 万步做一次普通存档，防止电脑突然断电
    checkpoint_callback = CheckpointCallback(
        save_freq=max(500_0000 // NUM_CPU, 1),
        save_path=SAVE_DIR,
        name_prefix="soarm_ppo_batch"
    )
    
    callback_list = CallbackList([eval_callback, checkpoint_callback])

    # 5. 加载或新建模型
    if os.path.exists(OLD_MODEL_PATH):
        print(f"检测到旧模型 {OLD_MODEL_PATH}，正在断点续训...")
        model = PPO.load(
            OLD_MODEL_PATH,
            env=train_env,
            device="cpu",
            custom_objects={"tensorboard_log": LOG_DIR}
        )
        reset_num_timesteps = False  # 关键：续训时 Tensorboard 曲线接着画
        tb_log_name = "PPO_SoArm_New_position"
    else:
        print("未发现旧模型，开始从零初训...")
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            verbose=1,
            tensorboard_log=LOG_DIR,
            learning_rate=0.0003,
            n_steps=2048,
            batch_size=256,
            device="cpu"
        )
        reset_num_timesteps = True
        tb_log_name = "PPO_SoArm_NewStart"

    # 6. 开始炼丹
    try:
        print(f"训练启动！目标总步数: {TOTAL_TIMESTEPS}")
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=callback_list,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps
        )
    except KeyboardInterrupt:
        print("\n训练被手动停止，正在保存当前模型...")
    finally:
        # 7. 最后的保存
        model.save(MODEL_PATH)
        print(f"任务结束！模型已保存为 {MODEL_PATH}")
