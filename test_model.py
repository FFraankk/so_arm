import time
from stable_baselines3 import PPO
from so_arm101_env.envs.so_arm101 import SoArmReacherEnv

if __name__ == "__main__":
    print("加载仿真画面")
    
    env = SoArmReacherEnv(
        xml_file="/home/gcx/so_arm/SO101_model/scene.xml",
        render_mode="human"
    )

    print("加载训练好的模型")
    model = PPO.load("best_model")


    obs, info = env.reset()
    for i in range(10000):
        action, _states = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)
        

        time.sleep(0.02)
        

        if terminated:
            print("success!")
            obs, info = env.reset()
            time.sleep(0.5) 
            
        elif truncated:
             obs, info = env.reset()

    env.close()
