from so_arm101_env.envs import SoArmReacherEnv  # 导入你刚刚写好的环境类
import time

if __name__ == "__main__":
    print("🚀 正在启动 SO-ARM 101 仿真环境...")
    
    # 实例化环境，开启人类观看模式
    # 注意：确保你的 xml_file 路径指向了那个包含了小球和灯光的 scene.xml
    env = SoArmReacherEnv(
        xml_file="/home/gcx/so_arm/SO101_model/scene.xml", 
        render_mode="human"
    )
    
    # 重置环境，获取初始画面
    obs, info = env.reset()
    print(f"✅ 初始观测值维度: {obs.shape} (应该是 15 维)")
    
    # 随便让它动 1000 步看看效果
    for i in range(1000):
        # 让 AI 瞎蒙一个动作（随机抽取）
        random_action = env.action_space.sample()
        
        # 把动作丢给环境去执行
        obs, reward, terminated, truncated, info = env.step(random_action)
        
        # 稍微放慢一点循环速度，不然画面闪得太快人类看不清
        time.sleep(0.02)
        
        # 如果碰巧抓到了（或者步数超了），就重置环境
        if terminated or truncated:
            print(f"🎉 触达目标！重置环境...")
            obs, info = env.reset()
            
    # 测试结束，关闭窗口
    env.close()
    print("🛑 测试结束。")