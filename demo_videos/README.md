# 三个出口演示

Q-learning，训练种子 42，测试种子 1000，中交通密度。每段为 20 秒、100 帧、5 fps，对应 100 秒连续仿真（与原视频保持相同的 5 倍播放速度）。

- [直行](q_learning_seed42_medium_straight_test1000.mp4)
- [左转](q_learning_seed42_medium_left_test1000.mp4)
- [右转](q_learning_seed42_medium_right_test1000.mp4)

主车分别在仿真第 51、48、56 秒通过指定出口，此后由 SUMO 接管行驶并继续展示交通；不表示强化学习控制了完整 100 秒。三段都是成功案例，不是完整测试集的表现。没有慢放、静帧补时或多回合拼接。
