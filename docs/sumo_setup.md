# SUMO 环境配置

本文说明环境安装、检查和常见环境问题。训练、评估、结果分析等运行方法见 [README](../README.md)。

## 1. 环境要求

项目基于 SUMO 和 Python 构建交通仿真与强化学习实验环境。建议使用独立 Conda 环境，避免与其他 Python 项目的依赖冲突。

| 软件 | 版本或要求 |
|---|---|
| 操作系统 | Windows 10/11 |
| Python | 3.10.x |
| SUMO | 1.28.0 |
| Gymnasium | 1.4.0 |
| TraCI | 1.28.0 |
| SUMOLib | 1.28.0 |
| PyTorch | 与项目训练环境兼容的版本 |
| NumPy | 与 PyTorch 及其他依赖兼容 |
| Pandas | 与项目依赖文件一致 |

## 2. 安装 SUMO

从 SUMO 官方渠道安装。Windows 下安装后需配置环境变量：

```text
SUMO_HOME=C:\Program Files (x86)\SUMO
```

同时确保 SUMO 的 `bin` 目录（如 `C:\Program Files (x86)\SUMO\bin`）能被系统识别。

## 3. 创建 Python 环境

使用 Conda 创建 Python 3.10 环境，进入项目根目录并安装依赖：

```bash
conda create -n sumo-rl python=3.10 -y
conda activate sumo-rl
cd Cross-DRL
pip install -r requirements.txt
```

如果项目使用特定版本的 PyTorch，应根据当前 CPU 或 GPU 环境选择对应安装方式。

## 4. 检查环境配置

打开新的终端执行以下检查：

```bash
# SUMO 环境变量
echo %SUMO_HOME%

# Python 版本
python --version

# SUMO 版本
sumo --version

# 使用 SUMO-GUI 时
sumo-gui --version

# 主要 Python 依赖
python -c "import traci, sumolib, gymnasium, torch, numpy, pandas; print('All dependencies imported successfully')"
```

如果导入失败，应根据错误信息检查依赖安装和 Python 环境。

## 5. 常见问题

### 5.1 找不到 SUMO

运行 `echo %SUMO_HOME%`，确认它指向正确的安装目录、SUMO 的 `bin` 目录已添加到 PATH，且当前终端是在设置环境变量后重新打开的。

### 5.2 Python 无法导入 TraCI

```bash
python -c "import traci; print(traci.__file__)"
```

检查当前 Python 环境是否安装了与 SUMO 版本匹配的 TraCI，必要时检查 SUMO 安装目录下的 `tools` 文件夹能否被 Python 访问。

### 5.3 SUMO-GUI 无法启动

先尝试无界面模式：

```bash
python main.py --density medium --route straight
```

若能正常运行，问题可能与 GUI 启动、图形环境或显示配置有关。
