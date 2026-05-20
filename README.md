# Autonomous Systems: UAV Multi-Agent Reinforcement Learning (MARL)

<img width="1280" height="720" alt="lastpartt" src="https://github.com/user-attachments/assets/8f0ca344-1acb-483a-baba-302e7ecd8eb6" />

This project demonstrates a Multi-Agent Reinforcement Learning (MARL) approach to autonomous UAV navigation in a hostile environment. It compares the performance of a learned Deep Q-Network (DQN) policy against classical pathfinding algorithms (BFS, A*) under both static and dynamic adversarial conditions.

## Project Overview

The objective is to guide a main UAV to a target location in a 2D grid environment populated with static obstacles and dynamic enemy UAVs. 

The project features:
- **Zero-Sum Game Dynamics:** The main UAV is trained to reach the target while avoiding enemies. Simultaneously, enemy UAVs are trained to intercept the main UAV.
- **Deep Q-Networks (DQN):** Both the main UAV and the enemy swarm utilize DQN agents with experience replay and target networks.
- **Classical Planner Comparison:** The system benchmarks the trained DQN agent against Breadth-First Search (BFS) and A* algorithms to highlight the limitations of classical planning in dynamic environments.
- **Extensive Reporting:** Generates multiple publication-quality charts tracking success rates, learning loss, path efficiency, and algorithm comparisons.

## Key Findings

Our experiments show that while classical algorithms (BFS, A*) find optimal paths in static environments, they fail completely (0% success) when trained enemy UAVs are introduced. In contrast, the DQN agent adapts to the dynamic threats, maintaining a 100% success rate in dynamic scenarios with near-optimal path lengths.

## Project Structure

- `main.py`: The core simulation manager, environment definition, and training loop.
- `dqn_model.py`: The PyTorch implementation of the Deep Q-Network and Replay Buffer.
- `pathfinding.py`: Implementations of BFS and A* tailored for 8-directional grid movement.
- `comparison.py`: The evaluation engine that runs the static vs. dynamic scenario comparisons and generates analytical charts.

## Requirements

- Python 3.8+
- PyTorch
- Pygame (for visualization)
- OpenCV (`cv2`) (for video recording)
- NumPy, Pandas
- Matplotlib, Seaborn

Install the dependencies using:
```bash
pip install torch pygame opencv-python numpy pandas matplotlib seaborn
```

## How to Run

To train the agents and generate the final report visuals, simply run the main script. The simulation takes 1500 episodes to train.

```bash
python main.py
```

Upon completion, the script will:
1. Save a video of the final episodes (`final_performance_video.mp4`).
2. Run the classical vs. DQN comparison.
3. Generate comprehensive performance charts (PNG format) and a `summary_statistics.txt` file in the project directory.

## Output Visuals

The system generates several analytical charts, including:
- `marl_training_rewards.png`: Reward progression for both the UAV and Enemy agents.
- `success_rate_trend.png`: The moving average of the UAV's success rate.
- `training_loss.png`: Bellman error convergence over time.
- `comparison_success_rate.png`: Bar charts comparing BFS, A*, and DQN in static and dynamic environments.
- `comparison_paths.png`: Side-by-side trajectory visualizations.

<img width="2084" height="1475" alt="marl_training_rewards" src="https://github.com/user-attachments/assets/a226ce82-3dc3-45f3-a8bc-a5b10cbf4a70" />
<img width="1670" height="1182" alt="path_density_heatmap" src="https://github.com/user-attachments/assets/d6dc6204-ecc8-499b-b6c9-26b9f24b66d6" />
<img width="3135" height="1035" alt="comparison_paths" src="https://github.com/user-attachments/assets/ef2e57cb-3a77-4d69-afa3-04d43b76cda4" />
<img width="2084" height="732" alt="training_loss" src="https://github.com/user-attachments/assets/90a8d31b-280d-4c12-836c-7d86f1ed551c" />
<img width="2084" height="881" alt="collision_analysis" src="https://github.com/user-attachments/assets/e1fa85ee-c6ba-422d-b94f-960f11029b9e" />



## License
MIT License
