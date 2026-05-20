import pygame
import numpy as np
import random
import sys
import math
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from dqn_model import DQNAgent
from comparison import ComparisonRunner
import pandas as pd

# ── Grid configuration ──────────────────────────────────────────────────────
CELL_SIZE     = 30
GRID_WIDTH    = 30
GRID_HEIGHT   = 20
WINDOW_WIDTH  = GRID_WIDTH  * CELL_SIZE
WINDOW_HEIGHT = GRID_HEIGHT * CELL_SIZE

# ── Colour palette ───────────────────────────────────────────────────────────
COL_BG       = (15,  20,  30)
COL_GRID     = (35,  45,  60)
COL_OBSTACLE = (90, 100, 120)
COL_TARGET   = (255,  65,  85)
COL_UAV      = (0,  255, 170)
COL_FOV      = (0,  255, 170, 40)
COL_ENEMY    = (255,  50,  50)
COL_TRAIL    = (255, 180,  50)


# ────────────────────────────────────────────────────────────────────────────
#  Environment
# ────────────────────────────────────────────────────────────────────────────
class TacticalEnvironment:
    """
    30×20 grid world.  Cell values: 0 = free, 1 = obstacle, 2 = target.
    Obstacles are generated as random clusters; start and target zones are
    guaranteed obstacle-free.
    """

    def __init__(self, width, height, obstacle_density=0.15):
        self.width      = width
        self.height     = height
        self.grid       = np.zeros((height, width), dtype=int)
        self.target_pos = (self.height - 2, self.width - 2)
        self._generate_terrain(obstacle_density)

    def _generate_terrain(self, density):
        num_clusters = int((self.width * self.height) * density / 4)
        for _ in range(num_clusters):
            r = random.randint(0, self.height - 1)
            c = random.randint(0, self.width - 1)
            self.grid[r, c] = 1
            for _ in range(3):
                nr = r + random.choice([-1, 0, 1])
                nc = c + random.choice([-1, 0, 1])
                if 0 <= nr < self.height and 0 <= nc < self.width:
                    self.grid[nr, nc] = 1

        # Clear start zone (top-left 5×5) and target zone (bottom-right 5×5)
        for r in range(5):
            for c in range(5):
                self.grid[r, c] = 0
        for r in range(self.height - 5, self.height):
            for c in range(self.width - 5, self.width):
                self.grid[r, c] = 0

        self.grid[self.target_pos] = 2

    def is_valid_position(self, r, c):
        return 0 <= r < self.height and 0 <= c < self.width and self.grid[r, c] != 1


# ────────────────────────────────────────────────────────────────────────────
#  Enemy UAV
# ────────────────────────────────────────────────────────────────────────────
class EnemyUAV:
    """
    Adversarial agent whose sole objective is to intercept the main UAV.

    Design decisions:
    - Radar range: 15 cells (normalised direction vector when in range)
    - Speed throttle: moves every 2 simulation steps (keeps competition fair)
    - Reward: +200 capture, +3 approach, -2 retreat, -5 obstacle
    """

    def __init__(self, start_pos, env_target):
        self.start_pos    = start_pos
        self.position     = start_pos
        self.env_target   = env_target
        self.motions      = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        self.move_counter = 0
        self.trail        = []

    def reset(self):
        self.position     = self.start_pos
        self.move_counter = 0
        self.trail        = [self.start_pos]

    def get_state(self, env, uav_pos):
        """7-D state: [dx_norm, dy_norm, dist_norm, obstacle×4]."""
        dist = math.sqrt((uav_pos[0] - self.position[0]) ** 2 +
                         (uav_pos[1] - self.position[1]) ** 2)

        if dist > 15:
            dx, dy, dist_norm = 0.0, 0.0, 1.0
        else:
            dx        = (uav_pos[1] - self.position[1]) / (GRID_WIDTH  + 1)
            dy        = (uav_pos[0] - self.position[0]) / (GRID_HEIGHT + 1)
            dist_norm = dist / 15.0

        obstacles = []
        for dr, dc in self.motions:
            nr, nc = self.position[0] + dr, self.position[1] + dc
            blocked = (not env.is_valid_position(nr, nc) or
                       env.grid[nr, nc] == 2)
            obstacles.append(1.0 if blocked else 0.0)

        return np.array([dx, dy, dist_norm] + obstacles, dtype=np.float32)

    def step(self, action_idx, env, uav_pos):
        self.move_counter += 1
        if self.move_counter % 2 != 0:
            return self.get_state(env, uav_pos), 0, False

        dr, dc   = self.motions[action_idx]
        next_pos = (self.position[0] + dr, self.position[1] + dc)

        old_dist = math.sqrt((self.position[0] - uav_pos[0]) ** 2 +
                             (self.position[1] - uav_pos[1]) ** 2)
        new_dist = math.sqrt((next_pos[0]      - uav_pos[0]) ** 2 +
                             (next_pos[1]      - uav_pos[1]) ** 2)

        if (not env.is_valid_position(next_pos[0], next_pos[1]) or
                env.grid[next_pos[0], next_pos[1]] == 2):
            return self.get_state(env, uav_pos), -5, False

        self.position = next_pos
        self.trail.append(self.position)

        if next_pos == uav_pos:
            return self.get_state(env, uav_pos), 200, True

        if new_dist < old_dist:
            reward = 3
        elif new_dist > old_dist:
            reward = -2
        else:
            reward = -0.5

        return self.get_state(env, uav_pos), reward, False


# ────────────────────────────────────────────────────────────────────────────
#  Main UAV Agent
# ────────────────────────────────────────────────────────────────────────────
class UAVAgent:
    """
    DQN-driven autonomous UAV.

    State (52-D): 7×7 local perception grid (49) + normalised GPS (dx, dy, dist).
    Actions: 8 directions (4 cardinal + 4 diagonal).

    Reward design priorities (highest → lowest):
      1. Reach target          +1000  (terminal)
      2. Move closer to target  +5 per step
      3. Avoid obstacles        -30 (non-terminal, position unchanged)
      4. Avoid enemy capture    -200 (terminal)
      5. Penalise revisits      -5 × visit_count (prevents looping)
      6. Enemy proximity        -1 per overlapping cell ≤2 radius (minor)
      7. Time cost              -0.3 per step
    """

    def __init__(self, start_pos, sensor_radius=3):
        self.start_pos     = start_pos
        self.position      = start_pos
        self.sensor_radius = sensor_radius
        self.path_history  = [start_pos]
        self.visited_cells = {}
        self.motions       = [(0, 1), (0, -1), (1, 0), (-1, 0),
                              (1, 1), (-1, -1), (1, -1), (-1, 1)]

    def reset(self):
        self.position      = self.start_pos
        self.path_history  = [self.start_pos]
        self.visited_cells = {self.start_pos: 1}

    def get_state(self, env):
        """52-D state: flattened 7×7 sensor grid + normalised (dx, dy, dist)."""
        r, c = self.position
        size  = self.sensor_radius * 2 + 1
        perception = np.full((size, size), -1, dtype=np.float32)

        for i in range(-self.sensor_radius, self.sensor_radius + 1):
            for j in range(-self.sensor_radius, self.sensor_radius + 1):
                er, ec = r + i, c + j
                if 0 <= er < env.height and 0 <= ec < env.width:
                    perception[i + self.sensor_radius,
                               j + self.sensor_radius] = env.grid[er, ec]

        dx_norm   = (env.target_pos[1] - c) / (GRID_WIDTH  + 1)
        dy_norm   = (env.target_pos[0] - r) / (GRID_HEIGHT + 1)
        raw_dist  = math.sqrt((env.target_pos[1] - c) ** 2 +
                              (env.target_pos[0] - r) ** 2)
        dist_norm = raw_dist / math.sqrt(GRID_WIDTH ** 2 + GRID_HEIGHT ** 2)

        return np.append(perception.flatten(),
                         [dx_norm, dy_norm, dist_norm]).astype(np.float32)

    def step(self, action_idx, env, enemies):
        dr, dc   = self.motions[action_idx]
        next_pos = (self.position[0] + dr, self.position[1] + dc)
        enemy_positions = [e.position for e in enemies]

        old_dist = math.sqrt((self.position[0] - env.target_pos[0]) ** 2 +
                             (self.position[1] - env.target_pos[1]) ** 2)

        # Obstacle / boundary hit — non-terminal, position unchanged
        if not env.is_valid_position(next_pos[0], next_pos[1]):
            return self.get_state(env), -30, False, "obstacle"

        # Caught by enemy
        if next_pos in enemy_positions:
            return self.get_state(env), -200, True, "captured"

        # Reached target
        if next_pos == env.target_pos:
            self.position = next_pos
            self.path_history.append(self.position)
            return self.get_state(env), 1000, True, "success"

        # Normal move
        self.position = next_pos
        self.path_history.append(self.position)

        new_dist = math.sqrt((self.position[0] - env.target_pos[0]) ** 2 +
                             (self.position[1] - env.target_pos[1]) ** 2)

        reward  = 5 if new_dist < old_dist else -8
        reward -= 0.3  # time cost

        # Revisit penalty — prevents looping near target
        visit_count = self.visited_cells.get(self.position, 0)
        if visit_count > 0:
            reward -= 5 * min(visit_count, 4)
        self.visited_cells[self.position] = visit_count + 1

        # Minor enemy proximity penalty (does not override navigation drive)
        for er, ec in enemy_positions:
            dist_enemy = math.sqrt((self.position[0] - er) ** 2 +
                                   (self.position[1] - ec) ** 2)
            if dist_enemy <= 2:
                reward -= 1.0 * (3 - dist_enemy)

        return self.get_state(env), reward, False, "ongoing"


# ────────────────────────────────────────────────────────────────────────────
#  Simulation Manager
# ────────────────────────────────────────────────────────────────────────────
class SimulationManager:
    """Orchestrates training, rendering, video recording, and report generation."""

    def __init__(self, episodes=1500):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Autonomous Systems — UAV MARL Final Project")
        self.clock = pygame.time.Clock()

        self.env = TacticalEnvironment(GRID_WIDTH, GRID_HEIGHT, obstacle_density=0.15)

        self.uav         = UAVAgent(start_pos=(1, 1), sensor_radius=3)
        self.agent       = DQNAgent(state_size=52, action_size=8)
        self.enemy_agent = DQNAgent(state_size=7,  action_size=4)
        self.enemy_agent.epsilon_decay = 0.995
        self.enemy_agent.epsilon_min   = 0.05

        self.episodes = episodes

        self.enemies = []
        for _ in range(2):
            r = random.randint(GRID_HEIGHT // 3, 2 * GRID_HEIGHT // 3)
            c = random.randint(GRID_WIDTH  // 3, 2 * GRID_WIDTH  // 3)
            if self.env.is_valid_position(r, c) and self.env.grid[r, c] != 2:
                self.enemies.append(EnemyUAV((r, c), self.env.target_pos))

        # Training statistics
        self.reward_history          = []
        self.enemy_reward_history    = []
        self.success_history         = []
        self.heatmap_data            = np.zeros((GRID_HEIGHT, GRID_WIDTH))
        self.loss_history            = []
        self.episode_length_history  = []
        self.epsilon_history         = []
        self.collision_obstacle_hist = []
        self.collision_enemy_hist    = []
        self.q_value_max_history     = []

        self.record_last_n = 100
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            'final_performance_video.mp4', fourcc, 30.0, (WINDOW_WIDTH, WINDOW_HEIGHT)
        )

    # ── Rendering ────────────────────────────────────────────────────────────

    def _draw_grid(self):
        for x in range(0, WINDOW_WIDTH, CELL_SIZE):
            pygame.draw.line(self.screen, COL_GRID, (x, 0), (x, WINDOW_HEIGHT))
        for y in range(0, WINDOW_HEIGHT, CELL_SIZE):
            pygame.draw.line(self.screen, COL_GRID, (0, y), (WINDOW_WIDTH, y))

    def render(self, episode, step, total_reward, epsilon):
        self.screen.fill(COL_BG)
        self._draw_grid()

        # Obstacles and target
        for r in range(self.env.height):
            for c in range(self.env.width):
                rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                if   self.env.grid[r, c] == 1:
                    pygame.draw.rect(self.screen, COL_OBSTACLE, rect, border_radius=4)
                elif self.env.grid[r, c] == 2:
                    pygame.draw.rect(self.screen, COL_TARGET,   rect, border_radius=8)

        # Enemy trails and bodies
        for enemy in self.enemies:
            trail = enemy.trail[-10:]
            if len(trail) > 1:
                pts = [(c * CELL_SIZE + CELL_SIZE // 2,
                        r * CELL_SIZE + CELL_SIZE // 2) for r, c in trail]
                pygame.draw.lines(self.screen, (180, 40, 40), False, pts, 1)

            er, ec = enemy.position
            pygame.draw.rect(self.screen, COL_ENEMY,
                             (ec * CELL_SIZE + 5, er * CELL_SIZE + 5,
                              CELL_SIZE - 10, CELL_SIZE - 10), border_radius=4)

            uav_r, uav_c = self.uav.position
            if math.sqrt((uav_r - er) ** 2 + (uav_c - ec) ** 2) <= 15:
                pygame.draw.circle(
                    self.screen, (255, 100, 100),
                    (ec * CELL_SIZE + CELL_SIZE // 2, er * CELL_SIZE + CELL_SIZE // 2),
                    CELL_SIZE // 2 - 2, 1
                )

        # UAV path trail
        if len(self.uav.path_history) > 1:
            pts = [(c * CELL_SIZE + CELL_SIZE // 2,
                    r * CELL_SIZE + CELL_SIZE // 2)
                   for r, c in self.uav.path_history]
            pygame.draw.lines(self.screen, COL_TRAIL, False, pts, 2)

        # Field-of-view overlay
        fov_surf = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        uav_r, uav_c = self.uav.position
        fov_rect = pygame.Rect(
            (uav_c - self.uav.sensor_radius) * CELL_SIZE,
            (uav_r - self.uav.sensor_radius) * CELL_SIZE,
            (self.uav.sensor_radius * 2 + 1) * CELL_SIZE,
            (self.uav.sensor_radius * 2 + 1) * CELL_SIZE
        )
        pygame.draw.rect(fov_surf, COL_FOV, fov_rect, border_radius=8)
        self.screen.blit(fov_surf, (0, 0))

        # UAV body
        center = (uav_c * CELL_SIZE + CELL_SIZE // 2,
                  uav_r * CELL_SIZE + CELL_SIZE // 2)
        pygame.draw.circle(self.screen, COL_UAV, center, CELL_SIZE // 2 - 4)

        # Direction line from UAV to target
        tr, tc = self.env.target_pos
        t_center = (tc * CELL_SIZE + CELL_SIZE // 2,
                    tr * CELL_SIZE + CELL_SIZE // 2)
        pygame.draw.line(self.screen, (255, 65, 85), center, t_center, 1)

        # HUD
        font = pygame.font.SysFont("Arial", 18)
        if episode > self.episodes - self.record_last_n:
            hud = (f"Episode: {episode}/{self.episodes} | "
                   f"Step: {step} | Reward: {total_reward:.1f} | [REC]")
            surf = font.render(hud, True, (255, 50, 50))
        else:
            hud = (f"Episode: {episode}/{self.episodes} | "
                   f"Step: {step} | Reward: {total_reward:.1f} | "
                   f"Explore: {epsilon * 100:.1f}%")
            surf = font.render(hud, True, (255, 255, 255))
        self.screen.blit(surf, (10, 10))
        pygame.display.flip()

        # Video capture
        if episode > self.episodes - self.record_last_n:
            frame = pygame.surfarray.array3d(self.screen).transpose([1, 0, 2])
            self.video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    # ── Report Generation ─────────────────────────────────────────────────────

    def _apply_plot_style(self):
        plt.rcParams.update({
            'figure.facecolor': '#0f1a2b',
            'axes.facecolor':   '#1a2740',
            'axes.edgecolor':   '#3a4a60',
            'text.color':       '#e0e8f0',
            'axes.labelcolor':  '#e0e8f0',
            'xtick.color':      '#a0b0c0',
            'ytick.color':      '#a0b0c0',
            'grid.color':       '#2a3a50',
            'grid.alpha':       0.6,
        })

    def generate_report_visuals(self):
        print("\n" + "=" * 60)
        print("  GENERATING REPORT VISUALS...")
        print("=" * 60)
        self._apply_plot_style()

        # 1. Training rewards (raw + smoothed)
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        fig.suptitle('MARL Training Performance — Zero-Sum Game',
                     fontsize=16, color='white', fontweight='bold')
        axes[0].plot(self.reward_history,       alpha=0.3, color='#00ffaa', linewidth=0.8)
        axes[0].plot(self.enemy_reward_history, alpha=0.2, color='#ff4444', linewidth=0.8)
        ma_uav = ma_enemy = None
        if len(self.reward_history) >= 50:
            ma_uav   = pd.Series(self.reward_history).rolling(50).mean()
            ma_enemy = pd.Series(self.enemy_reward_history).rolling(50).mean()
            axes[0].plot(ma_uav,   color='#00ffaa', linewidth=2, label='Main UAV (MA-50)')
            axes[0].plot(ma_enemy, color='#ff4444', linewidth=2, label='Enemy Swarm (MA-50)')
        axes[0].set_ylabel('Total Reward per Episode')
        axes[0].legend()
        axes[0].grid(True)
        axes[0].set_title('Episode Rewards (raw + 50-episode moving average)')
        if ma_uav is not None:
            axes[1].plot(ma_uav,   color='#00ffaa', linewidth=2)
            axes[1].plot(ma_enemy, color='#ff4444', linewidth=2)
            axes[1].fill_between(range(len(ma_uav)), ma_uav, alpha=0.15, color='#00ffaa')
            axes[1].set_xlabel('Episode')
            axes[1].set_ylabel('Smoothed Reward')
            axes[1].set_title('Smoothed Reward Trend (Moving Average)')
            axes[1].grid(True)
        plt.tight_layout()
        plt.savefig('marl_training_rewards.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  [ok] marl_training_rewards.png")

        # 2. Success rate trend
        window = 50
        if len(self.success_history) >= window:
            rolling = pd.Series(self.success_history).rolling(window).mean() * 100
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(rolling, color='#4ade80', linewidth=2)
            ax.fill_between(range(len(rolling)), rolling, alpha=0.2, color='#4ade80')
            ax.axhline(rolling.iloc[-1], color='white', linestyle='--', alpha=0.5,
                       label=f'Final: {rolling.iloc[-1]:.1f}%')
            ax.set_xlabel('Episode')
            ax.set_ylabel(f'Success Rate (%) — {window}-ep Rolling Avg')
            ax.set_title('UAV Target-Reaching Success Rate Over Training',
                         fontsize=14, color='white')
            ax.legend()
            ax.grid(True)
            ax.set_ylim(0, 105)
            plt.tight_layout()
            plt.savefig('success_rate_trend.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("  [ok] success_rate_trend.png")

        # 3. Path density heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        overlay = self.heatmap_data.copy().astype(float)
        overlay[self.env.grid == 1] = np.nan
        im = ax.imshow(overlay, cmap='inferno', aspect='auto')
        plt.colorbar(im, ax=ax, label='Visit Frequency')
        ax.set_title('UAV Path Density Heatmap — Exploration Matrix',
                     fontsize=14, color='white')
        ax.set_xlabel('Grid Column (West → East)')
        ax.set_ylabel('Grid Row (North → South)')
        tr, tc = self.env.target_pos
        ax.plot(tc, tr, 'r*', markersize=18, label='Target', zorder=5)
        ax.plot(1,  1,  'g^', markersize=14, label='Start',  zorder=5)
        ax.legend(facecolor='#1a2740', edgecolor='#3a4a60')
        plt.tight_layout()
        plt.savefig('path_density_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  [ok] path_density_heatmap.png")

        # 4. Training loss
        if self.loss_history:
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(self.loss_history, alpha=0.4, color='#f97316', linewidth=0.8)
            if len(self.loss_history) >= 50:
                ma_loss = pd.Series(self.loss_history).rolling(50).mean()
                ax.plot(ma_loss, color='#f97316', linewidth=2, label='Loss (MA-50)')
            ax.set_xlabel('Episode')
            ax.set_ylabel('Smooth L1 Loss')
            ax.set_title('DQN Training Loss — Bellman Error Convergence',
                         fontsize=14, color='white')
            ax.legend()
            ax.grid(True)
            plt.tight_layout()
            plt.savefig('training_loss.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("  [ok] training_loss.png")

        # 5. Episode length
        if self.episode_length_history:
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(self.episode_length_history, alpha=0.4, color='#818cf8', linewidth=0.8)
            if len(self.episode_length_history) >= 50:
                ma_len = pd.Series(self.episode_length_history).rolling(50).mean()
                ax.plot(ma_len, color='#818cf8', linewidth=2, label='Steps (MA-50)')
            ax.set_xlabel('Episode')
            ax.set_ylabel('Steps per Episode')
            ax.set_title('Episode Length Over Training\n'
                         '(Shorter = More Efficient Navigation)',
                         fontsize=14, color='white')
            ax.legend()
            ax.grid(True)
            plt.tight_layout()
            plt.savefig('episode_length.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("  [ok] episode_length.png")

        # 6. Epsilon decay
        if self.epsilon_history:
            fig, ax = plt.subplots(figsize=(14, 4))
            ax.plot(self.epsilon_history, color='#facc15', linewidth=2)
            ax.fill_between(range(len(self.epsilon_history)),
                            self.epsilon_history, alpha=0.15, color='#facc15')
            ax.set_xlabel('Episode')
            ax.set_ylabel('Epsilon (ε)')
            ax.set_title('Exploration Rate Decay — ε-Greedy Policy\n'
                         '(High ε = Explore  |  Low ε = Exploit Learned Policy)',
                         fontsize=14, color='white')
            ax.set_ylim(0, 1.05)
            ax.grid(True)
            plt.tight_layout()
            plt.savefig('epsilon_decay.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("  [ok] epsilon_decay.png")

        # 7. Outcome analysis
        if self.collision_obstacle_hist:
            w = 100
            fig, ax = plt.subplots(figsize=(14, 6))
            if len(self.collision_obstacle_hist) >= w:
                ax.plot(pd.Series(self.collision_obstacle_hist).rolling(w).mean() * 100,
                        color='#fb923c', linewidth=2, label='Obstacle Collisions (%)')
                ax.plot(pd.Series(self.collision_enemy_hist).rolling(w).mean()    * 100,
                        color='#f43f5e', linewidth=2, label='Enemy Captures (%)')
                ax.plot(pd.Series(self.success_history).rolling(w).mean()         * 100,
                        color='#4ade80', linewidth=2, label='Success (%)')
            ax.set_xlabel('Episode')
            ax.set_ylabel(f'Rate (%) — {w}-ep Rolling Avg')
            ax.set_title('Outcome Analysis Over Training\n'
                         '(Success ↑, Collisions ↓ = Agent is Learning)',
                         fontsize=14, color='white')
            ax.legend()
            ax.grid(True)
            ax.set_ylim(0, 105)
            plt.tight_layout()
            plt.savefig('collision_analysis.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("  [ok] collision_analysis.png")

        # 8. Final episode path
        self._render_final_path()

        # 9. Q-value trend
        if self.q_value_max_history:
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(self.q_value_max_history, alpha=0.4, color='#38bdf8', linewidth=0.8)
            if len(self.q_value_max_history) >= 50:
                ma_q = pd.Series(self.q_value_max_history).rolling(50).mean()
                ax.plot(ma_q, color='#38bdf8', linewidth=2, label='Max Q-Value (MA-50)')
            ax.set_xlabel('Episode')
            ax.set_ylabel('Max Q-Value')
            ax.set_title('Q-Value Trend Over Training\n'
                         '(Rising Q = Agent Discovers More Rewarding Strategies)',
                         fontsize=14, color='white')
            ax.legend()
            ax.grid(True)
            plt.tight_layout()
            plt.savefig('q_value_trend.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("  [ok] q_value_trend.png")

        self._print_summary()
        print("=" * 60)
        print("  All visuals saved successfully.")
        print("=" * 60 + "\n")

    def _render_final_path(self):
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.set_facecolor('#0f1a2b')

        grid_img = np.zeros((GRID_HEIGHT, GRID_WIDTH, 3), dtype=np.uint8)
        for r in range(GRID_HEIGHT):
            for c in range(GRID_WIDTH):
                if   self.env.grid[r, c] == 1: grid_img[r, c] = [90,  100, 120]
                elif self.env.grid[r, c] == 2: grid_img[r, c] = [255,  65,  85]
                else:                          grid_img[r, c] = [25,   35,  50]
        ax.imshow(grid_img, aspect='auto', interpolation='nearest')

        for i, enemy in enumerate(self.enemies):
            er, ec = enemy.start_pos
            ax.plot(ec, er, 's', color='#ff3232', markersize=12,
                    markeredgecolor='white', markeredgewidth=1.5,
                    label='Enemy UAV' if i == 0 else '_nolegend_')
            lr, lc = enemy.position
            if (lr, lc) != (er, ec):
                ax.plot(lc, lr, 's', color='#ff6666', markersize=8,
                        markeredgecolor='white', markeredgewidth=1,
                        label='Enemy Final Pos' if i == 0 else '_nolegend_')

        if len(self.uav.path_history) > 1:
            path = np.array(self.uav.path_history)
            ax.plot(path[:, 1], path[:, 0],
                    '-o', color='#ffd700', linewidth=2, markersize=3,
                    markerfacecolor='#ffd700', alpha=0.85, label='UAV Path')
            ax.plot(path[0, 1],  path[0, 0],  '^', color='#00ffaa', markersize=14,
                    markeredgecolor='white', markeredgewidth=2, label='Start', zorder=5)
            ax.plot(path[-1, 1], path[-1, 0], '*', color='#ff4155', markersize=18,
                    markeredgecolor='white', markeredgewidth=2, label='End',   zorder=5)

        ax.set_xlim(-0.5, GRID_WIDTH  - 0.5)
        ax.set_ylim(GRID_HEIGHT - 0.5, -0.5)
        ax.set_xlabel('Grid Column (West → East)', color='white')
        ax.set_ylabel('Grid Row (North → South)',  color='white')
        ax.set_title(f'Final Episode — UAV Navigation Path  '
                     f'(Steps: {len(self.uav.path_history)})',
                     fontsize=14, color='white', fontweight='bold')

        handles, labels = ax.get_legend_handles_labels()
        seen = {}
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h
        ax.legend(seen.values(), seen.keys(),
                  facecolor='#1a2740', edgecolor='#3a4a60', labelcolor='white')
        ax.tick_params(colors='#a0b0c0')
        plt.tight_layout()
        plt.savefig('final_path_visualization.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  [ok] final_path_visualization.png")

    def _print_summary(self):
        n           = len(self.success_history)
        total_ok    = sum(self.success_history)
        rate_all    = total_ok / n * 100 if n else 0
        last_100    = self.success_history[-100:]
        rate_last   = sum(last_100) / len(last_100) * 100 if last_100 else 0
        avg_reward  = np.mean(self.reward_history)         if self.reward_history else 0
        avg_steps   = np.mean(self.episode_length_history) if self.episode_length_history else 0
        col_obs     = sum(self.collision_obstacle_hist)
        col_enemy   = sum(self.collision_enemy_hist)
        last_eps    = self.epsilon_history[-1] if self.epsilon_history else 0

        summary = f"""
╔══════════════════════════════════════════════════════════╗
║            TRAINING SUMMARY STATISTICS                   ║
╠══════════════════════════════════════════════════════════╣
║  Total Episodes        : {n:<10}                    ║
║  Successful Episodes   : {total_ok:<10}                    ║
║  Overall Success Rate  : {rate_all:<9.2f}%                   ║
║  Last-100 Success Rate : {rate_last:<9.2f}%                   ║
║  Avg Episode Reward    : {avg_reward:<10.2f}                    ║
║  Avg Episode Length    : {avg_steps:<10.2f}                    ║
║  Obstacle Collisions   : {col_obs:<10}                    ║
║  Enemy Captures        : {col_enemy:<10}                    ║
║  Final Epsilon         : {last_eps:<10.4f}                    ║
╚══════════════════════════════════════════════════════════╝
"""
        print(summary)
        with open('summary_statistics.txt', 'w', encoding='utf-8') as f:
            f.write(summary)
        print("  [ok] summary_statistics.txt")

    # ── Training Loop ─────────────────────────────────────────────────────────

    def run(self):
        for episode in range(1, self.episodes + 1):
            self.uav.reset()
            for enemy in self.enemies:
                enemy.reset()

            state              = self.uav.get_state(self.env)
            done               = False
            total_reward       = 0
            enemy_total_reward = 0
            step               = 0
            is_success         = 0
            col_obstacle       = 0
            col_enemy          = 0
            episode_losses     = []
            outcome            = "timeout"

            while not done and step < 300:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.video_writer.release()
                        pygame.quit()
                        sys.exit()

                # Enemy actions
                for enemy in self.enemies:
                    e_state  = enemy.get_state(self.env, self.uav.position)
                    e_action = self.enemy_agent.get_action(e_state)
                    e_next, e_reward, e_done = enemy.step(
                        e_action, self.env, self.uav.position)
                    enemy_total_reward += e_reward
                    self.enemy_agent.memory.push(e_state, e_action, e_reward, e_next, e_done)
                    self.enemy_agent.train_step()
                    if e_done:
                        done      = True
                        col_enemy = 1
                        outcome   = "captured"

                if done:
                    break

                # Main UAV action
                action = self.agent.get_action(state)
                next_state, reward, done, outcome = self.uav.step(
                    action, self.env, self.enemies)
                total_reward += reward

                ur, uc = self.uav.position
                self.heatmap_data[ur, uc] += 1

                if outcome == "success":
                    is_success = 1
                elif outcome == "obstacle":
                    col_obstacle = 1

                self.agent.memory.push(state, action, reward, next_state, done)
                loss_val = self.agent.train_step()
                if loss_val > 0:
                    episode_losses.append(loss_val)

                state = next_state
                step += 1

                self.render(episode, step, total_reward, self.agent.epsilon)
                fps = 30 if episode > self.episodes - self.record_last_n else 120
                self.clock.tick(fps)

            # Per-episode epsilon decay (main and enemy agents)
            if self.agent.epsilon > self.agent.epsilon_min:
                self.agent.epsilon *= self.agent.epsilon_decay
            if self.enemy_agent.epsilon > self.enemy_agent.epsilon_min:
                self.enemy_agent.epsilon *= self.enemy_agent.epsilon_decay

            q_final = self.agent.get_q_values(state)
            self.q_value_max_history.append(float(np.max(q_final)))

            if episode % 5 == 0:
                self.agent.update_target_model()
                self.enemy_agent.update_target_model()

            self.reward_history.append(total_reward)
            self.enemy_reward_history.append(enemy_total_reward)
            self.success_history.append(is_success)
            self.episode_length_history.append(step)
            self.epsilon_history.append(self.agent.epsilon)
            self.collision_obstacle_hist.append(col_obstacle)
            self.collision_enemy_hist.append(col_enemy)
            if episode_losses:
                self.loss_history.append(np.mean(episode_losses))

            print(f"Ep {episode:4d}/{self.episodes} | "
                  f"{outcome:<10} | "
                  f"UAV {total_reward:8.1f} | "
                  f"Enemy {enemy_total_reward:6.1f} | "
                  f"Steps {step:3d} | "
                  f"ε {self.agent.epsilon:.4f}")

        self.video_writer.release()
        print("\n[ok] Video saved: final_performance_video.mp4")
        pygame.quit()
        self.generate_report_visuals()

        # ── Algorithm comparison (BFS / A* / DQN) ────────────────────────
        runner = ComparisonRunner(
            env         = self.env,
            uav         = self.uav,
            dqn_agent   = self.agent,
            enemies     = self.enemies,
            enemy_agent = self.enemy_agent,
        )
        runner.run_all()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sim = SimulationManager(episodes=1500)
    sim.run()