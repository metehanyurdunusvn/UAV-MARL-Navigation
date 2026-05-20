"""
Algorithm Comparison Module
============================
Compares three navigation strategies on the same trained environment:

  BFS  — Breadth-First Search        (classical, fewest steps)
  A*   — A* with Euclidean heuristic (classical, shortest geometric path)
  DQN  — Deep Q-Network              (learned, adaptive to dynamic threats)

Two experimental scenarios:
  Static  — no enemy UAVs active  (pure navigation benchmark)
  Dynamic — trained enemy UAVs active (tests adaptability to moving threats)

Key hypothesis: classical planners (BFS, A*) perform well in static
environments but fail against dynamic adversaries because they cannot
react to moving threats.  DQN, having learned through adversarial
training, maintains high success rates in both scenarios.
"""

import numpy as np
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pathfinding import BFS, AStar

N_TRIALS = 30   # evaluation episodes per algorithm per scenario


class ComparisonRunner:
    """
    Runs BFS, A*, and DQN on the same grid and generates comparison visuals.

    Parameters
    ----------
    env          : TacticalEnvironment  — shared grid world
    uav          : UAVAgent             — main agent (provides reset / step)
    dqn_agent    : DQNAgent             — trained main-UAV policy
    enemies      : list[EnemyUAV]       — adversarial agents
    enemy_agent  : DQNAgent             — trained enemy policy
    """

    def __init__(self, env, uav, dqn_agent, enemies, enemy_agent):
        self.env         = env
        self.uav         = uav
        self.dqn_agent   = dqn_agent
        self.enemies     = enemies
        self.enemy_agent = enemy_agent
        self._results    = None

    # ── Classical planners ────────────────────────────────────────────────────

    def _solve_classical(self):
        """Run BFS and A* once (both are deterministic on a fixed grid)."""
        grid = self.env.grid.copy()
        bfs   = BFS(grid,   self.uav.start_pos, self.env.target_pos)
        astar = AStar(grid, self.uav.start_pos, self.env.target_pos)
        bfs_path,   bfs_nodes,   bfs_time   = bfs.solve()
        astar_path, astar_nodes, astar_time = astar.solve()
        return {
            'bfs':   {'path': bfs_path,   'nodes': bfs_nodes,   'time': bfs_time},
            'astar': {'path': astar_path, 'nodes': astar_nodes, 'time': astar_time},
        }

    def _simulate_fixed_path(self, planned_path):
        """
        Follow a pre-computed path while trained enemies pursue the UAV.

        The UAV blindly executes the plan; enemies respond to the UAV's
        current position each step.  Returns (success_rate, avg_steps).
        """
        if not planned_path:
            return 0.0, 0.0

        successes = []
        steps_log = []

        saved_eps = self.enemy_agent.epsilon
        self.enemy_agent.epsilon = 0.0  # pure greedy pursuit

        for _ in range(N_TRIALS):
            for enemy in self.enemies:
                enemy.reset()

            captured = False
            uav_pos  = self.uav.start_pos
            steps    = 0

            for next_pos in planned_path[1:]:
                steps += 1
                # Enemies react to current UAV position
                for enemy in self.enemies:
                    e_state  = enemy.get_state(self.env, uav_pos)
                    e_action = self.enemy_agent.get_action(e_state)
                    enemy.step(e_action, self.env, uav_pos)

                if next_pos in [e.position for e in self.enemies]:
                    captured = True
                    break

                uav_pos = next_pos
                if uav_pos == self.env.target_pos:
                    break

            reached = (uav_pos == self.env.target_pos) and not captured
            successes.append(int(reached))
            steps_log.append(steps)

        self.enemy_agent.epsilon = saved_eps
        return float(np.mean(successes)), float(np.mean(steps_log))

    # ── DQN evaluation ────────────────────────────────────────────────────────

    def _eval_dqn(self, with_enemies):
        """
        Run N_TRIALS greedy episodes (epsilon = 0) and record outcomes.
        Returns (success_rate, avg_steps).
        """
        saved_eps       = self.dqn_agent.epsilon
        saved_enemy_eps = self.enemy_agent.epsilon
        self.dqn_agent.epsilon   = 0.0
        self.enemy_agent.epsilon = 0.0

        successes = []
        steps_log = []
        enemies   = self.enemies if with_enemies else []

        for _ in range(N_TRIALS):
            self.uav.reset()
            for enemy in self.enemies:
                enemy.reset()

            state = self.uav.get_state(self.env)
            done  = False
            steps = 0

            while not done and steps < 300:
                if with_enemies:
                    for enemy in self.enemies:
                        e_state  = enemy.get_state(self.env, self.uav.position)
                        e_action = self.enemy_agent.get_action(e_state)
                        _, _, e_done = enemy.step(e_action, self.env, self.uav.position)
                        if e_done:
                            done = True
                            break
                    if done:
                        break

                action = self.dqn_agent.get_action(state)
                state, _, done, outcome = self.uav.step(action, self.env, enemies)
                steps += 1
                if outcome == 'success':
                    break

            reached = (outcome == 'success')
            successes.append(int(reached))
            steps_log.append(steps)

        self.dqn_agent.epsilon   = saved_eps
        self.enemy_agent.epsilon = saved_enemy_eps
        return float(np.mean(successes)), float(np.mean(steps_log))

    # ── Main entry point ──────────────────────────────────────────────────────

    def run_all(self):
        print("\n" + "=" * 60)
        print("  ALGORITHM COMPARISON — BFS vs A* vs DQN")
        print(f"  Trials per scenario: {N_TRIALS}")
        print("=" * 60)

        # ── Classical solvers (run once, deterministic) ──
        classical  = self._solve_classical()
        bfs_path   = classical['bfs']['path']
        astar_path = classical['astar']['path']
        print(f"  BFS  path: {len(bfs_path)} steps | "
              f"nodes: {classical['bfs']['nodes']} | "
              f"time: {classical['bfs']['time']*1000:.2f} ms")
        print(f"  A*   path: {len(astar_path)} steps | "
              f"nodes: {classical['astar']['nodes']} | "
              f"time: {classical['astar']['time']*1000:.2f} ms")

        # ── Static scenario ──
        print(f"\n  [Static scenario — no enemies]")
        bfs_s_rate,  bfs_s_steps  = (1.0, len(bfs_path))   if bfs_path   else (0.0, 0)
        ast_s_rate,  ast_s_steps  = (1.0, len(astar_path)) if astar_path else (0.0, 0)
        dqn_s_rate,  dqn_s_steps  = self._eval_dqn(with_enemies=False)
        print(f"  BFS  : {bfs_s_rate*100:.0f}% success | {bfs_s_steps} steps")
        print(f"  A*   : {ast_s_rate*100:.0f}% success | {ast_s_steps} steps")
        print(f"  DQN  : {dqn_s_rate*100:.0f}% success | {dqn_s_steps:.1f} steps (avg)")

        # ── Dynamic scenario ──
        print(f"\n  [Dynamic scenario — trained enemies active]")
        bfs_d_rate,  bfs_d_steps  = self._simulate_fixed_path(bfs_path)
        ast_d_rate,  ast_d_steps  = self._simulate_fixed_path(astar_path)
        dqn_d_rate,  dqn_d_steps  = self._eval_dqn(with_enemies=True)
        print(f"  BFS  : {bfs_d_rate*100:.0f}% success | {bfs_d_steps:.1f} steps")
        print(f"  A*   : {ast_d_rate*100:.0f}% success | {ast_d_steps:.1f} steps")
        print(f"  DQN  : {dqn_d_rate*100:.0f}% success | {dqn_d_steps:.1f} steps (avg)")

        self._results = {
            'classical': classical,
            'bfs_path':  bfs_path,
            'astar_path': astar_path,
            'static': {
                'bfs':   {'rate': bfs_s_rate, 'steps': bfs_s_steps},
                'astar': {'rate': ast_s_rate, 'steps': ast_s_steps},
                'dqn':   {'rate': dqn_s_rate, 'steps': dqn_s_steps},
            },
            'dynamic': {
                'bfs':   {'rate': bfs_d_rate, 'steps': bfs_d_steps},
                'astar': {'rate': ast_d_rate, 'steps': ast_d_steps},
                'dqn':   {'rate': dqn_d_rate, 'steps': dqn_d_steps},
            },
        }

        self._generate_visuals()
        print("=" * 60 + "\n")

    # ── Visuals ───────────────────────────────────────────────────────────────

    @staticmethod
    def _apply_style():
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

    def _grid_image(self):
        img = np.zeros((self.env.height, self.env.width, 3), dtype=np.uint8)
        for r in range(self.env.height):
            for c in range(self.env.width):
                if   self.env.grid[r, c] == 1: img[r, c] = [90,  100, 120]
                elif self.env.grid[r, c] == 2: img[r, c] = [255,  65,  85]
                else:                          img[r, c] = [25,   35,  50]
        return img

    def _generate_visuals(self):
        self._apply_style()
        r = self._results
        self._plot_paths(r['bfs_path'], r['astar_path'])
        self._plot_success_rates(r)
        self._plot_steps(r)
        self._plot_classical_efficiency(r['classical'])
        self._plot_summary_table(r)

    # ── Plot 1: side-by-side path comparison ─────────────────────────────────

    def _plot_paths(self, bfs_path, astar_path):
        fig, axes = plt.subplots(1, 3, figsize=(21, 7))
        fig.suptitle('Path Comparison: BFS vs A* vs DQN (Static Environment)',
                     fontsize=15, color='white', fontweight='bold')
        grid_img = self._grid_image()

        datasets = [
            ('BFS',                   bfs_path,            '#4ade80'),
            ('A*',                    astar_path,          '#60a5fa'),
            ('DQN  (last episode)',   self.uav.path_history, '#ffd700'),
        ]

        for ax, (label, path, col) in zip(axes, datasets):
            ax.imshow(grid_img, aspect='auto', interpolation='nearest')

            for i, enemy in enumerate(self.enemies):
                er, ec = enemy.start_pos
                ax.plot(ec, er, 's', color='#ff3232', markersize=10,
                        markeredgecolor='white', markeredgewidth=1.2,
                        label='Enemy' if i == 0 else '_nolegend_')

            if path and len(path) > 1:
                pa = np.array(path)
                ax.plot(pa[:, 1], pa[:, 0], '-',  color=col, linewidth=2.5, alpha=0.9)
                ax.plot(pa[:, 1], pa[:, 0], 'o',  color=col, markersize=3,  alpha=0.5)
                ax.plot(pa[0, 1],  pa[0, 0],  '^', color='#00ffaa', markersize=12,
                        markeredgecolor='white', markeredgewidth=1.5, zorder=5, label='Start')
                ax.plot(pa[-1, 1], pa[-1, 0], '*', color='#ff4155', markersize=16,
                        markeredgecolor='white', markeredgewidth=1.5, zorder=5, label='End')
                title_str = f'{label}\n{len(path) - 1} steps'
            else:
                title_str = f'{label}\nNo path found'

            ax.set_title(title_str, fontsize=12, color=col, fontweight='bold')
            ax.set_xlim(-0.5, self.env.width  - 0.5)
            ax.set_ylim(self.env.height - 0.5, -0.5)
            ax.tick_params(colors='#a0b0c0')
            ax.legend(facecolor='#1a2740', edgecolor='#3a4a60',
                      labelcolor='white', fontsize=8)

        plt.tight_layout()
        plt.savefig('comparison_paths.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  [ok] comparison_paths.png")

    # ── Plot 2: success rate (static vs dynamic) ─────────────────────────────

    def _plot_success_rates(self, r):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Success Rate: Static vs Dynamic Environment',
                     fontsize=14, color='white', fontweight='bold')

        algos  = ['BFS', 'A*', 'DQN']
        colors = ['#4ade80', '#60a5fa', '#ffd700']

        for ax, (scenario_label, key) in zip(
                axes,
                [('Static\n(No Enemies)', 'static'),
                 ('Dynamic\n(Trained Enemies Active)', 'dynamic')]):

            rates = [r[key]['bfs']['rate']   * 100,
                     r[key]['astar']['rate'] * 100,
                     r[key]['dqn']['rate']   * 100]

            bars = ax.bar(algos, rates, color=colors, width=0.5,
                          edgecolor='#3a4a60', linewidth=1.2)
            for bar, val in zip(bars, rates):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 1.5,
                        f'{val:.0f}%', ha='center', va='bottom',
                        color='white', fontsize=13, fontweight='bold')

            ax.set_title(scenario_label, fontsize=12, color='white')
            ax.set_ylabel('Success Rate (%)')
            ax.set_ylim(0, 115)
            ax.grid(True, axis='y')
            ax.tick_params(colors='#a0b0c0')

        plt.tight_layout()
        plt.savefig('comparison_success_rate.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  [ok] comparison_success_rate.png")

    # ── Plot 3: steps comparison ──────────────────────────────────────────────

    def _plot_steps(self, r):
        fig, ax = plt.subplots(figsize=(12, 6))

        scenarios = ['Static', 'Dynamic']
        x = np.arange(len(scenarios))
        w = 0.22

        bfs_s   = [r['static']['bfs']['steps'],   r['dynamic']['bfs']['steps']]
        astar_s = [r['static']['astar']['steps'],  r['dynamic']['astar']['steps']]
        dqn_s   = [r['static']['dqn']['steps'],    r['dynamic']['dqn']['steps']]

        b1 = ax.bar(x - w, bfs_s,   w, label='BFS',  color='#4ade80', edgecolor='#3a4a60')
        b2 = ax.bar(x,     astar_s, w, label='A*',   color='#60a5fa', edgecolor='#3a4a60')
        b3 = ax.bar(x + w, dqn_s,   w, label='DQN',  color='#ffd700', edgecolor='#3a4a60')

        for group in [b1, b2, b3]:
            for bar in group:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3,
                        f'{h:.1f}', ha='center', va='bottom',
                        color='white', fontsize=10)

        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, fontsize=12)
        ax.set_ylabel('Average Steps to Episode End')
        ax.set_title('Steps per Episode: BFS vs A* vs DQN\n'
                     '(Fewer steps in successful episodes = more efficient path)',
                     fontsize=13, color='white')
        ax.legend()
        ax.grid(True, axis='y')
        plt.tight_layout()
        plt.savefig('comparison_steps.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  [ok] comparison_steps.png")

    # ── Plot 4: classical planner internal efficiency ─────────────────────────

    def _plot_classical_efficiency(self, classical):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Classical Planner Efficiency: BFS vs A*',
                     fontsize=14, color='white', fontweight='bold')

        algos  = ['BFS', 'A*']
        colors = ['#4ade80', '#60a5fa']
        explored = [classical['bfs']['nodes'], classical['astar']['nodes']]
        times    = [classical['bfs']['time'] * 1000, classical['astar']['time'] * 1000]

        for ax, vals, ylabel, title in zip(
                axes,
                [explored, times],
                ['Nodes Explored', 'Planning Time (ms)'],
                ['Search Space Explored', 'Computation Time']):

            bars = ax.bar(algos, vals, color=colors, width=0.4, edgecolor='#3a4a60')
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() * 1.02,
                        f'{val:.1f}', ha='center', va='bottom',
                        color='white', fontsize=12, fontweight='bold')
            ax.set_ylabel(ylabel)
            ax.set_title(title, color='white')
            ax.grid(True, axis='y')

            if vals[0] > 0:
                pct = (1 - vals[1] / vals[0]) * 100
                ax.annotate(
                    f'A* uses {pct:.0f}% fewer\nnodes than BFS',
                    xy=(0.5, 0.78), xycoords='axes fraction', ha='center',
                    color='#facc15', fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a2740',
                              edgecolor='#facc15', alpha=0.85))

        plt.tight_layout()
        plt.savefig('comparison_classical_efficiency.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  [ok] comparison_classical_efficiency.png")

    # ── Plot 5: summary table ─────────────────────────────────────────────────

    def _plot_summary_table(self, r):
        fig, ax = plt.subplots(figsize=(16, 4))
        ax.axis('off')
        fig.patch.set_facecolor('#0f1a2b')

        cols = ['Algorithm', 'Type',
                'Static\nSuccess', 'Static\nSteps',
                'Dynamic\nSuccess', 'Dynamic\nSteps',
                'Planning\nTime', 'Nodes\nExplored']

        bfs_c  = r['classical']['bfs']
        ast_c  = r['classical']['astar']

        rows = [
            ['BFS', 'Classical (Uninformed)',
             f"{r['static']['bfs']['rate']*100:.0f}%",
             f"{r['static']['bfs']['steps']}",
             f"{r['dynamic']['bfs']['rate']*100:.0f}%",
             f"{r['dynamic']['bfs']['steps']:.1f}",
             f"{bfs_c['time']*1000:.3f} ms",
             str(bfs_c['nodes'])],
            ['A*', 'Classical (Informed)',
             f"{r['static']['astar']['rate']*100:.0f}%",
             f"{r['static']['astar']['steps']}",
             f"{r['dynamic']['astar']['rate']*100:.0f}%",
             f"{r['dynamic']['astar']['steps']:.1f}",
             f"{ast_c['time']*1000:.3f} ms",
             str(ast_c['nodes'])],
            ['DQN', 'Deep Reinforcement Learning',
             f"{r['static']['dqn']['rate']*100:.0f}%",
             f"{r['static']['dqn']['steps']:.1f}",
             f"{r['dynamic']['dqn']['rate']*100:.0f}%",
             f"{r['dynamic']['dqn']['steps']:.1f}",
             'N/A (inference)',
             'N/A'],
        ]

        cell_colours = [
            ['#1a3050'] * 8,
            ['#1a3050'] * 8,
            ['#2a1a50'] * 8,
        ]

        table = ax.table(cellText=rows, colLabels=cols,
                         cellColours=cell_colours,
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.4)

        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor('#3a4a60')
            cell.set_text_props(color='white')
            if row == 0:
                cell.set_facecolor('#0a1628')
                cell.set_text_props(color='#facc15', fontweight='bold')

        ax.set_title('Algorithm Comparison — Summary Table',
                     fontsize=15, color='white', fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('comparison_summary_table.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  [ok] comparison_summary_table.png")
