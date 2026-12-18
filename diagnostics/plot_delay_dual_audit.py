"""Static figures from audited raw counts; never infer counts from rounded DVP."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory
    summary = json.loads((root / 'records_audit_summary.json').read_text(encoding='utf-8'))
    formal = Path(summary['formal_directory'])
    policy = [json.loads(line) for line in (formal / 'episode_results.jsonl').read_text(encoding='utf-8').splitlines()]
    with (root / 'training_parameter_timeline.csv').open(encoding='utf-8-sig', newline='') as handle:
        timeline = list(csv.DictReader(handle))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = root / 'figures'; out.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(out / (name + '.png'), dpi=160)
        fig.savefig(out / (name + '.svg'))
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for i, group in enumerate(('A', 'D')):
        rows = [r for r in timeline if r['group'] == group]
        episode = np.asarray([int(r['episode']) for r in rows])
        axes[i, 0].plot(episode, [float(r['mu_used_observed_in_performance']) for r in rows], label='Movement mu used')
        axes[i, 0].plot(episode, [float(r['lambda_cost_used_observed']) for r in rows], '--', label='Routing lambda_cost used', alpha=.65)
        axes[i, 0].set_title(group + ': separate parameters, observed equal in these runs')
        axes[i, 0].set_ylabel('Multiplier'); axes[i, 0].legend(fontsize=8)
        axes[i, 1].plot(episode, [float(r['lambda_used_observed']) * 1e6 for r in rows], label='EE lambda used')
        axes[i, 1].set_title(group + ': blockwise EE multiplier')
        axes[i, 1].set_ylabel('lambda (bit/J)')
        for ax in axes[i]: ax.set_xlabel('Training episode'); ax.grid(alpha=.2)
    fig.suptitle('Observed used parameters from committed training histories; no TD-error history was saved')
    save(fig, '01_observed_dual_and_lambda')

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    aggregates = []
    for label, pid, color in [('Random', 'random', '#e69f00'), ('A200', 'A_ep0200', '#2878b5'), ('D200', 'D_ep0200', '#28a745')]:
        rows = [r for r in policy if r['policy_id'] == pid]
        by_scene = {}
        for r in rows: by_scene.setdefault(r['scenario_id'], []).append(r)
        mean_ratio = np.mean([np.mean([r['system_violated_packets'] / r['system_eligible_packets'] for r in group]) for group in by_scene.values()])
        pooled = sum(r['system_violated_packets'] for r in rows) / sum(r['system_eligible_packets'] for r in rows)
        aggregates.append((label, 100 * mean_ratio, 100 * pooled))
        for scene in by_scene.values():
            n = np.mean([r['system_eligible_packets'] for r in scene])
            v = np.mean([r['system_violated_packets'] for r in scene])
            axes[1].scatter(n / 1000., 100 * np.mean([r['system_violated_packets'] / r['system_eligible_packets'] for r in scene]), color=color, s=24, alpha=.6)
        axes[1].scatter([], [], color=color, label=label)
    x = np.arange(3)
    axes[0].bar(x - .17, [r[1] for r in aggregates], width=.34, label='Mean of episode ratios')
    axes[0].bar(x + .17, [r[2] for r in aggregates], width=.34, label='Pooled ratio of counts')
    axes[0].set_xticks(x, [r[0] for r in aggregates]); axes[0].set_ylabel('DVP (%)')
    axes[0].axhline(5, color='#d9534f', linestyle='--', label='5% threshold'); axes[0].legend(fontsize=8)
    axes[0].set_title('Different population weighting')
    axes[1].set_xlabel('Eligible N per episode (thousands)'); axes[1].set_ylabel('Episode DVP (%)'); axes[1].legend(fontsize=8)
    axes[1].set_title('Fixed scenes: variable packet populations')
    ns = np.linspace(min(r['system_eligible_packets'] for r in policy), max(r['system_eligible_packets'] for r in policy), 100)
    mu = policy[0]['reference']['mu_delay']
    axes[2].plot(ns / 1000., mu * .05 * ns / 10, label='Current mu * V / 10')
    axes[2].axhline(mu * .05 * 136182 / 10, linestyle='--', color='#e69f00', label='Fixed-Nref ratio scaling')
    axes[2].set_title('Illustration: all episodes have exactly 5% DVP')
    axes[2].set_xlabel('Eligible N (thousands)'); axes[2].set_ylabel('Delay deduction before threshold offset'); axes[2].legend(fontsize=8)
    for ax in axes: ax.grid(axis='y', alpha=.2)
    fig.suptitle('Raw V/N populations: same threshold does not make these aggregation rules identical')
    save(fig, '02_population_and_constraint_weighting')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    columns = [('raw_component_benefit_mbit', 'B', 1), ('raw_component_energy_cost', '-lambda E', -1),
               ('raw_component_c9_cost', '-C9', -1), ('raw_component_com_cost', '-COM', -1),
               ('raw_component_delay_cost', '-delay', -1), ('raw_component_final_reward', 'Full reward', 1)]
    for ax, group in zip(axes, ('A', 'D')):
        rows = [r for r in timeline if r['group'] == group]
        ax.boxplot([[sign * float(r[key]) for r in rows] for key, _, sign in columns], tick_labels=[label for _, label, _ in columns], showfliers=False)
        ax.set_yscale('symlog', linthresh=10); ax.axhline(0, color='grey', linewidth=.7)
        ax.set_title(group + ': episode signed components (outliers hidden)'); ax.set_ylabel('Original reward score, symlog'); ax.grid(axis='y', alpha=.2)
    fig.suptitle('Magnitude is descriptive evidence; a large delay term alone does not establish learning failure')
    save(fig, '03_training_reward_component_distributions')
    (root / 'aggregation_comparison.json').write_text(json.dumps([dict(policy=r[0], mean_episode_dvp_percent=r[1], pooled_dvp_percent=r[2]) for r in aggregates], indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'figures': 3, 'aggregation': aggregates}))


if __name__ == '__main__':
    main()
