"""
Analyze consensus game logs and visualize the agent network graph.
Extracts neighbor relationships from the log and creates network visualizations.
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
import sys

try:
    import networkx as nx
    import matplotlib.pyplot as plt
    import math
    try:
        import numpy as np
    except Exception:
        np = None
except ImportError:
    print("Error: networkx and matplotlib are required. Install with:")
    print("  pip install networkx matplotlib")
    sys.exit(1)

# %%
def load_log(log_path):
    """Load a JSONL log file and extract agent entries."""
    entries = []
    # Try a few common encodings to avoid UnicodeDecodeError on Windows
    encodings_to_try = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
    for enc in encodings_to_try:
        try:
            with open(log_path, 'r', encoding=enc) as f:
                for line in f:
                    if line.strip():
                        try:
                            entries.append(json.loads(line))
                        except json.JSONDecodeError:
                            print(f"Warning: Could not parse line: {line[:50]}...")
            return entries
        except UnicodeDecodeError:
            # try next encoding
            entries = []
            continue

    # Final fallback: open with UTF-8 and replace invalid bytes so we can at least salvage data
    with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"Warning: Could not parse line: {line[:50]}...")

    print("Note: file was opened with replacement for invalid bytes; some characters may be corrupted.")
    return entries


def extract_graph(entries):
    """Extract the neighbor graph from log entries.
    
    Returns:
        G (nx.Graph): Undirected graph of agent connections
        agent_prefs (dict): Mapping of agent_id to preference (Red/Blue)
        agent_first_color (dict): First color chosen by each agent
    """
    G = nx.Graph()
    agent_prefs = {}
    agent_first_color = {}
    
    # Check for graph metadata entry (round 0)
    for entry in entries:
        if entry.get('round') == 0 and entry.get('action') == 'graph_metadata':
            metadata = entry.get('_metadata', {})
            edges = metadata.get('edges', [])
            node_prefs = metadata.get('node_preferences', {})
            
            # Rebuild graph from metadata
            for edge in edges:
                G.add_edge(edge[0], edge[1])
            
            # Load preferences from metadata
            for node_id_str, pref in node_prefs.items():
                node_id = int(node_id_str)
                agent_prefs[node_id] = pref
                G.add_node(node_id)  # Ensure isolated nodes are included
            
            # Extract first colors from initial entries
            for e in entries:
                if e.get('round') == 1 and e.get('action') == 'set_color':
                    agent_id = e.get('agent_id')
                    color = e.get('agent_color')
                    if agent_id not in agent_first_color:
                        agent_first_color[agent_id] = color
            
            return G, agent_prefs, agent_first_color
    
    # Fallback: extract from neighbor_ids if no metadata (old logs)
    for entry in entries:
        agent_id = entry['agent_id']
        neighbor_ids = entry.get('neighbor_ids', [])
        pref = entry.get('agent_preference')
        color = entry.get('agent_color')
        
        if agent_id not in agent_prefs:
            agent_prefs[agent_id] = pref
        
        if agent_id not in agent_first_color:
            agent_first_color[agent_id] = color
        
        # Add agent node if not present
        if not G.has_node(agent_id):
            G.add_node(agent_id)
        
        # Add edges to neighbors
        for neighbor_id in neighbor_ids:
            G.add_edge(agent_id, neighbor_id)
    
    return G, agent_prefs, agent_first_color


def analyze_network(G):
    """Compute basic network metrics."""
    metrics = {
        'num_agents': G.number_of_nodes(),
        'num_connections': G.number_of_edges(),
        'avg_neighbors': sum(dict(G.degree()).values()) / G.number_of_nodes() if G.number_of_nodes() > 0 else 0,
        'density': nx.density(G),
        'num_components': nx.number_connected_components(G),
        'is_connected': nx.is_connected(G),
    }
    
    # Per-agent degree
    degree_dict = dict(G.degree())
    metrics['degree_by_agent'] = degree_dict
    
    return metrics


def extract_color_timeseries(entries):
    """Build a time series of agent colors per round.

    Returns:
        rounds (list[int]): sorted list of round numbers
        per_round_counts (list[dict]): for each round, counts {'Red': int, 'Blue': int, 'None': int}
        agent_round_colors (dict): mapping agent_id -> {round: color}
    """
    # Collect all rounds and color updates
    agent_round_colors = defaultdict(dict)
    rounds_set = set()
    all_agent_ids = set()

    # First pass to get all agent IDs
    for e in entries:
        if e.get('agent_id') is not None:
            all_agent_ids.add(e.get('agent_id'))

    for e in entries:
        r = e.get('round')
        if r is None or r == 0:
            continue
        rounds_set.add(r)
        aid = e.get('agent_id')
        color = e.get('agent_color')
        if aid is None:
            continue
        if e.get('action') == 'set_color':
            # Record the color observed for that agent at that round (may overwrite if duplicated)
            agent_round_colors[aid][r] = color

    if not rounds_set:
        return [], [], {}

    rounds = sorted(rounds_set)

    # For each round count how many agents are Red/Blue/None
    per_round_counts = []
    # Use all agents found in the log, not just those who set a color
    all_agents = sorted(list(all_agent_ids))
    for r in rounds:
        counts = {'Red': 0, 'Blue': 0, 'None': 0}
        for aid in all_agents:
            # Carry forward color from previous round if not present in current
            if r > 1 and r not in agent_round_colors[aid]:
                prev_r = rounds[rounds.index(r) - 1]
                agent_round_colors[aid][r] = agent_round_colors[aid].get(prev_r)

            color = agent_round_colors.get(aid, {}).get(r)
            if color is None:
                counts['None'] += 1
            elif color == 'Red':
                counts['Red'] += 1
            elif color == 'Blue':
                counts['Blue'] += 1
            elif color == 'None': # Handle 'None' as a string
                counts['None'] += 1
        per_round_counts.append(counts)

    return rounds, per_round_counts, agent_round_colors


def visualize_color_timeseries(rounds, per_round_counts, output_path='color_timeseries.png'):
    """Plot Red/Blue/None counts across rounds and save to file."""
    if not rounds or not per_round_counts:
        print('No color timeseries data to plot.')
        return

    xs = rounds
    reds = [c['Red'] for c in per_round_counts]
    blues = [c['Blue'] for c in per_round_counts]
    nons = [c['None'] for c in per_round_counts]

    plt.figure(figsize=(10, 5))
    plt.plot(xs, reds, label='Red', color='red', marker='o')
    plt.plot(xs, blues, label='Blue', color='blue', marker='o')
    plt.plot(xs, nons, label='None', color='gray', marker='o')
    plt.xlabel('Round')
    plt.ylabel('Number of agents')
    plt.title('Agent color counts by round')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f'Color timeseries saved to: {output_path}')
    plt.close()


def extract_compact_domains(G, agent_round_colors, rounds):
    """Find compact domains (fully-connected same-colored agents grouped by connectivity) per round.

    A compact domain is defined as a connected component of agents with the same color.
    Within each color group, we find connected components, which represent cohesive domains
    even if they're not fully connected.

    Returns:
        domains_by_round (dict): round -> list of compact domains
            Each domain is a frozenset of agent_ids in a connected component of same color
        domain_stats (list): per round, dict with 'num_domains', 'avg_size', 'max_size'
    """
    domains_by_round = {}
    domain_stats = []

    for r in rounds:
        # Get agents with each color in this round
        red_agents = set()
        blue_agents = set()
        for aid in G.nodes():
            color = agent_round_colors.get(aid, {}).get(r)
            if color == 'Red':
                red_agents.add(aid)
            elif color == 'Blue':
                blue_agents.add(aid)

        # Find connected components within each color group
        domains = []
        for color_agents in [red_agents, blue_agents]:
            if not color_agents:
                continue
            # Create subgraph of only this color's agents
            subgraph = G.subgraph(color_agents).copy()
            # Find all connected components in the subgraph
            # Each connected component is a compact domain
            for component in nx.connected_components(subgraph):
                domains.append(frozenset(component))

        domains_by_round[r] = domains

        # Compute statistics
        if domains:
            sizes = [len(d) for d in domains]
            stats = {
                'num_domains': len(domains),
                'avg_size': sum(sizes) / len(sizes),
                'max_size': max(sizes),
                'min_size': min(sizes)
            }
        else:
            stats = {'num_domains': 0, 'avg_size': 0, 'max_size': 0, 'min_size': 0}

        domain_stats.append(stats)

    return domains_by_round, domain_stats


def visualize_compact_domains(rounds, domain_stats, output_path='compact_domains.png'):
    """Plot compact domain count and size across rounds."""
    if not rounds or not domain_stats:
        print('No compact domain data to plot.')
        return

    xs = rounds
    num_domains = [s['num_domains'] for s in domain_stats]
    avg_sizes = [s['avg_size'] for s in domain_stats]
    max_sizes = [s['max_size'] for s in domain_stats]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # Subplot 1: Number of compact domains per round
    axes[0].plot(xs, num_domains, label='Num Domains', color='purple', marker='s', linewidth=2)
    axes[0].set_ylabel('Number of Compact Domains')
    axes[0].set_title('Compact Domains: Count per Round')
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Subplot 2: Average and max domain size
    axes[1].plot(xs, avg_sizes, label='Avg Size', color='green', marker='o', linewidth=2)
    axes[1].plot(xs, max_sizes, label='Max Size', color='orange', marker='^', linewidth=2)
    axes[1].set_xlabel('Round')
    axes[1].set_ylabel('Domain Size (# agents)')
    axes[1].set_title('Compact Domains: Size Statistics per Round')
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f'Compact domains plot saved to: {output_path}')
    plt.close()


def print_compact_domain_summary(rounds, domain_stats, domains_by_round):
    """Print summary of compact domains evolution."""
    print("\n" + "="*60)
    print("COMPACT DOMAINS ANALYSIS")
    print("="*60)
    
    for r, stats in zip(rounds, domain_stats):
        print(f"\nRound {r}:")
        print(f"  Number of compact domains: {stats['num_domains']}")
        if stats['num_domains'] > 0:
            print(f"  Avg domain size: {stats['avg_size']:.2f}")
            print(f"  Max domain size: {stats['max_size']}")
            print(f"  Min domain size: {stats['min_size']}")
            domains = domains_by_round.get(r, [])
            print(f"  Domain members: {[sorted(list(d)) for d in domains]}")
        else:
            print(f"  (No fully-connected same-color subgraphs found)")
    
    print("="*60 + "\n")


def calculate_node_activity(agent_round_colors, rounds):
    """Calculate activity (color changes) for each node across all rounds.

    Returns:
        activity (dict): agent_id -> {
            'color_changes': int (number of times this agent changed color),
            'first_color': str,
            'final_color': str,
            'color_sequence': list of colors per round
        }
    """
    activity = {}
    
    # Get all unique agent IDs (keys of agent_round_colors)
    all_agents = sorted(agent_round_colors.keys())
    
    # Calculate activity for each agent
    for aid in all_agents:
        # Build color sequence for this agent across all rounds
        color_seq = [agent_round_colors.get(aid, {}).get(r) for r in rounds]
        
        # Count color changes (transitions from one color to a different color)
        changes = 0
        for i in range(1, len(color_seq)):
            if color_seq[i] != color_seq[i-1]:
                changes += 1
        
        activity[aid] = {
            'color_changes': changes,
            'first_color': color_seq[0] if color_seq else None,
            'final_color': color_seq[-1] if color_seq else None,
            'color_sequence': color_seq
        }
    
    return activity


def calculate_communication_per_round(entries, rounds):
    """Calculate the number of communication messages (send/broadcast actions) per round.

    Returns:
        comm_per_round (dict): round -> int (number of communication actions in that round)
    """
    comm_per_round = {}
    
    for r in rounds:
        # Count all entries in this round where the action is a message
        messages = 0
        for e in entries:
            if e.get('round') == r:
                action = e.get('action', '')
                # Count messaging actions: msg_to_X or broadcast
                if 'msg' in action.lower() or 'broadcast' in action.lower():
                    messages += 1
        comm_per_round[r] = messages
    
    return comm_per_round


def visualize_communication_per_round(rounds, comm_per_round, output_path='communication_per_round.png'):
    """Create a line chart showing communication usage per round."""
    if not comm_per_round:
        print('No communication data to plot.')
        return
    
    xs = rounds
    ys = [comm_per_round.get(r, 0) for r in rounds]
    
    plt.figure(figsize=(10, 6))
    plt.plot(xs, ys, marker='o', linestyle='-', linewidth=2, markersize=6, color='darkblue', label='Messages')
    plt.fill_between(xs, ys, alpha=0.3, color='blue')
    
    plt.xlabel('Round')
    plt.ylabel('Number of Communication Actions')
    plt.title('Communication Usage per Round')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f'Communication per round chart saved to: {output_path}')
    plt.close()


def print_communication_summary(rounds, comm_per_round):
    """Print communication statistics."""
    print("\n" + "="*60)
    print("COMMUNICATION ANALYSIS")
    print("="*60)
    
    if not comm_per_round:
        print("No communication data available.")
        print("="*60 + "\n")
        return
    
    comm_list = [comm_per_round.get(r, 0) for r in rounds]
    total_comm = sum(comm_list)
    
    print(f"\nTotal communication actions: {total_comm}")
    print(f"Max messages in a round: {max(comm_list)}")
    print(f"Min messages in a round: {min(comm_list)}")
    print(f"Avg messages per round: {sum(comm_list) / len(comm_list):.2f}")
    
    print(f"\nCommunication per Round:")
    for r in rounds:
        num_comm = comm_per_round.get(r, 0)
        print(f"  Round {r}: {num_comm} communication actions")
    
    print("="*60 + "\n")


def calculate_round_changes(agent_round_colors, rounds):
    """Calculate how many nodes changed color IN EACH ROUND.

    Returns:
        round_changes (dict): round -> int (number of agents that changed color in that round)
    """
    round_changes = {}
    
    # Get all unique agent IDs
    all_agents = set(agent_round_colors.keys())
    
    all_agents = sorted(all_agents)
    
    # For each round, count how many agents changed from the previous round
    for i, r in enumerate(rounds):
        if i == 0:
            # First round: count agents that have a defined color (transitioned from None to a color)
            changes_in_round = 0
            for aid in all_agents:
                color = agent_round_colors.get(aid, {}).get(r)
                if color is not None and color != 'None':  # Transitioned from nothing to a color
                    changes_in_round += 1
            round_changes[r] = changes_in_round
        else:
            prev_r = rounds[i - 1]
            changes_in_round = 0
            
            for aid in all_agents:
                prev_color = agent_round_colors.get(aid, {}).get(prev_r)
                curr_color = agent_round_colors.get(aid, {}).get(r)
                
                # Count as a change if colors differ (including None transitions)
                if prev_color != curr_color:
                    changes_in_round += 1
            
            round_changes[r] = changes_in_round
    
    return round_changes


def visualize_node_activity(activity, output_path='node_activity.png'):
    """Create a bar chart showing color changes per node."""
    if not activity:
        print('No node activity data to plot.')
        return
    
    agent_ids = sorted(activity.keys())
    changes = [activity[aid]['color_changes'] for aid in agent_ids]
    
    plt.figure(figsize=(10, 6))
    x_pos = range(len(agent_ids))
    bars = plt.bar(x_pos, changes, color='steelblue', edgecolor='navy', alpha=0.7)
    
    # Color bars by activity level (more changes = warmer color)
    max_changes = max(changes) if changes and max(changes)!= 0 else 1
    colors_map = plt.cm.RdYlGn_r([(c / max_changes) for c in changes])
    for bar, color in zip(bars, colors_map):
        bar.set_color(color)
    
    plt.xlabel('Agent ID')
    plt.ylabel('Number of Color Changes')
    plt.title('Node Activity: Color Changes per Agent (Across All Rounds)')
    plt.xticks(x_pos, [f'Agent {aid}' for aid in agent_ids], rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f'Node activity chart saved to: {output_path}')
    plt.close()


def visualize_round_changes(rounds, round_changes, output_path='round_changes.png'):
    """Create a line chart showing how many nodes changed color per round."""
    if not round_changes:
        print('No round changes data to plot.')
        return
    
    xs = rounds
    ys = [round_changes.get(r, 0) for r in rounds]
    
    plt.figure(figsize=(10, 6))
    plt.plot(xs, ys, marker='o', linestyle='-', linewidth=2, markersize=6, color='darkgreen')
    plt.fill_between(xs, ys, alpha=0.3, color='green')
    
    plt.xlabel('Round')
    plt.ylabel('Number of Nodes Changing Color')
    plt.title('Round Changes: Nodes Changing Color per Round')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f'Round changes chart saved to: {output_path}')
    plt.close()


def print_node_activity_summary(activity):
    """Print detailed node activity statistics."""
    print("\n" + "="*60)
    print("NODE ACTIVITY ANALYSIS (Per-Node Color Changes)")
    print("="*60)
    
    if not activity:
        print("No activity data available.")
        print("="*60 + "\n")
        return
    
    # Sort by number of changes (descending)
    sorted_agents = sorted(activity.items(), key=lambda x: x[1]['color_changes'], reverse=True)
    
    print(f"\nTotal agents: {len(activity)}")
    print(f"Max color changes: {sorted_agents[0][1]['color_changes']}")
    print(f"Min color changes: {sorted_agents[-1][1]['color_changes']}")
    print(f"Avg color changes: {sum(a['color_changes'] for _, a in activity.items()) / len(activity):.2f}")
    
    print(f"\nDetailed Activity per Agent:")
    for aid, act in sorted_agents:
        print(f"  Agent {aid}:")
        print(f"    Color changes: {act['color_changes']}")
        print(f"    First color: {act['first_color']}")
        print(f"    Final color: {act['final_color']}")
        print(f"    Sequence: {' → '.join(str(c) for c in act['color_sequence'])}")
    
    print("="*60 + "\n")


def print_round_changes_summary(rounds, round_changes):
    """Print round changes statistics."""
    print("\n" + "="*60)
    print("ROUND CHANGES ANALYSIS (Nodes Changing Color per Round)")
    print("="*60)
    
    if not round_changes:
        print("No round changes data available.")
        print("="*60 + "\n")
        return
    
    changes_list = [round_changes.get(r, 0) for r in rounds]
    
    print(f"\nTotal rounds: {len(rounds)}")
    print(f"Max nodes changing in a round: {max(changes_list)}")
    print(f"Min nodes changing in a round: {min(changes_list)}")
    print(f"Avg nodes changing per round: {sum(changes_list) / len(changes_list):.2f}")
    
    print(f"\nChanges per Round:")
    for r in rounds:
        num_changes = round_changes.get(r, 0)
        print(f"  Round {r}: {num_changes} nodes changed color")
    
    print("="*60 + "\n")


def visualize_graph(G, agent_prefs, agent_first_color, output_path='agent_network.png'):
    """Create a network visualization with color-coding by preference and node size by degree."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Use spring layout for better visualization
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # --- Subplot 1: Colored by Preference ---
    ax = axes[0]
    
    # Color nodes by preference
    node_colors = []
    for node in G.nodes():
        pref = agent_prefs.get(node)
        if pref == 'Red':
            node_colors.append('red')
        elif pref == 'Blue':
            node_colors.append('blue')
        else:
            node_colors.append('gray')
    
    # Size by degree
    node_sizes = [300 + 100 * G.degree(node) for node in G.nodes()]
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, ax=ax, alpha=0.8)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)
    
    ax.set_title('Agent Network - Colored by Preference\n(Red/Blue preference)', fontsize=12, fontweight='bold')
    ax.axis('off')
    
    # --- Subplot 2: Colored by First Action ---
    ax = axes[1]
    
    # Color nodes by first color chosen
    node_colors = []
    for node in G.nodes():
        color = agent_first_color.get(node)
        if color == 'Red':
            node_colors.append('red')
        elif color == 'Blue':
            node_colors.append('blue')
        else:
            node_colors.append('gray')
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, ax=ax, alpha=0.8)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)
    
    ax.set_title('Agent Network - Colored by First Choice\n(Initial color chosen)', fontsize=12, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Graph saved to: {output_path}")
    plt.close()


def print_network_info(metrics, agent_prefs):
    """Print network analysis summary."""
    print("\n" + "="*60)
    print("NETWORK ANALYSIS SUMMARY")
    print("="*60)
    print(f"Number of Agents: {metrics['num_agents']}")
    print(f"Total Connections: {metrics['num_connections']}")
    print(f"Average Neighbors per Agent: {metrics['avg_neighbors']:.2f}")
    print(f"Network Density: {metrics['density']:.3f}")
    print(f"Connected Components: {metrics['num_components']}")
    print(f"Is Fully Connected: {metrics['is_connected']}")
    
    print(f"\nNeighbors per Agent:")
    for agent_id in sorted(metrics['degree_by_agent'].keys()):
        degree = metrics['degree_by_agent'][agent_id]
        pref = agent_prefs.get(agent_id, 'Unknown')
        print(f"  Agent {agent_id}: {degree} neighbors (prefers {pref})")
    
    # Count preferences
    red_count = sum(1 for p in agent_prefs.values() if p == 'Red')
    blue_count = sum(1 for p in agent_prefs.values() if p == 'Blue')
    print(f"\nPreference Distribution:")
    print(f"  Red: {red_count} agents")
    print(f"  Blue: {blue_count} agents")
    print("="*60 + "\n")


def compute_centralities(G):
    """Compute several centrality measures for nodes in G.

    Returns a dict mapping names -> {node: value}
    """
    centralities = {}
    try:
        centralities['degree'] = nx.degree_centrality(G)
    except Exception:
        centralities['degree'] = {n: d for n, d in G.degree()}

    try:
        centralities['betweenness'] = nx.betweenness_centrality(G)
    except Exception:
        centralities['betweenness'] = {n: 0.0 for n in G.nodes()}

    try:
        # eigenvector centrality may fail on some graphs; try numpy backend
        centralities['eigenvector'] = nx.eigenvector_centrality_numpy(G)
    except Exception:
        try:
            centralities['eigenvector'] = nx.eigenvector_centrality(G, max_iter=200)
        except Exception:
            centralities['eigenvector'] = {n: 0.0 for n in G.nodes()}

    return centralities


def visualize_centrality_vs_activity(activity, centralities, output_path_template='centrality_activity.png'):
    """Scatter plot of centrality vs activity (color changes) per node."""
    if not activity or not centralities:
        print('No data for centrality vs activity plot.')
        return

    for name, cent_dict in centralities.items():
        agent_ids = sorted(activity.keys())
        x = [cent_dict.get(aid, 0.0) for aid in agent_ids]
        y = [activity[aid]['color_changes'] for aid in agent_ids]

        plt.figure(figsize=(8, 6))
        plt.scatter(x, y, s=80, c='teal', alpha=0.8, edgecolor='k')
        for i, aid in enumerate(agent_ids):
            plt.text(x[i], y[i], str(aid), fontsize=9, ha='right', va='bottom')

        plt.xlabel(f'{name.capitalize()} Centrality')
        plt.ylabel('Color Changes (activity)')
        plt.title(f'{name.capitalize()} Centrality vs Node Activity')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        output_path = output_path_template.replace('.png', f'_{name}.png')
        plt.savefig(output_path, dpi=200)
        print(f'Centrality vs activity plot saved to: {output_path}')
        plt.close()


def print_centrality_activity_summary(activity, centralities):
    """Print correlation statistics between centrality measures and activity."""
    print('\n' + '='*60)
    print('CENTRALITY vs ACTIVITY')
    print('='*60)
    
    if not activity or not centralities:
        print('No centrality/activity data available.')
        print('='*60 + '\n')
        return

    # Prepare arrays
    agent_ids = sorted(activity.keys())
    acts = [activity[aid]['color_changes'] for aid in agent_ids]

    for name, cent in centralities.items():
        vals = [cent.get(aid, 0.0) for aid in agent_ids]
        # compute Pearson correlation
        try:
            if np is not None:
                corr = float(np.corrcoef(vals, acts)[0,1])
            else:
                # manual Pearson
                mx = sum(vals)/len(vals)
                my = sum(acts)/len(acts)
                num = sum((v-mx)*(a-my) for v,a in zip(vals, acts))
                den = (sum((v-mx)**2 for v in vals)*sum((a-my)**2 for a in acts))**0.5
                corr = num/den if den != 0 else 0.0
        except Exception:
            corr = 0.0

        avg_cent = sum(vals)/len(vals) if vals else 0.0
        print(f"Centrality: {name} | avg={avg_cent:.4f} | Pearson corr with activity={corr:.4f}")

    print('='*60 + '\n')


def visualize_centrality_vs_stubbornness(stubbornness_score, centralities, output_path_template='centrality_stubbornness.png'):
    """Scatter plot of centrality vs stubbornness per node."""
    if not stubbornness_score or not centralities:
        print('No data for centrality vs stubbornness plot.')
        return

    for name, cent_dict in centralities.items():
        # Align agent IDs from both dictionaries
        agent_ids = sorted(stubbornness_score.keys())
        
        x = [cent_dict.get(aid, 0.0) for aid in agent_ids]
        y = [stubbornness_score.get(aid, 0) for aid in agent_ids]

        plt.figure(figsize=(8, 6))
        plt.scatter(x, y, s=80, c='purple', alpha=0.8, edgecolor='k')
        for i, aid in enumerate(agent_ids):
            plt.text(x[i], y[i], str(aid), fontsize=9, ha='right', va='bottom')

        plt.xlabel(f'{name.capitalize()} Centrality')
        plt.ylabel('Stubborn Moves')
        plt.title(f'{name.capitalize()} Centrality vs Stubbornness')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        output_path = output_path_template.replace('.png', f'_{name}.png')
        plt.savefig(output_path, dpi=200)
        print(f'Centrality vs stubbornness plot saved to: {output_path}')
        plt.close()


def calculate_stubbornness(G, agent_round_colors, rounds):
    """
    Calculate stubbornness for each agent.

    A stubborn move is when an agent chooses a color different from the
    majority color of its neighbors in a given round.

    Returns:
        stubbornness_score (dict): agent_id -> int (count of stubborn moves)
        stubborn_moves_by_round (dict): round -> list of agent_ids who were stubborn
    """
    stubbornness_score = defaultdict(int)
    stubborn_moves_by_round = defaultdict(list)

    all_agents = sorted(agent_round_colors.keys())

    for r in rounds:
        for aid in all_agents:
            agent_color = agent_round_colors.get(aid, {}).get(r)
            if agent_color is None or agent_color == 'None':
                continue  # Can't be stubborn if color is not set

            neighbors = list(G.neighbors(aid))
            if not neighbors:
                continue  # No neighbors, can't be stubborn

            neighbor_colors = {'Red': 0, 'Blue': 0, 'None': 0}
            for nid in neighbors:
                n_color = agent_round_colors.get(nid, {}).get(r)
                if n_color in neighbor_colors:
                    neighbor_colors[n_color] += 1
            
            # Determine majority color among neighbors
            majority_color = None
            if neighbor_colors['Red'] > neighbor_colors['Blue']:
                majority_color = 'Red'
            elif neighbor_colors['Blue'] > neighbor_colors['Red']:
                majority_color = 'Blue'
            # If tie, there is no majority, so agent can't be stubborn.

            if majority_color and agent_color != majority_color:
                stubbornness_score[aid] += 1
                stubborn_moves_by_round[r].append(aid)

    return dict(stubbornness_score), dict(stubborn_moves_by_round)


def print_stubbornness_summary(stubbornness_score, stubborn_moves_by_round):
    """Print summary of agent stubbornness."""
    print("\n" + "="*60)
    print("STUBBORNNESS ANALYSIS (Going Against Neighbor Majority)")
    print("="*60)

    if not stubbornness_score:
        print("No stubborn moves detected.")
        print("="*60 + "\n")
        return

    sorted_agents = sorted(stubbornness_score.items(), key=lambda x: x[1], reverse=True)
    
    print("\nTotal Stubborn Moves per Agent:")
    for aid, score in sorted_agents:
        print(f"  Agent {aid}: {score} stubborn moves")

    print("\nStubborn Moves by Round:")
    for r in sorted(stubborn_moves_by_round.keys()):
        agents = stubborn_moves_by_round[r]
        print(f"  Round {r}: Agents {agents} were stubborn")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Analyze consensus game network graph')
    parser.add_argument('logfile', nargs='?', help='Path to JSONL log file (default: most recent log_*.jsonl)')
    parser.add_argument('--output', '-o', default='agent_network.png', help='Output image path (default: agent_network.png)')
    parser.add_argument('--color-output', default='color_timeseries.png', help='Output path for color timeseries plot (default: color_timeseries.png)')
    parser.add_argument('--domains-output', default='compact_domains.png', help='Output path for compact domains plot (default: compact_domains.png)')
    parser.add_argument('--activity-output', default='node_activity.png', help='Output path for node activity plot (default: node_activity.png)')
    parser.add_argument('--round-changes-output', default='round_changes.png', help='Output path for round changes plot (default: round_changes.png)')
    parser.add_argument('--communication-output', default='communication_per_round.png', help='Output path for communication plot (default: communication_per_round.png)')
    parser.add_argument('--no-plot', action='store_true', help='Skip graph visualization')
    parser.add_argument('--no-print', action='store_true', help='Skip printing network info')
    parser.add_argument('--no-domains', action='store_true', help='Skip compact domain analysis')
    parser.add_argument('--no-activity', action='store_true', help='Skip node activity analysis')
    parser.add_argument('--no-centrality', action='store_true', help='Skip centrality vs activity analysis')
    parser.add_argument('--centrality-output', default='centrality_activity.png', help='Output path for centrality vs activity plot')
    parser.add_argument('--no-stubbornness', action='store_true', help='Skip stubbornness analysis')
    parser.add_argument('--stubbornness-output', default='stubbornness_per_agent.png', help='Output path for stubbornness plot')
    parser.add_argument('--stubbornness-centrality-output', default='centrality_stubbornness.png', help='Output path for stubbornness vs centrality plot')
    parser.add_argument('--compare-files', nargs='+', help='List of log files to compare communication distributions')
    
    args = parser.parse_args()
    
    # --- Comparison Mode ---
    if args.compare_files:
        print(f"Comparing communication distributions for {len(args.compare_files)} files...")
        data_dict = {}
        for fpath_str in args.compare_files:
            fpath = Path(fpath_str)
            if not fpath.exists():
                print(f"Warning: File {fpath} does not exist. Skipping.")
                continue
            
            entries = load_log(fpath)
            # Extract rounds
            rounds_set = set()
            for e in entries:
                r = e.get('round')
                if r is not None and r != 0:
                    rounds_set.add(r)
            rounds = sorted(rounds_set)
            
            if not rounds:
                print(f"Warning: No rounds found in {fpath.name}")
                continue

            comm_per_round = calculate_communication_per_round(entries, rounds)
            # Create list of counts aligned with rounds
            counts = [comm_per_round[r] for r in rounds]
            data_dict[fpath.name] = counts
        
        if len(data_dict) < 2:
            print("Error: Need at least 2 valid files to compare.")
            return

        try:
            df = calculate_pairwise_effect_sizes(data_dict)
            print("\nPairwise Effect Sizes (Communication per Round):")
            print(df.to_string())
            
            # Optional: Save to CSV
            csv_name = "effect_sizes_communication.csv"
            df.to_csv(csv_name, index=False)
            print(f"\nSaved effect sizes to {csv_name}")
            
        except Exception as e:
            print(f"Error calculating effect sizes: {e}")
            print("Ensure numpy, pandas, and scipy are installed.")
            
        return # Exit after comparison

    # Find log file
    if args.logfile:
        log_path = Path(args.logfile)
    else:
        # Find most recent log_*.jsonl
        log_files = list(Path('.').glob('log_*.jsonl'))
        if not log_files:
            print("Error: No log_*.jsonl files found. Provide a log file path.")
            sys.exit(1)
        log_path = max(log_files, key=lambda p: p.stat().st_mtime)
    
    if not log_path.exists():
        print(f"Error: Log file not found: {log_path}")
        sys.exit(1)
    
    print(f"Loading log file: {log_path}")
    entries = load_log(log_path)
    print(f"Loaded {len(entries)} log entries")
    
    # Extract graph
    G, agent_prefs, agent_first_color = extract_graph(entries)
    print(f"Extracted graph: {G.number_of_nodes()} agents, {G.number_of_edges()} connections")
    
    # Analyze
    metrics = analyze_network(G)
    
    if not args.no_print:
        print_network_info(metrics, agent_prefs)
    
    # Visualize graph
    if not args.no_plot:
        visualize_graph(G, agent_prefs, agent_first_color, args.output)

    # Extract and visualize color timeseries (per-round color counts)
    rounds, per_round_counts, agent_round_colors = extract_color_timeseries(entries)
    if rounds:
        visualize_color_timeseries(rounds, per_round_counts, args.color_output)
    else:
        print('No per-round color data found in log (no set_color entries).')

    # Extract and visualize compact domains (fully-connected same-color subgraphs)
    if not args.no_domains and rounds:
        domains_by_round, domain_stats = extract_compact_domains(G, agent_round_colors, rounds)
        if not args.no_print:
            print_compact_domain_summary(rounds, domain_stats, domains_by_round)
        visualize_compact_domains(rounds, domain_stats, args.domains_output)
    
    # Calculate and visualize node activity (color changes)
    if not args.no_activity and rounds:
        activity = calculate_node_activity(agent_round_colors, rounds)
        if not args.no_print:
            print_node_activity_summary(activity)
        visualize_node_activity(activity, args.activity_output)

        # Also calculate round changes (how many nodes changed per round)
        round_changes = calculate_round_changes(agent_round_colors, rounds)
        if not args.no_print:
            print_round_changes_summary(rounds, round_changes)
        visualize_round_changes(rounds, round_changes, args.round_changes_output)

        # Calculate communication usage per round
        comm_per_round = calculate_communication_per_round(entries, rounds)
        if not args.no_print:
            print_communication_summary(rounds, comm_per_round)
        visualize_communication_per_round(rounds, comm_per_round, args.communication_output)

        # Centrality vs Activity analysis
        if not args.no_centrality:
            print('\nComputing centralities and correlating with activity...')
            centralities = compute_centralities(G)
            if not args.no_print:
                print_centrality_activity_summary(activity, centralities)
            visualize_centrality_vs_activity(activity, centralities, args.centrality_output)

        # Stubbornness analysis
        if not args.no_stubbornness:
            stubbornness_score, stubborn_moves_by_round = calculate_stubbornness(G, agent_round_colors, rounds)
            if not args.no_print:
                print_stubbornness_summary(stubbornness_score, stubborn_moves_by_round)
            # Re-use visualize_node_activity to plot stubbornness
            stubbornness_activity = {aid: {'color_changes': score} for aid, score in stubbornness_score.items()}
            visualize_node_activity(stubbornness_activity, args.stubbornness_output)
            # Also plot stubbornness vs centrality if centralities were computed
            if not args.no_centrality and 'centralities' in locals():
                visualize_centrality_vs_stubbornness(stubbornness_score, centralities, args.stubbornness_centrality_output)

    return G, metrics, agent_prefs

import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

def calculate_pairwise_effect_sizes(data_dict):
    """
    Calculates effect sizes between all pairs of datasets.
    Returns a DataFrame summarizing the results.
    """
    results = []
    
    # Get all unique pairs of datasets
    pairs = list(combinations(data_dict.keys(), 2))
    
    for name_a, name_b in pairs:
        data_a = np.array(data_dict[name_a])
        data_b = np.array(data_dict[name_b])
        
        # 1. Normality Check (Shapiro-Wilk)
        # We need both to be normal to use Parametric Effect Size
        _, p_a = stats.shapiro(data_a)
        _, p_b = stats.shapiro(data_b)
        is_normal = (p_a > 0.05) and (p_b > 0.05)
        
        # 2. Calculate Effect Size
        if is_normal:
            # --- Parametric: Cohen's d ---
            # d = (Mean1 - Mean2) / Pooled Standard Deviation
            n1, n2 = len(data_a), len(data_b)
            var1, var2 = np.var(data_a, ddof=1), np.var(data_b, ddof=1)
            
            # Pooled SD formula
            s_pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
            
            diff = np.mean(data_a) - np.mean(data_b)
            effect_size = diff / s_pooled
            metric = "Cohen's d"
            
        else:
            # --- Non-Parametric: Rank-Biserial Correlation (r) ---
            # Derived from Mann-Whitney U
            # r ranges from -1 to 1. 
            u_stat, _ = stats.mannwhitneyu(data_a, data_b)
            n1, n2 = len(data_a), len(data_b)
            
            # r = 1 - (2U / (n1 * n2))
            effect_size = 1 - (2 * u_stat) / (n1 * n2)
            metric = "Rank-Biserial r"

        # Store result
        results.append({
            'Group 1': name_a,
            'Group 2': name_b,
            'Distribution': 'Normal' if is_normal else 'Non-Normal',
            'Metric': metric,
            'Effect Size': round(effect_size, 3),
            'Magnitude': interpret_effect(effect_size, metric)
        })

    return pd.DataFrame(results)

def interpret_effect(value, metric):
    """Rough guide to interpreting effect size magnitude."""
    abs_val = abs(value)
    if metric == "Cohen's d":
        if abs_val < 0.2: return "Negligible"
        if abs_val < 0.5: return "Small"
        if abs_val < 0.8: return "Medium"
        return "Large"
    else: # Rank-Biserial r
        if abs_val < 0.1: return "Negligible"
        if abs_val < 0.3: return "Small"
        if abs_val < 0.5: return "Medium"
        return "Large"

# --- Usage Example ---
# datasets = {
#     'Baseline': [10, 12, 11, 14, 10, 11, 12, 13],
#     'Algo_V1': [14, 15, 14, 16, 15, 14, 15, 16],
#     'Algo_V2': [10, 11, 10, 12, 11, 10, 11, 12]  # Similar to Baseline
# }

# df_results = calculate_pairwise_effect_sizes(datasets)
# print(df_results)

if __name__ == '__main__':
    main()
