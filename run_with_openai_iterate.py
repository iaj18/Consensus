import asyncio
import os
import json
import time
from openai import AsyncOpenAI

# Import the classes from your main simulation script
# Ensure your original script is saved as 'simulation.py'
from Consensus_game_Isambard_chatgpt import ExperimentConfig, Simulation

def generate_filename(config: ExperimentConfig) -> str:
    """
    Generates a descriptive filename based on the experiment configuration.
    """
    timestamp = int(time.time())
    
    filename = (
        f"sim_"
        f"mode-{config.conversation_mode}_"
        f"agents-{config.num_agents}_"
        f"graph-{config.graph_type}_"
        f"{timestamp}.json"
    )
    return filename

def count_existing_files(output_folder: str, mode: str, graph: str, agents: int) -> int:
    """
    Counts how many simulation files matching the specific mode, graph type,
    and agent count already exist in the output folder.
    """
    if not os.path.exists(output_folder):
        return 0
    
    count = 0
    prefix = f"sim_mode-{mode}_agents-{agents}_graph-{graph}_"
    
    for filename in os.listdir(output_folder):
        if filename.startswith(prefix) and filename.endswith(".json"):
            count += 1
            
    return count

async def main():
    # Define parameters for the grid of experiments
    conversation_modes = ["none", "local"]
    graph_types = ["connected_caveman", "preferential-attachment", "watts_strogatz"]
    target_iterations = 30
    num_agents = 36
    output_folder = "ChatGPT_outputs"
    os.makedirs(output_folder, exist_ok=True)

    # 1. Initialize the OpenAI client once
    # Pulling default values from a dummy config for client setup
    dummy_config = ExperimentConfig(num_agents=num_agents)
    client = AsyncOpenAI(
        api_key=dummy_config.api_key,
        base_url=dummy_config.api_base if dummy_config.api_base else None 
    )

    # Loop through all 6 combinations (2 modes x 3 graphs)
    for mode in conversation_modes:
        for graph in graph_types:
            # Check how many runs already exist for this combination
            existing_count = count_existing_files(output_folder, mode, graph, num_agents)
            remaining_runs = max(0, target_iterations - existing_count)
            
            print(f"\n--- Configuration: mode={mode}, graph={graph} ---")
            print(f"Found {existing_count} existing files. Running {remaining_runs} more iterations to reach {target_iterations}.")

            if remaining_runs == 0:
                continue

            for i in range(remaining_runs):
                print(f"-> Starting iteration {existing_count + i + 1} of {target_iterations} for ({mode}, {graph})")
                
                # Configure the specific experiment
                config = ExperimentConfig(
                    conversation_mode=mode,
                    num_agents=num_agents,
                    graph_type=graph,
                    max_rounds=50,
                    minority=False,
                    model_name="gpt-5.6-sol"
                )

                # Create and run the simulation
                sim = Simulation(config, client)
                results = await sim.run_rounds()
                log_data = results["log"]

                # Generate unique filename and save
                filename = generate_filename(config)
                filepath = os.path.join(output_folder, filename)

                print(f"Saving results to {filepath}...")
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(log_data, f, indent=4, default=str)

    print("\nAll requested simulation batches completed successfully!")

if __name__ == "__main__":
    asyncio.run(main())