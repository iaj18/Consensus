import asyncio
import os
import json
import time
from openai import AsyncOpenAI

# Import the classes from your main simulation script

from Consensus_game_Isambard_chatgpt_adverse import ExperimentConfig, Simulation

def generate_filename(config: ExperimentConfig) -> str:
    """
    Generates a descriptive filename based on the experiment configuration.
    """
    # Grab the current timestamp to ensure unique filenames if you run multiple times
    timestamp = int(time.time())
    
    # Construct the filename using key variables
    filename = (
        f"sim_"
        f"mode-{config.conversation_mode}_"
        f"agents-{config.num_agents}_"
        f"graph-{config.graph_type}_"
        f"{timestamp}_adverse.json"
    )
    return filename

async def main():
    # 1. Adjust your configuration variables here
    config = ExperimentConfig(
        conversation_mode="local",    # Options: "none", "local", "global"
        num_agents=36,                # Lowered for a quick test, adjust as needed
        graph_type="preferential-attachment",     # Options: "erdos-renyi", "preferential-attachment", etc.
        max_rounds=50,
        minority=False,
        model_name="gpt-5.6-sol",     
        # Ensure you have set the OPENAI_API_KEY environment variable, 
        # or hardcode it here (not recommended for security):
        # api_key="sk-..." 
    )

    # 2. Initialize the OpenAI client
    client = AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.api_base if config.api_base else None 
    )

    # 3. Create and run the simulation
    print("Initializing simulation...")
    sim = Simulation(config, client)
    
    print("Running rounds...")
    results = await sim.run_rounds()
    log_data = results["log"]

    # 4. Set up the output folder and save the data
    output_folder = "ChatGPT_outputs"
    os.makedirs(output_folder, exist_ok=True)
    
    filename = generate_filename(config)
    filepath = os.path.join(output_folder, filename)

    print(f"Saving results to {filepath}...")
    
    # We use default=str to handle any objects (like tuples in edge lists) 
    # that JSON might not serialize natively.
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=4, default=str)
        
    print("Done!")

if __name__ == "__main__":
    asyncio.run(main())