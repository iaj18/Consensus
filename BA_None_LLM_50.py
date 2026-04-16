import argparse
import asyncio
from asyncio.log import logger
from datetime import datetime
import pandas as pd
import json
import os
from openai import AsyncOpenAI
from Consensus_game_Isambard import ExperimentConfig, Simulation

model_name = "Mistral_Large_Instruct_2407"  

async def main():
    parser = argparse.ArgumentParser(description="Run Consensus simulation with vLLM backend.")
    parser.add_argument('--model', type=str, default=os.path.expanduser(f"/projects/b5ck/isabeljones_data/Consensus/{model_name}"), help='Model name for vLLM')
    parser.add_argument('--api_base', type=str, default='http://localhost:8000/v1', help='vLLM API base URL')
    parser.add_argument('--api_key', type=str, default='EMPTY', help='API key for vLLM')
    parser.add_argument('--rounds', type=int, default=50, help='Number of rounds')
    parser.add_argument('--conversation_mode', type=str, choices=['none','local','global'], default='none', help='Conversation mode')
    parser.add_argument('--num_agents', type=int, default=36, help='Number of agents')
    parser.add_argument('--model_name', type=str, default=model_name, help='Model name for vLLM')
    parser.add_argument('--graph_type', type = str, default= "preferential-attachment"),
    parser.add_argument('--opponent_label', type=str, default='LLM', help='Label for opponents in the game (e.g. "LLMs", "agents", "humans")')
    args = parser.parse_args()

    cfg = ExperimentConfig(
        conversation_mode=args.conversation_mode,
        max_rounds=args.rounds,
        model_name=args.model,
        api_base=args.api_base,
        api_key=args.api_key,
        num_agents=args.num_agents,
        graph_type=args.graph_type,
        opponent_label=args.opponent_label,
    )
    client = AsyncOpenAI(base_url=args.api_base, api_key=args.api_key)
    output_dir = f"Experiment_Results_{model_name}"
    os.makedirs(output_dir, exist_ok=True)

    results = []
    total_experiments = 30
    current_run = 1

    while current_run <= total_experiments:
        print(f"\n--- Starting Experiment Run {current_run}/{total_experiments} ---")
        try:
            sim = Simulation(cfg, client)
            res = await sim.run_rounds()
            
            ts = datetime.now().strftime('%Y%m%dT%H%M%S')
            out_name = os.path.join(output_dir, f"model{args.model_name}_convo_{args.conversation_mode}_graph_{args.graph_type}_label_{args.opponent_label}_{ts}_{current_run}.jsonl")
            
            with open(out_name, 'w', encoding='utf-8') as fh:
                for entry in res['log']:
                    fh.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
            print(f"Successfully wrote log to {out_name}")

            results.append({
                "Experiment_Run": current_run,
                "status": "success",
                "consensus_reached": sim.check_consensus()
            })

            # Success! Increment the counter to move to the next experiment
            current_run += 1

        except Exception as e:
            logger.error(f"Error in experiment {current_run}: {str(e)}")
            print(f"Retrying experiment {current_run} due to error...")
            
            # Optional: Add a brief delay before retrying to let the API/Resource recover
            await asyncio.sleep(5) 
            
            # Note: We do NOT increment current_run here, so the 'while' loop repeats this 'i'

    # Save summary
    df = pd.DataFrame(results)
    summary_path = os.path.join(output_dir, "consensus_summary_BA_None_LLM_50.csv")
    df.to_csv(summary_path, index=False)
    print(f"\nSimulation complete. Summary saved to {summary_path}")

    await client.close()

if __name__ == "__main__":

    asyncio.run(main())