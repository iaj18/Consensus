import argparse
import asyncio
import pandas as pd
import json
import os
from openai import AsyncOpenAI
from Consensus_game_Isambard import ExperimentConfig, Simulation

async def main():
    parser = argparse.ArgumentParser(description="Run Consensus simulation with vLLM backend.")
    parser.add_argument('--model', type=str, default=os.path.expanduser("/projects/b5ck/isabeljones_data/Consensus/Mistral_Large_Instruct_2407"), help='Model name for vLLM')
    parser.add_argument('--api_base', type=str, default='http://localhost:8000/v1', help='vLLM API base URL')
    parser.add_argument('--api_key', type=str, default='EMPTY', help='API key for vLLM')
    parser.add_argument('--rounds', type=int, default=50, help='Number of rounds')
    parser.add_argument('--conversation_mode', type=str, choices=['none','local','global'], default='none', help='Conversation mode')
    parser.add_argument('--num_agents', type=int, default=36, help='Number of agents')
    parser.add_argument('--model_name', type=str, default='Mistral_Large_Instruct_2407', help='Model name for vLLM')
    parser.add_argument('--graph_type', type = str, default= "preferential-attachment"),
    parser.add_argument('--opponent_label', type=str, default='LLMs', help='Label for opponents in the game (e.g. "LLMs", "agents", "humans")')
    args = parser.parse_args()

    cfg = ExperimentConfig(
        conversation_mode=args.conversation_mode,
        max_rounds=args.rounds,
        model_name=args.model,
        api_base=args.api_base,
        api_key=args.api_key,
        num_agents=args.num_agents,
        graph_type=args.graph_type,
        opponent_label="LLMs",
    )
    client = AsyncOpenAI(base_url=args.api_base, api_key=args.api_key)
    
    output_dir = "iterations"
    os.makedirs(output_dir, exist_ok=True)

    results = []

    for i in range(1, 31):
        sim = Simulation(cfg, client)
        res = await sim.run_rounds()
        # Build descriptive filename using key args and timestamp
        from datetime import datetime
        model_safe = args.model.replace('/', '_').replace(':', '_').replace(' ', '_')
        ts = datetime.now().strftime('%Y%m%dT%H%M%S')
        out_name = os.path.join(output_dir, f"model{args.model_name}_convo_{args.conversation_mode}_graph_{args.graph_type}_{ts}_{i}.jsonl")
        # Write JSON-lines to preserve multiline prompts and model outputs
        with open(out_name, 'w', encoding='utf-8') as fh:
            for entry in res['log']:
                fh.write(json.dumps(entry, ensure_ascii=False) + '\n')
        print(f"Wrote log to {out_name}")

        results.append({
            "iteration": i,
            "consensus_reached": sim.check_consensus()
        })

    df = pd.DataFrame(results)
    summary_path = os.path.join(output_dir, "consensus_summary.csv")
    df.to_csv(summary_path, index=False)
    print(f"Wrote summary to {summary_path}")

    await client.close()

if __name__ == "__main__":
    asyncio.run(main())
