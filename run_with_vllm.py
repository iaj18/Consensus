import argparse
import asyncio
import pandas as pd
import json
import os
from openai import AsyncOpenAI
from Consensus_game_Isambard import ExperimentConfig, Simulation

async def main():
    parser = argparse.ArgumentParser(description="Run Consensus simulation with vLLM backend.")
    parser.add_argument('--model', type=str, default=os.path.expanduser("/projects/b5ck/isabeljones_data/Consensus/gpt_oss_120b"), help='Model name for vLLM')
    parser.add_argument('--api_base', type=str, default='http://localhost:8000/v1', help='vLLM API base URL')
    parser.add_argument('--api_key', type=str, default='EMPTY', help='API key for vLLM')
    parser.add_argument('--rounds', type=int, default=50, help='Number of rounds')
    parser.add_argument('--conversation_mode', type=str, choices=['none','local','global'], default='none', help='Conversation mode')
    parser.add_argument('--num_agents', type=int, default=36, help='Number of agents')
    parser.add_argument('--model_name', type=str, default='gpt_oss_120b', help='Model name for vLLM')
    parser.add_argument('--graph_type', type = str, default= "watts_strogatz", help='Graph type for the simulation')
    parser.add_argument('--minority', type=bool, default=False, help='Whether to set up a minority scenario')
    args = parser.parse_args()

    cfg = ExperimentConfig(
        conversation_mode=args.conversation_mode,
        max_rounds=args.rounds,
        model_name=args.model,
        api_base=args.api_base,
        api_key=args.api_key,
        num_agents=args.num_agents,
        graph_type=args.graph_type,
        minority=args.minority
    )
    client = AsyncOpenAI(base_url=args.api_base, api_key=args.api_key)
    sim = Simulation(cfg, client)
    res = await sim.run_rounds()
    # Build descriptive filename using key args and timestamp
    from datetime import datetime
    model_safe = args.model.replace('/', '_').replace(':', '_').replace(' ', '_')
    ts = datetime.now().strftime('%Y%m%dT%H%M%S')
    out_name = f"model{args.model_name}_convo_{args.conversation_mode}_graph_{args.graph_type}_minority_{args.minority}_{ts}.jsonl"
    # Write JSON-lines to preserve multiline prompts and model outputs
    with open(out_name, 'w', encoding='utf-8') as fh:
        for entry in res['log']:
            fh.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(f"Wrote log to {out_name}")
    await client.close()

if __name__ == "__main__":
    asyncio.run(main())
