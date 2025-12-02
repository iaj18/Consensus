import argparse
import asyncio
import pandas as pd
from openai import AsyncOpenAI
from Consensus_game_Isambard import ExperimentConfig, Simulation

async def main():
    parser = argparse.ArgumentParser(description="Run Consensus simulation with vLLM backend.")
    parser.add_argument('--model', type=str, default='Qwen/Qwen2.5-7B-Instruct', help='Model name for vLLM')
    parser.add_argument('--api_base', type=str, default='http://localhost:8000/v1', help='vLLM API base URL')
    parser.add_argument('--api_key', type=str, default='EMPTY', help='API key for vLLM')
    parser.add_argument('--rounds', type=int, default=50, help='Number of rounds')
    parser.add_argument('--conversation_mode', type=str, choices=['none','local','global'], default='local', help='Conversation mode')
    args = parser.parse_args()

    cfg = ExperimentConfig(
        conversation_mode=args.conversation_mode,
        max_rounds=args.rounds,
        model_name=args.model,
        api_base=args.api_base,
        api_key=args.api_key
    )
    client = AsyncOpenAI(base_url=args.api_base, api_key=args.api_key)
    sim = Simulation(cfg, client)
    res = await sim.run_rounds()
    pd.DataFrame(res['log']).to_csv('log_vllm.csv')
    await client.close()

if __name__ == "__main__":
    asyncio.run(main())
