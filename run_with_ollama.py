import argparse
import asyncio
import pandas as pd
import json
from Consensus_game_Isambard import ExperimentConfig, Simulation
from ollama import chat as ollama_chat

# Placeholder for Ollama client
class OllamaAsyncClient:
    def __init__(self, base_url, api_key, model='gemma3:latest'):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model

    async def local_chat(self, prompt):
        # Ollama client exposes a synchronous `chat()`; wrap it in a thread
        def call():
            response = ollama_chat(
                model=self.model,
                messages=[
                    {'role': 'system', 'content': 'You are an agent in a game. Follow formatting precisely.'},
                    {'role': 'user', 'content': prompt}
                ]
            )
            try:
                return response.message.content
            except AttributeError:
                pass

            # `ollama.chat` returns a dict like {'message': {'content': ...}}
            if isinstance(response, dict) and 'message' in response and 'content' in response['message']:
                return response['message']['content']
            # Fallback: try string conversion
            return str(response)

        return await asyncio.to_thread(call)

    async def close(self):
        # No-op for local client, implemented for API parity
        return

async def main():
    parser = argparse.ArgumentParser(description="Run Consensus simulation with Ollama backend.")
    parser.add_argument('--model', type=str, default='gemma3:latest', help='Model name for Ollama')
    parser.add_argument('--api_base', type=str, default='http://localhost:11434', help='Ollama API base URL')
    parser.add_argument('--api_key', type=str, default='', help='API key for Ollama (if needed)')
    parser.add_argument('--rounds', type=int, default=50, help='Number of rounds')
    parser.add_argument('--conversation_mode', type=str, choices=['none','local','global'], default='local', help='Conversation mode')
    parser.add_argument('--num_agents', type=int, default=36, help='Number of agents')
    args = parser.parse_args()

    cfg = ExperimentConfig(
        conversation_mode=args.conversation_mode,
        max_rounds=args.rounds,
        model_name=args.model,
        api_base=args.api_base,
        api_key=args.api_key
    )
    client = OllamaAsyncClient(base_url=args.api_base, api_key=args.api_key, model=args.model)
    sim = Simulation(cfg, client)
    res = await sim.run_rounds()
    # Build descriptive filename using key args and timestamp
    from datetime import datetime
    model_safe = args.model.replace('/', '_').replace(':', '_').replace(' ', '_')
    ts = datetime.now().strftime('%Y%m%dT%H%M%S')
    out_name = f"log_rounds{args.rounds}_mode{args.conversation_mode}_model{model_safe}_{ts}.jsonl"
    # Write JSON-lines to preserve multiline prompts and model outputs
    with open(out_name, 'w', encoding='utf-8') as fh:
        for entry in res['log']:
            fh.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(f"Wrote log to {out_name}")
    await client.close()

if __name__ == "__main__":
    asyncio.run(main())
