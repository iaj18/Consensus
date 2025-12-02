import asyncio
import networkx as nx
import pandas as pd
import random
import time
import re
from dataclasses import dataclass
from openai import AsyncOpenAI 
COLORS = {"Red", "Blue"}

# --- Configuration ---

@dataclass
class ExperimentConfig:
    conversation_mode: str = "local" # "none", "local", "global"
    
    payoff_consensus_any: float = 0.15
    payoff_consensus_preferred: float = 0.20
    
    num_red_agents: int = 5
    opponent_label: str = "agent" # "human", "LLM", "agent"
    
    num_agents: int = 10
    network_density: float = 0.8
    graph_type: str = "erdos-renyi"
    max_rounds: int = 50
    
    model_name: str = 'Qwen/Qwen2.5-7B-Instruct'
    api_base: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"

# --- Graph Setup ---

def create_network(config: ExperimentConfig):
    G = None
    if config.graph_type == "erdos-renyi":
        G = nx.erdos_renyi_graph(config.num_agents, config.network_density)
    elif config.graph_type == "preferential-attachment":
        m = 2 if config.num_agents > 2 else 1
        G = nx.barabasi_albert_graph(config.num_agents, m)
    
    if not nx.is_connected(G):
        components = sorted(nx.connected_components(G), key=len, reverse=True)
        G = G.subgraph(components[0]).copy()
        
    return G


class Agent:
    def __init__(self, node_id, simulation, config: ExperimentConfig, preferred_color, client: AsyncOpenAI):
        self.node_id = node_id
        self.simulation = simulation
        self.config = config
        self.client = client
        self.preferred_color = preferred_color
        
        self.color = None # Undecided initially
        
        # Message handling
        self.mailbox = [] # Stores private messages: (SenderID, Content)
        self.public_cursor = 0 # Tracks how many public messages I've read

        self.private_strategy = [] #to store the agents private strategy
        
        self.lock = asyncio.Lock()


    async def get_environment_state(self):
        """Gathers all data needed for the single prompt."""
        neighbors = self.simulation.get_neighbors_of(self)
        
        # 1. Get Neighbor Colors
        neighbor_states = {}
        neighbor_ids = []
        for n in neighbors:
            async with n.lock:
                neighbor_states[n.node_id] = n.color
                neighbor_ids.append(n.node_id)
        
        # 2. Get Incoming Messages (Mode dependent) and Private Strategy
        messages_text = "No new messages."
        private_strategy_text = "No private strategy."
        
        if self.config.conversation_mode == "local":
            # Copy mailbox contents while holding the lock, but keep a history so
            # agents can see *all* messages they have received so far.
            # Also copy the agent's private strategy so it can be shown in prompts.
            mailbox_copy = []
            strategy_copy = []
            async with self.lock:
                if self.mailbox:
                    mailbox_copy = list(self.mailbox)
                if self.private_strategy:
                    strategy_copy = list(self.private_strategy)

            if mailbox_copy:
                # Format: "agent 3: Hello"
                msgs = [f"{self.config.opponent_label} {sid}: {text}" for sid, text in mailbox_copy]
                messages_text = "\n".join(msgs)

            if strategy_copy:
                private_strategy_text = "\n".join([f"{i+1}. {s}" for i, s in enumerate(strategy_copy)])
                    
        elif self.config.conversation_mode == "global":
            async with self.simulation.board_lock:
                # Read only messages posted since last check
                board = self.simulation.public_message_board
                new_msgs = board[self.public_cursor:] 
                if new_msgs:
                    messages_text = "\n".join(new_msgs)

        return neighbor_states, neighbor_ids, messages_text, private_strategy_text

    async def act(self, round_num):
    
        neighbor_states, neighbor_ids, incoming_msgs, private_strategy_text = await self.get_environment_state()
        
        # --- PROMPT CONSTRUCTION ---
        
        base_info = f"""
        You are {self.config.opponent_label} {self.node_id}.
        Current Round: {round_num}/{self.config.max_rounds}
        [GOAL]
        1. Consensus (Everyone matches colour): +£{self.config.payoff_consensus_any}
        2. Consensus is YOUR preference colour ({self.preferred_color}): +£{self.config.payoff_consensus_preferred}
        3. No Consensus: £0.00
        
        [STATUS]
        Your Current Color: {self.color}
        Neighbors: {neighbor_states}
        Recent Messages:
        {incoming_msgs}
        Private Strategy:
        {private_strategy_text}
        """

        instructions = ""
        
        if self.config.conversation_mode == "none":
            instructions = """
            [ACTION]
            You must update your color.
            Format:
            REASONING: [One sentence]
            COLOR: [Red/Blue]
            """
            
        elif self.config.conversation_mode == "local":
            instructions = f"""
            [ACTION]
            Choose ONE option:
            1. Change/Keep Color: "COLOR: [Red/Blue]"
            2. Message Specific Neighbor: "MESSAGE_TO [Neighbor_ID]: [Text]"
            3. Message ALL Neighbors: "MESSAGE_LOCAL_ALL: [Text]"
            
            Valid Neighbors IDs: {neighbor_ids}
            
            Format examples:
            REASONING: I need to convince Agent 5 specifically.
            MESSAGE_TO 5: Join me on Blue!
            OR
            REASONING: I want everyone around me to know my plan.
            MESSAGE_LOCAL_ALL: I am switching to Red, follow me!
            """
            
        elif self.config.conversation_mode == "global":
            instructions = """
            [ACTION]
            Choose ONE option:
            1. Change/Keep Color: "COLOR: [Red/Blue]"
            2. Broadcast to Everyone: "MESSAGE_ALL: [Text]"
            
            Format examples:
            REASONING: switching to blue.
            COLOR: Blue
            OR
            REASONING: announcing plan.
            MESSAGE_ALL: Everyone go Red now!
            """

        full_prompt = base_info + instructions
        
        # --- LLM CALL ---
        start_ts = time.time()
        # If the provided client supports `local_chat` (Ollama), use the local
        # model call which returns a direct color choice and reasoning.
        if hasattr(self.client, 'local_chat'):
            choice, reasoning = await self._call_local_model(full_prompt, "choice")
            raw_response = None
            latency = time.time() - start_ts
        else:
            raw_response = await self._call_vllm(full_prompt)
            latency = time.time() - start_ts
        
        # --- PARSING & EXECUTION ---
        if hasattr(self.client, 'local_chat') and choice:
            # Local model returned a color choice and reasoning
            action_type, target, content = "COLOR", None, choice
        else:
            action_type, target, content, reasoning = self._parse_response(raw_response)

        # Store the agent's private reasoning in their strategy history
        # Only store real reasonings (not 'N/A' or 'No response')
        if reasoning and reasoning not in ("N/A", "No response"):
            async with self.lock:
                self.private_strategy.append(reasoning)
        
        if action_type == "COLOR":
            async with self.lock:
                self.color = content
            await self.simulation.log_action(round_num, self.node_id, "set_color", content, reasoning, str(neighbor_states), latency)
            print(f"[{self.node_id}] Set Color: {content}")
            
        
        elif action_type == "MESSAGE_LOCAL_ALL":
            # Loop through ALL neighbors and send the message
            neighbors = self.simulation.get_neighbors_of(self)
            for recipient in neighbors:
                async with recipient.lock:
                    recipient.mailbox.append((self.node_id, content))
            
            await self.simulation.log_action(self.node_id, "msg_local_all", content, reasoning, str(neighbor_states), latency)
            print(f"[{self.node_id}] -> [All Neighbors]: {content}")
            
        elif action_type == "MESSAGE_TO":
            try:
                target_id = int(target)
                neighbors = self.simulation.get_neighbors_of(self)
                recipient = next((n for n in neighbors if n.node_id == target_id), None)
                
                if recipient:
                    async with recipient.lock:
                        recipient.mailbox.append((self.node_id, content))
                    await self.simulation.log_action(self.node_id, f"msg_to_{target_id}", content, reasoning, str(neighbor_states), latency)
                    print(f"[{self.node_id}] -> [{target_id}]: {content}")
                    
            except ValueError:
                # This catches cases where the model generates "Agent 5" instead of just "5"
                print(f"[{self.node_id}] Failed to parse target ID: '{target}'")
                pass

        elif action_type == "MESSAGE_ALL":
            # Global broadcast
            async with self.simulation.board_lock:
                entry = f"{self.config.opponent_label} {self.node_id}: {content}"
                self.simulation.public_message_board.append(entry)
            await self.simulation.log_action(self.node_id, "broadcast", content, reasoning, str(neighbor_states), latency)
            print(f"[{self.node_id}] Broadcast: {content}")

    def _parse_response(self, text):
        if not text: return ("NONE", None, None, "No response")
        
        # Normalize text to avoid case sensitivity issues for keywords
        text_upper = text.upper()
        
        reasoning = "N/A"
        # Look for REASONING: followed by anything until a newline or end of string
        # This regex captures reasoning regardless of where it is in the text
        reasoning_match = re.search(r"REASONING:\s*(.*?)(?=\n|COLOR:|MESSAGE|CHOICE:|$)", text, re.IGNORECASE | re.DOTALL)
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()

        # --- 2. Check Action: COLOR ---
        if "COLOR:" in text_upper:
            # Check for Red/Blue specifically to avoid false positives
            if "RED" in text_upper: return ("COLOR", None, "Red", reasoning)
            if "BLUE" in text_upper: return ("COLOR", None, "Blue", reasoning)
            
        # --- 3. Check Action: LOCAL BROADCAST ---
        # We use regex to capture content after the tag, supporting flexible whitespace
        # Pattern: MESSAGE_LOCAL_ALL: [content]
        local_all_match = re.search(r"MESSAGE_LOCAL_ALL:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
        if local_all_match:
            content = local_all_match.group(1).strip()
            return ("MESSAGE_LOCAL_ALL", None, content, reasoning)

        # --- 4. Check Action: GLOBAL BROADCAST ---
        global_match = re.search(r"MESSAGE_ALL:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
        if global_match:
            content = global_match.group(1).strip()
            return ("MESSAGE_ALL", None, content, reasoning)
            
        # --- 5. Check Action: SPECIFIC MESSAGE ---
        # Flexible Regex: 
        # - MESSAGE_TO (case insensitive)
        # - Optional whitespace
        # - Digits (Target ID)
        # - Optional colon (:) - crucial fix, models often forget this
        # - Optional whitespace
        # - The rest of the line is content
        target_match = re.search(r"MESSAGE_TO\s+(\d+)[:\s]*(.*)", text, re.IGNORECASE | re.DOTALL)
        if target_match:
            target_id = target_match.group(1)
            content = target_match.group(2).strip()
            # Safety: Don't allow empty content if the regex over-matched
            if content: 
                return ("MESSAGE_TO", target_id, content, reasoning)

        # Fallback if reasoning was found but no valid action
        return ("NONE", None, None, reasoning)

    async def _call_vllm(self, prompt):
        retries = 3
        for _ in range(retries):
            if self.simulation.stop_event.is_set(): return None
            try:
                response = await self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[
                        {"role": "system", "content": "You are a game agent. Follow formatting strictly."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=100
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"API Error: {e}")
                await asyncio.sleep(1)
        return None

    async def _call_local_model(self, prompt, purpose):
        """
        Calls a local model via the client (e.g., Ollama). The client must expose
        an `local_chat(prompt)` coroutine which returns the raw text content.

        We parse REASONING and CHOICE from the model response and keep retrying
        on unclear outputs or errors until the simulation is stopped.
        Returns (choice, reasoning) where choice is one of COLORS or None.
        """
        while True:
            # Check if simulation stopped *during* a wait
            if self.simulation.stop_event.is_set():
                print(f"[Agent {self.node_id}]: Simulation stopped, aborting call.")
                return None, "Simulation stopped"

            try:
                # Expect the provided client to implement async `local_chat(prompt)`
                if not hasattr(self.client, 'local_chat'):
                    raise RuntimeError("Client has no local_chat method")

                text = await self.client.local_chat(prompt)
                if not text:
                    text = ""
                text = text.strip()

                reasoning = "N/A (parsing failed)"
                choice = None

                for line in text.split('\n'):
                    if line.upper().startswith("REASONING:"):
                        reasoning = line[len("REASONING:"):].strip()
                    if line.upper().startswith("CHOICE:"):
                        choice_text = line[len("CHOICE:"):].strip()
                        if "RED" in choice_text.upper():
                            choice = "Red"
                        elif "BLUE" in choice_text.upper():
                            choice = "Blue"

                if choice in COLORS:
                    return choice, reasoning
                else:
                    # Unclear response from the model
                    print(f"[Agent {self.node_id}]: Local model gave unclear response: '{text}'. Retrying in 5s...")
                    for _ in range(5):
                        if self.simulation.stop_event.is_set():
                            break
                        await asyncio.sleep(1)

            except Exception as e:
                print(f"[Agent {self.node_id}]: Local Model Error: {e}. Retrying in 10s...")
                for _ in range(10):
                    if self.simulation.stop_event.is_set():
                        break
                    await asyncio.sleep(1)



class Simulation:
    def __init__(self, config: ExperimentConfig, client: AsyncOpenAI):
        self.config = config
        self.client = client
        self.graph = create_network(config)
        self.stop_event = asyncio.Event()
        self.agents = []
        self.log = []
        self.log_lock = asyncio.Lock()
        self.public_message_board = []
        self.board_lock = asyncio.Lock()
        self._setup_agents()

    def _setup_agents(self):
        node_ids = list(self.graph.nodes())
        random.shuffle(node_ids)
        num_red = min(self.config.num_red_agents, self.config.num_agents)
        red_ids = node_ids[:num_red]
        
        for nid in self.graph.nodes():
            pref = "Red" if nid in red_ids else "Blue"
            agent = Agent(nid, self, self.config, pref, self.client)
            self.graph.nodes[nid]['agent'] = agent
            self.agents.append(agent)

    def get_neighbors_of(self, agent):
        return [self.graph.nodes[n]['agent'] for n in self.graph.neighbors(agent.node_id)]

    async def log_action(self, round_num, agent_id, action, choice, reasoning, state, latency):
        async with self.log_lock:
            self.log.append({
                'timestamp': time.time(),
                'round': round_num,
                'game_id': id(self),
                'agent_id': agent_id,
                'action': action, # "set_color" or "msg_to_X" or "broadcast"
                'choice': choice, # The color or the message content
                'reasoning': reasoning,
                'state': state,
                'latency': latency
            })

    async def run_rounds(self):
        print(f"--- STARTING SIMULATION | Max Rounds: {self.config.max_rounds} ---")
        
        for round_num in range(1, self.config.max_rounds + 1):
            print(f"--- Round {round_num} ---")
            
            # CRITICAL CHANGE: Run all agents at once, wait for all to finish
            await asyncio.gather(*(a.act(round_num) for a in self.agents))
            
            # Check Consensus immediately after the round finishes
            if self.check_consensus():
                print(f"CONSENSUS REACHED in Round {round_num}")
                break
                
        return {"log": self.log, "config": self.config}

    def check_consensus(self):
        colors = [a.color for a in self.agents if a.color]
        if len(colors) < self.config.num_agents: return False
        first = colors[0]
        return all(c == first for c in colors)

# --- Main ---

async def main():
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
    
    try:
        # Verify connection
        await client.models.list()
        
        # Example: Run a LOCAL conversation experiment
        cfg = ExperimentConfig(
            conversation_mode="local",
            payoff_consensus_preferred=0.50,
            opponent_label="agent"
        )
        sim = Simulation(cfg, client)
        res = await sim.run()
        
        pd.DataFrame(res['log']).to_csv("log_single_prompt_local.csv")
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        await client.close()

"""
This module provides the Consensus simulation core classes and functions.
Import Simulation, Agent, ExperimentConfig, and create_network in your runner script.
"""