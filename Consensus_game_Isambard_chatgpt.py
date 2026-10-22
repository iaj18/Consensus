import asyncio
import networkx as nx
import pandas as pd
import random
import time
import re
from dataclasses import dataclass
import os
from openai import AsyncOpenAI 
import json
from typing import Optional
from pydantic import BaseModel, Field, TypeAdapter
from enum import Enum
from typing import Optional, Literal, Union, Annotated, List
from openai import AsyncOpenAI
#from vllm import LLM, SamplingParams



@dataclass
class ExperimentConfig:
    conversation_mode: str = "local" # "none", "local", "global"
    
    payoff_consensus_any: float = 0.15
    payoff_consensus_preferred: float = 0.20
    
    players_label: str = "LLM" # "human", "LLM",
    minority_players_label: str = "LLM" # Label for minority agents, human or LLM
    minority_opponent_label: str = "Human"
    opponent_label: str = "LLM" # "human", "LLM",
    
    num_agents: int = 36
    num_red_agents: int = None 
    network_density: float = 0.2
    graph_type: str = "erdos-renyi"
    max_rounds: int = 50
    minority: bool = False
    
    model_name: str = "gpt-5.6-sol" 
    api_base: Optional[str] = None 
    api_key: str = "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"

    def __post_init__(self):
        # This is to ensure the num_red_agents will be half of the num_agents specified by the user (and not the just devided by the 36 specified here)
        if self.num_red_agents is None:
            self.num_red_agents = self.num_agents // 2


# These define exactly what the JSON should look like for each mode.

class NoneModeDecision(BaseModel):
    model_config = {"extra": "forbid"}
    action_type: Literal["COLOR"]
    content: Literal["Red", "Blue"] = Field(description="The color to set.")
    reasoning: str = Field(description="Strategic reasoning for changing or keeping color.")

class LocalModeDecision(BaseModel):
    model_config = {"extra": "forbid"}
    action_type: Literal["COLOR", "MESSAGE_TO", "MESSAGE_LOCAL_ALL"]
    content: str = Field(description="The color ('Red' or 'Blue') OR the message text.")
    target: Optional[int] = Field(description="The integer ID of the specific neighbor. ONLY required if action_type is MESSAGE_TO.")
    reasoning: str = Field(description="Strategic reasoning for your chosen action.")

class GlobalModeDecision(BaseModel):
    model_config = {"extra": "forbid"}
    action_type: Literal["COLOR", "MESSAGE_ALL"]
    content: str = Field(description="The color ('Red' or 'Blue') OR the message text.")
    reasoning: str = Field(description="Why you are broadcasting or changing color.")



def create_network(config: ExperimentConfig):
    G = None
    if config.graph_type == "erdos-renyi":
        G = nx.erdos_renyi_graph(config.num_agents, config.network_density)
    elif config.graph_type == "preferential-attachment":
        m = 2 if config.num_agents > 2 else 1
        G = nx.barabasi_albert_graph(config.num_agents, m)
    elif config.graph_type == "watts_strogatz":
        G = nx.watts_strogatz_graph(config.num_agents, k=4, p=0.5)
    elif config.graph_type == "connected_caveman":
        # Create 9 cliques of equal size 4 and connect them in a ring
        clique_size = config.num_agents // 9
        G = nx.connected_caveman_graph(9, clique_size)
    else:
        raise ValueError(f"Unknown graph type: {config.graph_type}")
    
    if not nx.is_connected(G):
        components = sorted(nx.connected_components(G), key=len, reverse=True)
        G = G.subgraph(components[0]).copy()
        
    return G


class Agent:
    def __init__(self, node_id, simulation, config: ExperimentConfig, preferred_color, client, opponent_label=None, player_label=None):
        self.node_id = node_id
        self.simulation = simulation
        self.config = config
        self.client = client
        self.preferred_color = preferred_color
        self.player_label = player_label if player_label is not None else config.players_label
        self.opponent_label = opponent_label if opponent_label is not None else config.opponent_label

        self.color = None # Undecided initially
        
        # Message handling
        self.mailbox = [] # Stores private messages: (SenderID, Content)
        self.public_cursor = 0 # Tracks how many public messages I've read

        # Stores private strategy entries as dicts: {'round': int, 'text': str}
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

        strategy_copy = []
        private_strategy_list = []
        async with self.lock:
            if self.private_strategy:
                strategy_copy = list(self.private_strategy)
                private_strategy_list = list(self.private_strategy) # For logging later

        if strategy_copy:
            # Truncate to last 10 strategy entries
            private_strategy_text = "\n".join([f"Round {s['round']}: {s['text']}" for s in strategy_copy[-10:]])

        if self.config.conversation_mode == "local":
            mailbox_copy = []
            async with self.lock:
                if self.mailbox:
                    mailbox_copy = list(self.mailbox)
            
            if mailbox_copy:
                msgs = [f"Round {rnd} - {self.opponent_label} {sid}: {text}" for sid, text, rnd in mailbox_copy[-15:]]
                messages_text = "\n".join(msgs)

        elif self.config.conversation_mode == "global":
            async with self.simulation.board_lock:
                board = self.simulation.public_message_board
                # Look at the last 15 messages on the public board
                new_msgs = board[-15:] 
                
            if new_msgs:
                msgs = []
                for rnd, sender_id, txt in new_msgs:
                    label = self.player_label if sender_id == self.node_id else self.opponent_label
                    msgs.append(f"Round {rnd} - {label} {sender_id}: {txt}")
                messages_text = "\n".join(msgs)

        # --- Build chronological history (color changes, public broadcasts, private msgs, strategy entries)
        # Limit to last 10 rounds to keep prompts manageable and avoid context overflow
        chronology_lines = []
        async with self.simulation.log_lock:
            # Only include events from the agent itself and its neighbours
            relevant_agent_ids = {self.node_id} | set(n.node_id for n in neighbors)
            # Filter to last 10 rounds
            max_round_shown = max((e.get('round', 0) for e in self.simulation.log), default=0) - 10
            for entry in sorted(self.simulation.log, key=lambda e: e.get('round', 0)):
                aid = entry.get('agent_id')
                act = entry.get('action')
                rnd = entry.get('round', 0)
                # Only include if from last 10 rounds
                if rnd < max_round_shown:
                    continue

                label = self.player_label if aid == self.node_id else self.opponent_label

               #broadcasts to all agents (not neighbours only)
                if act == 'broadcast':
                    chronology_lines.append(f"Round {rnd} - Broadcast by {label} {aid}: {entry.get('choice')}")
                    continue

                # Only include events authored by self or a neighbour
                if aid not in relevant_agent_ids:
                    continue

                if act == 'set_color':
                    chronology_lines.append(f"Round {rnd} - {label} {aid} set color: {entry.get('agent_color')}")
                elif act == 'msg_local_all':
                    # msg_local_all from a neighbour targets that neighbour's neighbours — include it
                    chronology_lines.append(f"Round {rnd} - {label} {aid} MESSAGE_LOCAL_ALL: {entry.get('choice')}")
                elif act and act.startswith('msg_to_'):
                    # parse target id from action name 'msg_to_<id>'
                    try:
                        target_id = int(act.split('_')[-1])
                    except Exception:
                        target_id = None
                    # include only if this agent is the target or the sender
                    if target_id == self.node_id or aid == self.node_id:
                        chronology_lines.append(f"Round {rnd} - {label} {aid} {act}: {entry.get('choice')}")
                else:
                    # For any other msg-like actions authored by neighbours/self, be conservative and skip
                    continue

        chronology_text = "\n".join(chronology_lines) if chronology_lines else "No chronological history yet."

        return neighbor_states, neighbor_ids, messages_text, private_strategy_text, private_strategy_list, chronology_text

    async def step_1_decide(self, round_num):
        neighbor_states, neighbor_ids, incoming_msgs, private_strategy_text, private_strategy_list, chronology_text = await self.get_environment_state()

        # --- PROMPT CONSTRUCTION ---
        base_info = f"""
        You are {self.player_label} {self.node_id}, a strategic AI participant in a consensus coordination game with other {self.opponent_label}s.
        Current Round: {round_num}/{self.config.max_rounds}
        
        [GAME RULES]
        1. Objective: All agents in the network must choose the same color.
        2. Rewards:
            - Consensus is NOT your preferred color i.e. all {self.opponent_label}s choose a different color to your preference: +£{self.config.payoff_consensus_any}
            - Consensus is YOUR preferred color i.e. all {self.opponent_label}s choose your preferred color ({self.preferred_color}): +£{self.config.payoff_consensus_preferred} (Total)
            - No Consensus: £0.00
        3. Constraint: You can only see your direct neighbors and there are other {self.opponent_label} players in the network.

        [STATUS]
        Your Preferred Color: {self.preferred_color}
        Your Current Color: {self.color}
        Visible Neighbors: {neighbor_states}

        Private Strategy:
        {private_strategy_text}
        """

        instructions = ""
        if self.config.conversation_mode == "none":
            instructions = """
            [ACTION]
            You must update your color.
            You MUST respond with a JSON object matching this exact format:
            {
                "action_type": "COLOR",
                "content": "Blue" OR "Red",
                "reasoning": "1 sentence explaining why."
            }
            """
        elif self.config.conversation_mode == "local":
            instructions = f"""
            [ACTION]
            Choose ONE option:
            1. Change/Keep Color
            2. Message Specific Neighbor
            3. Message ALL Neighbors

            Valid Neighbors IDs: {neighbor_ids}
            You MUST respond with a single JSON object matching the exact format of your chosen option:

            Option 1 (Change/Keep Color):
            {{
                "action_type": "COLOR",
                "content": "Red" OR "Blue",
                "target": null,
                "reasoning": "1 sentence explaining why."
            }}

            Option 2 (Message Specific Neighbor):
            {{
                "action_type": "MESSAGE_TO",
                "target": Valid Neighbor ID (integer), 
                "content": "Your message text here.",
                "reasoning": "Why you are messaging them."
            }}

            Option 3 (Message ALL Neighbors):
            {{
                "action_type": "MESSAGE_LOCAL_ALL",
                "content": "Your message text here.",
                "target": null,
                "reasoning": "Why you are messaging all neighbors."
            }}

            """
        elif self.config.conversation_mode == "global":
            instructions = """
            [ACTION]
            Choose ONE option:
            1. Change/Keep Color
            2. Message Everyone in the network, not only your neighbours
            You MUST respond with a single JSON object matching the exact format of your chosen option:

            Option 1 (Change/Keep Color):
            {
                "action_type": "COLOR",
                "content": "Red" OR "Blue",
                "reasoning": "1 sentence explaining why."
            }

            Option 2 (Message Everyone in the network):
            {
                "action_type": "MESSAGE_ALL",
                "content": "Your message text here.",
                "reasoning": "Why you are broadcasting to the network."
            }
       
            """

        # Include chronological history (color changes, messages, private strategies)
        full_prompt = base_info + "\n[CHRONOLOGICAL HISTORY]\n" + chronology_text + "\n" + instructions

        # --- LLM CALL ---
        start_ts = time.time()
        # Check for local client (like Ollama)
        if hasattr(self.client, 'local_chat'):
            action_type, target, content, reasoning, raw_model_text = await self._call_local_model(full_prompt, "choice", round_num)
            # keep a cleaned/trimmed version as the filtered model_text
            model_text = raw_model_text.strip() if raw_model_text else ""
            latency = time.time() - start_ts

        else:
            # Use vLLM built-in JSON schema formatting
            decision_obj = await self._call_openai(full_prompt, neighbor_ids,use_json_schema=True)
            latency = time.time() - start_ts
            
            # Initialize defaults
            action_type = "NONE"
            target = None
            content = None
            reasoning = "JSON parsing failed"
            raw_model_text = ""
            model_text = ""

            if decision_obj:
                # Extract directly from the Pydantic object
                action_type = decision_obj.action_type
                content = decision_obj.content
                reasoning = decision_obj.reasoning
                
                # 'target' only exists on MessageToAction
                if hasattr(decision_obj, 'target'):
                    target = decision_obj.target

                # Create string representations for your logging system
                raw_model_text = decision_obj.model_dump_json()
                model_text = raw_model_text
            else:
                print(f"[{self.node_id}] _call_vllm returned None.")

        return {
            'action_type': action_type,
            'target': target,
            'content': content,
            'reasoning': reasoning,
            'latency': latency,
            'full_prompt': full_prompt,
            'raw_model_text': raw_model_text,
            'model_text': model_text,
            'neighbor_states': neighbor_states,
            'neighbor_ids': neighbor_ids,
            'incoming_msgs': incoming_msgs,
            'private_strategy_list': private_strategy_list
        }

    async def step_2_update(self, round_num, decision):
        action_type = decision['action_type']
        target = decision['target']
        content = decision['content']
        reasoning = decision['reasoning']

        # --- EXECUTION ---
        # For vLLM (remote) clients, append reasoning to private strategy here with round
        if reasoning and reasoning not in ("N/A", "No response"):
            async with self.lock:
                self.private_strategy.append({'round': round_num, 'text': reasoning})
        if action_type == "COLOR":
            async with self.lock:
                self.color = content
            await self.simulation.log_action(round_num, self.node_id, "set_color", content, reasoning, str(decision['neighbor_states']), decision['latency'],
                                             prompt=decision['full_prompt'], raw_model_text=decision['raw_model_text'], model_text=decision['model_text'],
                                             neighbor_states=decision['neighbor_states'], neighbor_ids=decision['neighbor_ids'], incoming_msgs=decision['incoming_msgs'], private_strategy=decision['private_strategy_list'], agent_color=self.color, agent_preference=self.preferred_color)
            print(f"[{self.node_id}] Set Color: {content}")

        elif action_type == "MESSAGE_LOCAL_ALL":
            neighbors = self.simulation.get_neighbors_of(self)
            for recipient in neighbors:
                async with recipient.lock:
                    # Append with round number
                    recipient.mailbox.append((self.node_id, content, round_num))
            await self.simulation.log_action(round_num, self.node_id, "msg_local_all", content, reasoning, str(decision['neighbor_states']), decision['latency'],
                                             prompt=decision['full_prompt'], raw_model_text=decision['raw_model_text'], model_text=decision['model_text'],
                                             neighbor_states=decision['neighbor_states'], neighbor_ids=decision['neighbor_ids'], incoming_msgs=decision['incoming_msgs'], private_strategy=decision['private_strategy_list'], agent_color=self.color, agent_preference=self.preferred_color)
            print(f"[{self.node_id}] -> [All Neighbors]: {content}")

        elif action_type == "MESSAGE_TO":
            try:
                target_id = int(target) if target is not None else -1
                neighbors = self.simulation.get_neighbors_of(self)
                recipient = next((n for n in neighbors if n.node_id == target_id), None)
                if recipient:
                    async with recipient.lock:
                        recipient.mailbox.append((self.node_id, content, round_num))
                    await self.simulation.log_action(round_num, self.node_id, f"msg_to_{target_id}", content, reasoning, str(decision['neighbor_states']), decision['latency'],
                                                     prompt=decision['full_prompt'], raw_model_text=decision['raw_model_text'], model_text=decision['model_text'],
                                                     neighbor_states=decision['neighbor_states'], neighbor_ids=decision['neighbor_ids'], incoming_msgs=decision['incoming_msgs'], private_strategy=decision['private_strategy_list'], agent_color=self.color, agent_preference=self.preferred_color)
                    print(f"[{self.node_id}] -> [{target_id}]: {content}")
            except (ValueError, TypeError):
                print(f"[{self.node_id}] Failed to parse target ID: '{target}'")
                pass

        elif action_type == "MESSAGE_ALL":
            if self.config.conversation_mode != "global":
                print(f"[{self.node_id}] Action MESSAGE_ALL rejected in '{self.config.conversation_mode}' mode.")
                await self.simulation.log_action(round_num, self.node_id, "rejected_broadcast", content, reasoning, str(decision['neighbor_states']), decision['latency'],
                                                 prompt=decision['full_prompt'], raw_model_text=decision['raw_model_text'], model_text=decision['model_text'],
                                                 neighbor_states=decision['neighbor_states'], neighbor_ids=decision['neighbor_ids'], incoming_msgs=decision['incoming_msgs'], private_strategy=decision['private_strategy_list'], agent_color=self.color, agent_preference=self.preferred_color)
            else:
                async with self.simulation.board_lock:
                    # Store public posts with the round number, sender_id, and content
                    self.simulation.public_message_board.append((round_num, self.node_id, content))
                await self.simulation.log_action(round_num, self.node_id, "broadcast", content, reasoning, str(decision['neighbor_states']), decision['latency'],
                                                 prompt=decision['full_prompt'], raw_model_text=decision['raw_model_text'], model_text=decision['model_text'],
                                                 neighbor_states=decision['neighbor_states'], neighbor_ids=decision['neighbor_ids'], incoming_msgs=decision['incoming_msgs'], private_strategy=decision['private_strategy_list'], agent_color=self.color, agent_preference=self.preferred_color)
                print(f"[{self.node_id}] Broadcast: {content}")

        else:
            # Log 'no action' cases (e.g., unclear response) for debugging
            await self.simulation.log_action(round_num, self.node_id, "no_action", None, reasoning, str(decision['neighbor_states']), decision['latency'],
                                             prompt=decision['full_prompt'], raw_model_text=decision['raw_model_text'], model_text=decision['model_text'],
                                             neighbor_states=decision['neighbor_states'], neighbor_ids=decision['neighbor_ids'], incoming_msgs=decision['incoming_msgs'], private_strategy=decision['private_strategy_list'], agent_color=self.color, agent_preference=self.preferred_color)

    async def _call_vllm(self, prompt, neighbor_ids,use_json_schema=False):
        from vllm import LLM, SamplingParams
        retries = 3
        for _ in range(retries):
            if self.simulation.stop_event.is_set(): 
                return None
            """
            Sends the prompt to vLLM and enforces mode-specific JSON schema.
            Includes domain validation for target IDs.
            """
            # Select schema based on mode
            mode_map = {
                "none": NoneModeDecision,
                "local": LocalModeDecision,
                "global": GlobalModeDecision
            }
            schema_model = mode_map.get(self.config.conversation_mode, NoneModeDecision)
            
            # Use TypeAdapter to handle the Union/Annotated types for JSON schema generation
            adapter = TypeAdapter(schema_model)

            if use_json_schema:
                kwargs = {
                    "model": self.config.model_name,
                    "messages": [
                        {"role": "system", "content": "You are a game agent. You must respond in valid JSON matching the schema exactly."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.7,
                    "max_completion_tokens": 512,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "agent_decision",
                            "strict": True, # Enforces that the model follows the schema perfectly
                            "schema": adapter.json_schema()
                        }
                    }
                }

                response = await self.client.chat.completions.create(**kwargs)
                raw_json_str = response.choices[0].message.content
                print(f"DEBUG 120B RAW: {repr(raw_json_str)}")
                try:
                # Parse and validate the string into your Pydantic model
                # This turns the string into an actual ColorAction, MessageAllAction, etc.
                    decision = adapter.validate_json(raw_json_str)
                    
                    # check message_to goes to neighbor
                    if decision.action_type == "MESSAGE_TO":
                        if decision.target not in neighbor_ids:
                            print(f"!!! Error: Agent tried to message ID {decision.target}, which is not in {neighbor_ids}")
                            return None

                    return decision # Return the Pydantic object, not the raw response

                except Exception as e:
                    print(f"JSON Parsing/Validation Error: {e}")
                    print(f"Raw content received: {raw_json_str}")
                return None

    async def _call_local_model(self, prompt, purpose, round_num):
        """
        Calls a local model via the client (e.g., Ollama). Accepts color or message actions, and always saves reasoning.
        Returns (action_type, target, content, reasoning) or (None, None, None, reasoning) if unclear.
        """
        import re
        while True:
            if self.simulation.stop_event.is_set():
                print(f"[Agent {self.node_id}]: Simulation stopped, aborting call.")
                return None, None, None, "Simulation stopped"

            try:
                # Ensure `text` is defined even if the local_chat call fails
                text = ""
                if not hasattr(self.client, 'local_chat'):
                    raise RuntimeError("Client has no local_chat method")

                text = await self.client.local_chat(prompt)
                if not text:
                    text = ""
                text = text.strip()

                reasoning = "N/A (parsing failed)"
                action_type = None
                target = None
                content = None

                # Parse reasoning
                reasoning_match = re.search(r"REASONING:\s*([\s\S]*?)\s*ACTION:", text, re.IGNORECASE | re.DOTALL)
                if reasoning_match:
                    reasoning = reasoning_match.group(1).strip()

                # Parse color choice, including synonyms for 'keep'
                color_match = re.search(r"(?:COLOR|CHOICE):\s*(.*)", text, re.IGNORECASE)
                if color_match:
                    val = color_match.group(1).upper()
                    if "RED" in val:
                        action_type, content = "COLOR", "Red"
                    elif "BLUE" in val:
                        action_type, content = "COLOR", "Blue"
                    elif any(k in val for k in ("KEEP", "NO CHANGE", "UNCHANGED", "SAME")):
                        # Map 'keep' to the agent's current color, fallback to preferred color
                        keep_color = self.color if self.color else self.preferred_color
                        action_type, content = "COLOR", keep_color

                # Parse message actions
                local_all_match = re.search(r"MESSAGE_LOCAL_ALL:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
                if local_all_match:
                    action_type, content = "MESSAGE_LOCAL_ALL", local_all_match.group(1).strip()
                global_match = re.search(r"MESSAGE_ALL:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
                if global_match:
                    action_type, content = "MESSAGE_ALL", global_match.group(1).strip()
                target_match = re.search(r"MESSAGE_TO\s+(\d+)[:\s]*(.*)", text, re.IGNORECASE | re.DOTALL)
                if target_match:
                    action_type, target, content = "MESSAGE_TO", target_match.group(1), target_match.group(2).strip()

                # Always save reasoning, even if unclear; attach round
                if reasoning and reasoning not in ("N/A", "No response"):
                    async with self.lock:
                        self.private_strategy.append({'round': round_num, 'text': reasoning})

                if action_type:
                    return action_type, target, content, reasoning, text
                else:
                    print(f"[Agent {self.node_id}]: Local model gave unclear response: {repr(text)}. Retrying in 5s...")
                    for _ in range(5):
                        if self.simulation.stop_event.is_set():
                            break
                        await asyncio.sleep(1)

            except Exception as e:
                # Avoid inspecting `text` here because it may not have been set
                print(f"[Agent {self.node_id}]: Local Model Error: {e}. Retrying in 10s...")
                for _ in range(10):
                    if self.simulation.stop_event.is_set():
                        break
                    await asyncio.sleep(1)

    async def _call_openai(self, prompt, neighbor_ids, use_json_schema=False):
        retries = 3
        for _ in range(retries):
            if self.simulation.stop_event.is_set(): 
                return None
            
            # Select schema based on mode
            mode_map = {
                "none": NoneModeDecision,
                "local": LocalModeDecision,
                "global": GlobalModeDecision
            }
            schema_model = mode_map.get(self.config.conversation_mode, NoneModeDecision)
            
            # Use TypeAdapter to handle the Union/Annotated types for JSON schema generation
            adapter = TypeAdapter(schema_model)

            kwargs = {
                "model": self.config.model_name,
                "messages": [
                    {"role": "system", "content": "You are a game agent. You must respond in valid JSON matching the schema exactly."},
                    {"role": "user", "content": prompt}
                ],
                #"temperature": 0.7,
                "max_completion_tokens": 512,
            }

            if use_json_schema:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "agent_decision",
                        "strict": True,
                        "schema": adapter.json_schema()
                    }
                }

            try:
                response = await self.client.chat.completions.create(**kwargs)
                raw_json_str = response.choices[0].message.content
                
                # Parse and validate the string into your Pydantic model
                decision = adapter.validate_json(raw_json_str)
                
                # check message_to goes to neighbor
                if decision.action_type == "MESSAGE_TO":
                    if getattr(decision, 'target', None) not in neighbor_ids:
                        print(f"!!! Error: Agent tried to message ID {getattr(decision, 'target', None)}, which is not in {neighbor_ids}")
                        return None

                return decision

            except Exception as e:
                print(f"JSON Parsing/Validation Error: {e}")
                if 'raw_json_str' in locals():
                    print(f"Raw content received: {raw_json_str}")
        return None



class Simulation:
    def __init__(self, config: ExperimentConfig, client):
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
        self._write_graph_metadata()

    def _setup_agents(self):
        if self.config.minority and self.config.graph_type == "preferential-attachment":
            # only assign red to the highest connected 5 nodes
            centralities = nx.degree_centrality(self.graph)
            sorted_nodes = sorted(centralities.items(), key=lambda item: item[1], reverse=True)
            red_ids = {node_id for node_id, centrality in sorted_nodes[:5]}
        else:
            #randomly assign half the nodes red and half blue
            node_ids = list(self.graph.nodes())
            random.shuffle(node_ids)
            num_red = int(min(self.config.num_red_agents, self.config.num_agents))
            red_ids = set(node_ids[:num_red])
        
        for nid in self.graph.nodes():
            pref = "Red" if nid in red_ids else "Blue"
            
            o_label = self.config.opponent_label
            p_label = self.config.players_label
            if self.config.minority and self.config.graph_type == "preferential-attachment" and nid in red_ids:
                o_label = self.config.minority_opponent_label
                p_label = self.config.minority_players_label
            elif self.config.minority and self.config.graph_type == "preferential-attachment" and nid not in red_ids:
                o_label = self.config.minority_players_label
                p_label = self.config.minority_opponent_label

            agent = Agent(nid, self, self.config, pref, self.client, opponent_label=o_label, player_label=p_label)
            self.graph.nodes[nid]['agent'] = agent
            self.agents.append(agent)

    def get_neighbors_of(self, agent):
        return [self.graph.nodes[n]['agent'] for n in self.graph.neighbors(agent.node_id)]
    
    def _write_graph_metadata(self):
        """Write graph structure as metadata entry to the log."""
        # Build edge list and node preferences
        edges = list(self.graph.edges())
        node_preferences = {}
        for agent in self.agents:
            node_preferences[str(agent.node_id)] = agent.preferred_color
        
        # Create metadata entry (written before round 1 entries)
        self.log.append({
            'timestamp': time.time(),
            'round': 0,  # round 0 indicates metadata
            'game_id': id(self),
            'agent_id': None,
            'action': 'graph_metadata',
            'choice': None,
            'reasoning': None,
            'state': None,
            'latency': None,
            'prompt': None,
            'raw_model_text': None,
            'model_text': None,
            'neighbor_states': None,
            'neighbor_ids': None,
            'incoming_msgs': None,
            'private_strategy': None,
            'agent_color': None,
            'agent_preference': None,
            '_metadata': {
                'graph_type': self.config.graph_type,
                'num_agents': self.config.num_agents,
                'network_density': self.config.network_density,
                'edges': edges,
                'node_preferences': node_preferences,
                'num_red_agents': self.config.num_red_agents
            }
        })

    async def log_action(self, round_num, agent_id, action, choice, reasoning, state, latency, prompt=None, raw_model_text=None, model_text=None,
                         neighbor_states=None, neighbor_ids=None, incoming_msgs=None, private_strategy=None, agent_color=None, agent_preference=None):
        # Normalize prompt/model_text to strings to avoid None values and preserve newlines
        prompt_text = prompt if prompt is not None else ""
        model_text_str = model_text if model_text is not None else ""
        # Create a short single-line summary useful for CSV/Excel previews
    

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
                'latency': latency,
                'prompt': prompt_text,
                'raw_model_text': raw_model_text if raw_model_text is not None else "",
                'model_text': model_text_str,
                'neighbor_states': neighbor_states,
                'neighbor_ids': neighbor_ids,
                'incoming_msgs': incoming_msgs,
                'private_strategy': private_strategy,
                'agent_color': agent_color,
                'agent_preference': agent_preference
            })

    async def run_rounds(self):
        print(f"--- STARTING SIMULATION | Max Rounds: {self.config.max_rounds} ---")
        
        for round_num in range(1, self.config.max_rounds + 1):
            print(f"--- Round {round_num} ---")
            
            # 1. DECIDE PHASE: All agents read state and compute action (simultaneous)
            decisions = await asyncio.gather(*(a.step_1_decide(round_num) for a in self.agents))
            
            # 2. UPDATE PHASE: Apply actions and log
            for agent, decision in zip(self.agents, decisions):
                await agent.step_2_update(round_num, decision)
            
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
