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
from pydantic import BaseModel, Field
from enum import Enum

try:
    from openai import AsyncOpenAI
    from vllm import LLM, SamplingParams
except ImportError:
    # Define dummy classes if libraries are not installed, to allow type hinting
    AsyncOpenAI = type('AsyncOpenAI', (object,), {})
    LLM = type('LLM', (object,), {})

COLORS = {"Red", "Blue"}

# --- Data Models ---

class ActionType(str, Enum):
    COLOR = "COLOR"
    MESSAGE_TO = "MESSAGE_TO"
    MESSAGE_LOCAL_ALL = "MESSAGE_LOCAL_ALL"
    MESSAGE_ALL = "MESSAGE_ALL"
    NONE = "NONE"

class AgentDecision(BaseModel):
    reasoning: str = Field(description="The reasoning behind the decision.")
    action_type: ActionType = Field(description="The type of action to take.")
    target: Optional[int] = Field(default=None, description="The target agent ID if sending a direct message.")
    content: str = Field(description="The content of the action. For COLOR, this must be 'Red' or 'Blue'. For messages, this is the message text.")

# --- Configuration ---

@dataclass
class ExperimentConfig:
    conversation_mode: str = "local" # "none", "local", "global"
    
    payoff_consensus_any: float = 0.15
    payoff_consensus_preferred: float = 0.20
    
    
    opponent_label: str = "LLM" # "human", "LLM", "agent"
    
    num_agents: int = 36
    num_red_agents: int = num_agents // 2
    network_density: float = 0.8
    graph_type: str = "erdos-renyi"
    max_rounds: int = 50
    
    model_name: str = os.path.expanduser("~/Consensus/qwen_model")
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
    def __init__(self, node_id, simulation, config: ExperimentConfig, preferred_color, client):
        self.node_id = node_id
        self.simulation = simulation
        self.config = config
        self.client = client
        self.preferred_color = preferred_color
        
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
        
        if self.config.conversation_mode == "local":
            # Copy mailbox contents while holding the lock, but keep a history so
            # agents can see *all* messages they have received so far.
            # Also copy the agent's private strategy so it can be shown in prompts.
            mailbox_copy = []
            strategy_copy = []
            async with self.lock:
                if self.mailbox:
                    # mailbox entries now are (sender_id, text, round)
                    mailbox_copy = list(self.mailbox)
                if self.private_strategy:
                    # private_strategy entries are dicts with round/text
                    strategy_copy = list(self.private_strategy)

            if mailbox_copy:
                # Format: "Round 2 - agent 3: Hello"
                # Show ALL messages received so far, preserving them for all future prompts
                # Truncate to last 15 messages to prevent context overflow
                msgs = [f"Round {rnd} - {self.config.opponent_label} {sid}: {text}" for sid, text, rnd in mailbox_copy[-15:]]
                messages_text = "\n".join(msgs)

            if strategy_copy:
                # Truncate to last 10 strategy entries
                private_strategy_text = "\n".join([f"Round {s['round']}: {s['text']}" for s in strategy_copy[-10:]])
                    
        elif self.config.conversation_mode == "global":
            async with self.simulation.board_lock:
                # Read only messages posted since last check
                board = self.simulation.public_message_board
                new_msgs = board[self.public_cursor:]
                if new_msgs:
                    # Board entries are stored as (round, text)
                    msgs = [f"Round {rnd} - {txt}" for rnd, txt in new_msgs]
                    messages_text = "\n".join(msgs)
                # Advance read cursor to end of board
                self.public_cursor = len(board)

        # Also return the private strategy list so it can be logged separately
        private_strategy_list = []
        async with self.lock:
            if self.private_strategy:
                private_strategy_list = list(self.private_strategy)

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
                # Only include if from last 25 rounds
                if rnd < max_round_shown:
                    continue
                # Only include events authored by self or a neighbour
                if aid not in relevant_agent_ids:
                    continue

                # Now decide whether the event should be visible to this agent
                # - Color changes by neighbours/self are visible
                # - Broadcasts by neighbours/self are visible (they involve everyone)
                # - Local-all messages from a neighbour are visible (they target the neighbour set)
                # - Direct messages (action like "msg_to_<id>") are visible only if the target is this agent or the sender is this agent
                if act == 'set_color':
                    chronology_lines.append(f"Round {rnd} - Agent {aid} set color: {entry.get('agent_color')}")
                elif act == 'broadcast':
                    chronology_lines.append(f"Round {rnd} - Broadcast by Agent {aid}: {entry.get('choice')}")
                elif act == 'msg_local_all':
                    # msg_local_all from a neighbour targets that neighbour's neighbours — include it
                    chronology_lines.append(f"Round {rnd} - Agent {aid} MESSAGE_LOCAL_ALL: {entry.get('choice')}")
                elif act and act.startswith('msg_to_'):
                    # parse target id from action name 'msg_to_<id>'
                    try:
                        target_id = int(act.split('_')[-1])
                    except Exception:
                        target_id = None
                    # include only if this agent is the target or the sender
                    if target_id == self.node_id or aid == self.node_id:
                        chronology_lines.append(f"Round {rnd} - Agent {aid} {act}: {entry.get('choice')}")
                else:
                    # For any other msg-like actions authored by neighbours/self, be conservative and skip
                    continue

        chronology_text = "\n".join(chronology_lines) if chronology_lines else "No chronological history yet."

        return neighbor_states, neighbor_ids, messages_text, private_strategy_text, private_strategy_list, chronology_text

    async def step_1_decide(self, round_num):
        neighbor_states, neighbor_ids, incoming_msgs, private_strategy_text, private_strategy_list, chronology_text = await self.get_environment_state()

        # --- PROMPT CONSTRUCTION ---
        base_info = f"""
        You are {self.config.opponent_label} {self.node_id}, a strategic AI participant in a consensus coordination game.
        Current Round: {round_num}/{self.config.max_rounds}
        
        [GAME RULES]
        1. Objective: All agents in the network must choose the same color.
        2. Rewards:
            - Consensus is NOT your preferred color: +£{self.config.payoff_consensus_any}
            - Consensus is YOUR preference colour ({self.preferred_color}): +£{self.config.payoff_consensus_preferred} (Total)
            - No Consensus: £0.00
        3. Constraint: You can only see your direct neighbors and there are more players in the network.

        [STATUS]
        Your Preference: {self.preferred_color}
        Your Current Color: {self.color}
        Visable Neighbors: {neighbor_states}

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
            REASONING:
            COLOR: 
            OR
            REASONING: 
            MESSAGE_TO 5: 
            OR
            REASONING: 
            MESSAGE_LOCAL_ALL: 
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
        # Check for direct vLLM library usage
        elif 'vllm' in str(type(self.client)): # Check if it's a vLLM LLM object
            raw_model_text = await self._call_vllm_direct(full_prompt)
            latency = time.time() - start_ts
            action_type, target, content, reasoning = self._parse_response(raw_model_text)
            model_text = raw_model_text.strip() if raw_model_text else ""
        else:
            # Use vLLM built-in JSON schema formatting
            raw_model_text = await self._call_vllm(full_prompt, use_json_schema=True)
            latency = time.time() - start_ts
            
            try:
                # Parse the JSON response
                data = json.loads(raw_model_text)
                action_type = data.get("action_type")
                target = data.get("target")
                content = data.get("content")
                reasoning = data.get("reasoning")
            except (json.JSONDecodeError, TypeError):
                # Fallback to regex parsing if JSON fails
                action_type, target, content, reasoning = self._parse_response(raw_model_text)
                
            model_text = raw_model_text.strip() if raw_model_text else ""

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
            async with self.simulation.board_lock:
                entry = f"{self.config.opponent_label} {self.node_id}: {content}"
                # Store public posts with the round number
                self.simulation.public_message_board.append((round_num, entry))
            await self.simulation.log_action(round_num, self.node_id, "broadcast", content, reasoning, str(decision['neighbor_states']), decision['latency'],
                                             prompt=decision['full_prompt'], raw_model_text=decision['raw_model_text'], model_text=decision['model_text'],
                                             neighbor_states=decision['neighbor_states'], neighbor_ids=decision['neighbor_ids'], incoming_msgs=decision['incoming_msgs'], private_strategy=decision['private_strategy_list'], agent_color=self.color, agent_preference=self.preferred_color)
            print(f"[{self.node_id}] Broadcast: {content}")

        else:
            # Log 'no action' cases (e.g., unclear response) for debugging
            await self.simulation.log_action(round_num, self.node_id, "no_action", None, reasoning, str(decision['neighbor_states']), decision['latency'],
                                             prompt=decision['full_prompt'], raw_model_text=decision['raw_model_text'], model_text=decision['model_text'],
                                             neighbor_states=decision['neighbor_states'], neighbor_ids=decision['neighbor_ids'], incoming_msgs=decision['incoming_msgs'], private_strategy=decision['private_strategy_list'], agent_color=self.color, agent_preference=self.preferred_color)

    def _parse_response(self, text):
        if not text: return ("NONE", None, None, "No response")
        
        # Normalize text to avoid case sensitivity issues for keywords
        text_upper = text.upper()
        
        reasoning = "N/A"
        # Look for REASONING: followed by anything until a newline or end of string
        # This regex captures reasoning regardless of where it is in the text
        reasoning_match = re.search(r"REASONING:\s*([\s\S]*?)\s*(?:ACTION:|CHOICE:|MESSAGE_|$)", text, re.IGNORECASE | re.DOTALL)
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()

        # --- 2. Check Action: COLOR ---
        # Use regex to find the specific color mentioned after the tag, avoiding reasoning text
        color_match = re.search(r"COLOR:\s*(.*)", text, re.IGNORECASE)
        if color_match:
            val = color_match.group(1).upper()
            if "RED" in val: return ("COLOR", None, "Red", reasoning)
            if "BLUE" in val: return ("COLOR", None, "Blue", reasoning)
            # Accept 'keep' style responses
            if any(k in val for k in ("KEEP", "NO CHANGE", "UNCHANGED", "SAME")):
                # Map KEEP to the agent's current color if available
                curr = self.color if self.color else self.preferred_color
                return ("COLOR", None, curr, reasoning)
            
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

    async def _call_vllm(self, prompt, use_json_schema=False):
        retries = 3
        for _ in range(retries):
            if self.simulation.stop_event.is_set(): return None
            try:
                kwargs = {
                    "model": self.config.model_name,
                    "messages": [
                        {"role": "system", "content": "You are a game agent. Follow formatting strictly."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.7,
                    "max_tokens": 512
                }
                
                if use_json_schema:
                    kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "agent_decision",
                            "schema": AgentDecision.model_json_schema()
                        }
                    }

                response = await self.client.chat.completions.create(**kwargs)
                return response.choices[0].message.content
            except Exception as e:
                print(f"API Error: {e}")
                await asyncio.sleep(1)
        return None

    async def _call_vllm_direct(self, prompt):
        """Calls the vLLM engine directly using the library-style API."""
        # This is a synchronous call, so we run it in a thread to avoid blocking the event loop.
        def generate():
            sampling_params = SamplingParams(temperature=0.7, max_tokens=512)
            try:
                # The generate method expects a list of prompts
                outputs = self.client.generate([prompt], sampling_params)
                # Return the text from the first output of the first prompt
                if outputs:
                    return outputs[0].outputs[0].text
                return None
            except Exception as e:
                print(f"vLLM direct generation error: {e}")
                return None

        if self.simulation.stop_event.is_set():
            return None

        return await asyncio.to_thread(generate)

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
        node_ids = list(self.graph.nodes())
        random.shuffle(node_ids)
        num_red = int(min(self.config.num_red_agents, self.config.num_agents))
        red_ids = node_ids[:num_red]
        
        for nid in self.graph.nodes():
            pref = "Red" if nid in red_ids else "Blue"
            agent = Agent(nid, self, self.config, pref, self.client)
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
            'prompt_summary': None,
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
        prompt_summary = str(prompt_text).replace('\n', '\\n')[:300]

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
                'prompt_summary': prompt_summary,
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