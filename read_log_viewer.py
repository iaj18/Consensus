

#!/usr/bin/env python3
"""
read_log_viewer.py

Interactive viewer for `log_entry_2.jsonl`.
Commands (type and Enter):
  n or Enter      : next entry
  p               : previous entry
  g <index>       : go to index (0-based)
  a <agent_id>    : filter by agent id (toggle)
  r <round>       : filter by round (toggle)
  c               : clear filters
  s <text>        : search text in prompt/model_text/choice
  o               : open current prompt in default editor (Windows: start)
  i               : show current index / counts / filters
  h               : show this help
  q               : quit

Usage:
  python read_log_viewer.py [path/to/log_entry_2.jsonl]

"""
import json
import os
import sys
import tempfile
from typing import List, Dict, Any, Optional

LOG_PATH_DEFAULT = 'log_entry_2.jsonl'


def load_entries(path: str) -> List[Dict[str, Any]]:
    entries = []
    # Try common encodings first to avoid UnicodeDecodeError on Windows
    encodings_to_try = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
    for enc in encodings_to_try:
        try:
            with open(path, 'r', encoding=enc) as fh:
                for lineno, line in enumerate(fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entries.append(json.loads(line))
                    except Exception as e:
                        print(f"Failed to parse line {lineno}: {e}", file=sys.stderr)
            return entries
        except UnicodeDecodeError:
            entries = []
            continue

    # Final fallback: replace invalid bytes so we can salvage the file
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except Exception as e:
                print(f"Failed to parse line {lineno}: {e}", file=sys.stderr)

    print("Warning: file was opened with replacement for invalid bytes; some characters may be corrupted.")
    return entries


def format_entry(entry: Dict[str, Any]) -> str:
    parts = []
    parts.append(f"Index: {entry.get('__index__','?')}")
    parts.append(f"Round: {entry.get('round')}")
    parts.append(f"Agent: {entry.get('agent_id')} (pref: {entry.get('agent_preference')})")
    parts.append(f"Action: {entry.get('action')}")
    parts.append(f"Choice: {entry.get('choice')}")
    parts.append(f"Reasoning: {entry.get('reasoning')}")
    parts.append(f"Agent color at action: {entry.get('agent_color')}")
    parts.append(f"Latency: {entry.get('latency')}")
    parts.append('\nPROMPT:\n')
    parts.append(entry.get('prompt',''))
    parts.append('\nRAW MODEL RESPONSE:\n')
    parts.append(entry.get('raw_model_text',''))
    parts.append('\nFILTERED MODEL RESPONSE:\n')
    parts.append(entry.get('model_text',''))
    return '\n'.join(str(p) for p in parts)


def apply_filters(entries: List[Dict[str, Any]], agent: Optional[int], round_num: Optional[int], search: Optional[str]) -> List[Dict[str, Any]]:
    res = entries
    if agent is not None:
        res = [e for e in res if e.get('agent_id') == agent]
    if round_num is not None:
        res = [e for e in res if e.get('round') == round_num]
    if search:
        s = search.lower()
        def match(e):
            for k in ('prompt','raw_model_text','model_text','choice','reasoning','prompt_summary'):
                v = e.get(k)
                if v and s in str(v).lower():
                    return True
            return False
        res = [e for e in res if match(e)]
    return res


def open_in_editor(text: str):
    # Write to a temp file and open with default application on Windows
    fd, path = tempfile.mkstemp(suffix='.txt', prefix='prompt_')
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        fh.write(text)
    try:
        if sys.platform.startswith('win'):
            os.startfile(path)  # type: ignore
        elif sys.platform.startswith('darwin'):
            os.system(f"open {path}")
        else:
            # Linux
            os.system(f"xdg-open {path} &")
    except Exception as e:
        print(f"Failed to open editor: {e}")


def run_viewer(path: str):
    entries = load_entries(path)
    if not entries:
        print(f"No entries found in {path}")
        return
    # add index metadata
    for i, e in enumerate(entries):
        e['__index__'] = i

    agent_filter = None
    round_filter = None
    search_filter = None

    filtered = apply_filters(entries, agent_filter, round_filter, search_filter)
    idx_in_filtered = 0

    def rebuild():
        nonlocal filtered, idx_in_filtered
        filtered = apply_filters(entries, agent_filter, round_filter, search_filter)
        if not filtered:
            idx_in_filtered = 0
        else:
            idx_in_filtered = min(idx_in_filtered, len(filtered)-1)

    def load_and_reset(new_path: str) -> bool:
        nonlocal entries, agent_filter, round_filter, search_filter, filtered, idx_in_filtered
        if not os.path.exists(new_path):
            print(f"File not found: {new_path}")
            return False
        new_entries = load_entries(new_path)
        if not new_entries:
            print(f"No entries found in {new_path}")
            return False
        entries = new_entries
        for i, e in enumerate(entries):
            e['__index__'] = i
        # clear filters
        agent_filter = None
        round_filter = None
        search_filter = None
        filtered = apply_filters(entries, agent_filter, round_filter, search_filter)
        idx_in_filtered = 0
        print(f"Loaded {len(entries)} entries from {new_path}. {len(filtered)} match current filters.")
        return True

    print(f"Loaded {len(entries)} entries. {len(filtered)} match current filters.")
    print("Type 'h' for help.")

    while True:
        if filtered:
            cur = filtered[idx_in_filtered]
            print('\n' + '='*80)
            print(f"Showing {idx_in_filtered+1}/{len(filtered)} (global index {cur.get('__index__')})")
            print(format_entry(cur))
        else:
            print('\nNo matching entries for current filters.')

        cmd = input('\ncmd> ').strip()
        if cmd == '' or cmd.lower() == 'n':
            if not filtered:
                print('No entries to advance to.')
                continue
            idx_in_filtered = min(idx_in_filtered + 1, len(filtered)-1)
        elif cmd.lower() == 'p':
            if not filtered:
                continue
            idx_in_filtered = max(idx_in_filtered - 1, 0)
        elif cmd.lower().startswith('g '):
            try:
                parts = cmd.split()
                gi = int(parts[1])
                # find in filtered list the entry with __index__ == gi
                for i, e in enumerate(filtered):
                    if e.get('__index__') == gi:
                        idx_in_filtered = i
                        break
                else:
                    print(f'Global index {gi} not in current filtered set.')
            except Exception:
                print('Usage: g <global_index>')
        elif cmd.lower().startswith('a '):
            try:
                parts = cmd.split()
                agent_filter = int(parts[1])
                rebuild()
                print(f'Applied agent filter: {agent_filter}. {len(filtered)} matches.')
            except Exception:
                print('Usage: a <agent_id>')
        elif cmd.lower().startswith('r '):
            try:
                parts = cmd.split()
                round_filter = int(parts[1])
                rebuild()
                print(f'Applied round filter: {round_filter}. {len(filtered)} matches.')
            except Exception:
                print('Usage: r <round_num>')
        elif cmd.lower().startswith('s '):
            search_filter = cmd[2:].strip()
            rebuild()
            print(f'Applied search filter "{search_filter}". {len(filtered)} matches.')
        elif cmd.lower() == 'c':
            agent_filter = None
            round_filter = None
            search_filter = None
            rebuild()
            print('Cleared filters.')
        elif cmd.lower() == 'i':
            print(f'Total entries: {len(entries)}. Filtered: {len(filtered)}. Agent filter: {agent_filter}. Round filter: {round_filter}. Search: {search_filter}')
        elif cmd.lower().startswith('load '):
            # Load a new file into the viewer
            path_to_load = cmd[5:].strip()
            if path_to_load:
                load_and_reset(path_to_load)
            else:
                print('Usage: load <path-to-jsonl>')
        elif cmd.lower() == 'recent':
            # Load the most recent file matching log_*.jsonl in CWD
            import glob
            candidates = glob.glob('log_*.jsonl') + glob.glob('*.jsonl')
            if not candidates:
                print('No jsonl log files found in current directory.')
            else:
                # pick by modification time
                candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                recent_path = candidates[0]
                print(f'Loading most recent file: {recent_path}')
                load_and_reset(recent_path)
        elif cmd.lower() == 'o':
            if filtered:
                cur = filtered[idx_in_filtered]
                open_in_editor(cur.get('prompt',''))
            else:
                print('No entry to open.')
        elif cmd.lower() == 'h':
            print(__doc__)
        elif cmd.lower() == 'q':
            break
        else:
            print('Unknown command. Type h for help.')


if __name__ == '__main__':
    import argparse
    import glob

    parser = argparse.ArgumentParser(description='Interactive viewer for JSONL logs')
    parser.add_argument('file', nargs='?', help='Path to a jsonl log file to open')
    parser.add_argument('--recent', action='store_true', help='Open the most recent log_*.jsonl file in the current directory')
    args = parser.parse_args()

    chosen_path = None
    if args.file:
        chosen_path = args.file
    elif args.recent:
        candidates = glob.glob('log_*.jsonl') + glob.glob('*.jsonl')
        candidates = [p for p in candidates if os.path.isfile(p)]
        if candidates:
            candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            chosen_path = candidates[0]
    else:
        # Prefer the most recent jsonl log by default; fall back to LOG_PATH_DEFAULT if none found
        candidates = glob.glob('log_*.jsonl') + glob.glob('*.jsonl')
        candidates = [p for p in candidates if os.path.isfile(p)]
        if candidates:
            candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            chosen_path = candidates[0]
        elif os.path.exists(LOG_PATH_DEFAULT):
            chosen_path = LOG_PATH_DEFAULT

    if not chosen_path:
        print('No log file specified and no logs found in current directory. Pass a file path or use --recent.')
        sys.exit(1)

    run_viewer(chosen_path)
