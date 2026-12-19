"""Conservative recovery checks for an interrupted comparison experiment."""
import json
import re


def kernel_fault(line):
    return bool(re.search(r'NVRM:.*(?:Xid|NV_ERR_NO_MEMORY)|Kernel panic|Out of memory: Killed process', line, re.I))


def completed_rows(directory):
    stopped = json.loads((directory/'shutdown.json').read_text())
    rows = json.loads((directory/'requests.json').read_text())
    if not stopped.get('container_absent') or stopped.get('memory_abort'):
        raise ValueError('group did not shut down cleanly')
    if (len(rows) != 13 or not all(row.get('valid') for row in rows)
            or sum(row.get('phase') == 'measurement' for row in rows) != 9):
        raise ValueError('group has incomplete or invalid requests')
    return rows
