"""Pure scenario generation: 82 conditions, 31 fresh-server groups per round."""
from dataclasses import asdict, dataclass
from itertools import product

FAMILIES = ('mixed', 'mtp', 'prefix', 'stability')
RECIPES = {'m3-b8192': (3, 8192, True), 'm3-b4096': (3, 4096, True),
           'm4-b8192': (4, 8192, True), 'm3-b8192-nocache': (3, 8192, False)}


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    recipe: str
    group: str
    input_tokens: int = 512
    arrival_s: int = 1
    concurrency: int = 1
    phase: str = 'warm'
    trace: str = 'dialogue'
    serialization: str = 'original'
    load: str = 'short'


def mixed_cases():
    rows = []
    for size, delay, count, batch in product((8192, 32768, 131072), (1, 3), (2, 4), (8192, 4096)):
        name = f'mix-b{batch}-p{size}-d{delay}-c{count}'
        rows = rows + [Case(f'{name}-{phase}', 'mixed', f'm3-b{batch}', name,
                      size, delay, count, phase) for phase in ('fresh', 'warm')]
    return rows


def cases():
    mtp = [Case(f'mtp-k{k}-c{c}-{t}', 'mtp', f'm{k}-b8192', f'mtp-k{k}',
                concurrency=c, trace=t) for k, c, t in product((3, 4), (1, 2, 4), ('dialogue', 'code'))]
    prefix = [Case(f'prefix-{cache}-{t}-{mode}-c{c}', 'prefix',
                   'm3-b8192' + ('' if cache == 'on' else '-nocache'), f'prefix-{cache}',
                   concurrency=c, trace=t, serialization=mode)
              for cache, t, mode, c in product(('on', 'off'), ('dialogue', 'code'),
                                              ('original', 'stable'), (1, 4))]
    stability = [Case(f'soak-{recipe}-{load}', 'stability', recipe, f'soak-{recipe}',
                      input_tokens=32768 if load == 'mixed' else 512,
                      concurrency=4, load=load)
                 for recipe, load in product(tuple(RECIPES)[:3], ('short', 'mixed'))]
    return [*mixed_cases(), *mtp, *prefix, *stability]


def select_cases(matrix, families):
    if not families or len(set(families)) != len(families) or set(families)-set(FAMILIES):
        raise ValueError('families must be distinct names from '+','.join(FAMILIES))
    return [c for c in matrix if c.family in families]


def groups(matrix, restarts):
    if type(restarts) is not int or not 1 <= restarts <= 10:
        raise ValueError('restarts must be between1 and10')
    names = list(dict.fromkeys(c.group for c in matrix))
    result = []
    for restart in range(1, restarts+1):
        order = names if restart % 2 else list(reversed(names))
        for name in order:
            selected = [asdict(c) for c in matrix if c.group == name]
            result = result + [{'id': f'r{restart}-{name}', 'restart': restart,
                        'recipe': selected[0]['recipe'], 'cases': selected}]
    return result
