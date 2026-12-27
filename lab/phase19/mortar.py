"""RGB-only replay of three commands in Memory Gym's Grid Mortar Mayhem.

The game presents symbols at ticks 0, 4 and 8. Tick 3 is a blank interval
used for the public spawn position. Decode one cached RGB frame at each of
ticks 9, 10 and 11, before movement starts. Order is chosen online.
"""
import atexit
import hashlib
import os
from pathlib import Path
import sys

TMP = Path(__file__).resolve().parents[2] / 'tmp'
sys.path[:0] = [str(TMP / 'memgym10' / 'lib'), str(TMP / 'phase2-lib')]
os.environ.update(SDL_AUDIODRIVER='dummy', SDL_VIDEODRIVER='dummy',
                  PYGAME_HIDE_SUPPORT_PROMPT='1')
import numpy as np
import pygame
from memory_gym import GridMortarMayhemEnv
from memory_gym.pygame_assets import Command

DIRECTIONS = ('right', 'down', 'left', 'up', 'stay')
_game = None
_masks = {}


def close():
    """Release the shared PyGame display. Later simulate calls reopen it."""
    global _game
    if _game is not None:
        _game.close()
        _game = None


atexit.register(close)


def _environment():
    global _game
    if _game is None:
        _game = GridMortarMayhemEnv()
        for key in DIRECTIONS:
            img = pygame.surfarray.array3d(Command(key, 0.25).surface)
            _masks[key] = (img == 255).all(axis=2)
    return _game


def _decode(frame):
    white = (frame[31:53, 31:53] == 255).all(axis=2)
    key, = (key for key, mask in _masks.items() if np.array_equal(white, mask))
    return key


def _spawn(frame):
    # PyGame array3d uses (x, y, channel). The avatar's face is unobscured
    # in the blank interval. Tile centers along each axis are 14,28,...,70.
    face = np.argwhere((frame == [250, 204, 153]).all(axis=2))
    if not len(face):
        raise ValueError('avatar missing in blank RGB frame')
    xy = tuple(int(round(v / 14)) - 1 for v in face.mean(axis=0))
    if not all(0 <= v < 5 for v in xy):
        raise ValueError(f'invalid RGB spawn {xy}')
    return xy


def _actions(commands):
    facing = 0  # north
    for i, command in enumerate(commands):
        moves = []
        if command != 'stay':
            target = ('up', 'left', 'down', 'right').index(command)
            turns = (target - facing) % 4
            moves = ([2] if turns == 3 else [1] * turns) + [3]
            facing = target
        # Initial verification occurs on movement step 7. Two death-tile
        # steps follow each check, then six movement steps until the next.
        yield from moves
        yield from [0] * ((7 if i == 0 else 6) - len(moves))
        if i < 2:
            yield from (0, 0)


def simulate(seed, order_fn, choose_fn, fresh=True):
    """Run one native episode. Each callback sees just (start, observed).

    observed maps queried indices to direction strings or None (suppressed
    repeat). choose_fn returns the three guesses in chronological order.
    """
    game = _environment()
    frame, _ = game.reset(seed=seed, options={'command_count': [3]})
    frames, observed, seen = [], {}, set()
    for t in range(12):
        if t in (0, 4, 8):
            frames.append(frame.copy())
        if t == 3:
            start = _spawn(frame)
        if t >= 9:
            index = order_fn(start, observed.copy())
            if not isinstance(index, (int, np.integer)) or index not in range(3) or index in observed:
                raise ValueError(f'invalid or duplicate query {index!r}')
            token = _decode(frames[index])
            observed[int(index)] = None if fresh and token in seen else token
            seen.add(token)
        if t < 11:
            frame, reward, done, truncated, _ = game.step(0)
            if done or truncated or reward:
                raise RuntimeError('unexpected outcome during command display')

    chosen = tuple(choose_fn(start, observed.copy()))
    if len(chosen) != 3 or not all(c in DIRECTIONS for c in chosen):
        raise ValueError(f'invalid command sequence {chosen!r}')
    hits = 0
    for steps, action in enumerate(_actions(chosen), 12):
        _, reward, done, truncated, info = game.step(action)
        hits += int(reward > 0)
        if done or truncated:
            break
    if not done or truncated:
        raise RuntimeError('native game failed to terminate on schedule')
    # Upstream info.success can be 1 even on a failed final command.
    return dict(start=start, order=list(observed), reported=list(observed.values()),
                chosen=chosen, hits=hits, success=int(hits == 3),
                info_success=int(info['success']), steps=steps,
                frames_sha=hashlib.sha256(b''.join(f.tobytes() for f in frames)).hexdigest())
