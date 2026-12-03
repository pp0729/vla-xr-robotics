"""Pure-stdlib, simulation-time scheduler for one 16-step AR5 action block.

Each model row covers [observation_sim_time + k*period,
                       observation_sim_time + (k+1)*period).  A late response
never replays earlier rows.  This module never sends commands or changes the
PolicyExecutor's 0.12 s validity rule; the caller owns final range checks,
submission, timeout, hold, and fault handling.
"""
from collections import Counter
from dataclasses import dataclass
import math
from typing import Mapping


@dataclass(frozen=True)
class Decision:
    reason: str
    request_index: int | None = None
    row_index: int | None = None
    action_values_rad: tuple | None = None
    observation_sim_time_s: float | None = None
    nominal_start_sim_time_s: float | None = None
    nominal_end_sim_time_s: float | None = None


class BlockScheduler:
    def __init__(self, *, period_s: float = 0.05, rows: int = 16):
        if (not math.isfinite(period_s) or period_s <= 0 or
                not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0):
            raise ValueError('invalid action period or row count')
        self.period_s = period_s
        self.rows = rows
        self._block = None
        self._last_request_index = -1
        self._last_return_monotonic_ns = -1
        self._last_sim_time_s = -math.inf
        self._last_handled_row = -1
        self._exhausted_reported = False
        self.counters = Counter()

    def offer(self, result: Mapping) -> bool:
        """Replace prior block only with a newer immutable, structured result.

        Expected keys: request_index, sim_time_s, return_monotonic_ns,
        action_values_rad (16 sequences), row_valid (16 literal booleans).
        The caller validates every joint and gripper value before setting
        row_valid; this method preserves values, never clips or converts them.
        """
        if not isinstance(result, Mapping):
            raise ValueError('block result must be a mapping')
        request_index = result.get('request_index')
        sim_time_s = result.get('sim_time_s')
        return_ns = result.get('return_monotonic_ns')
        if (not isinstance(request_index, int) or isinstance(request_index, bool)
                or request_index < 0 or
                not isinstance(return_ns, int) or isinstance(return_ns, bool)
                or return_ns < 0 or
                isinstance(sim_time_s, bool) or
                not isinstance(sim_time_s, (float, int)) or
                not math.isfinite(sim_time_s) or sim_time_s < 0):
            raise ValueError('invalid result sequence or timestamp')
        raw_actions = result.get('action_values_rad')
        raw_flags = result.get('row_valid')
        if (raw_actions is None or raw_flags is None or
                len(raw_actions) != self.rows or len(raw_flags) != self.rows):
            raise ValueError('action block must have exactly the expected rows')
        if any(type(flag) is not bool for flag in raw_flags):
            raise ValueError('row_valid must contain literal booleans')
        try:
            actions = tuple(tuple(row) for row in raw_actions)
        except TypeError as exc:
            raise ValueError('action rows must be sequences') from exc
        if any(len(row) != 16 for row in actions):
            raise ValueError('each action row must have 14 arm and 2 gripper values')
        if (request_index <= self._last_request_index or
                return_ns <= self._last_return_monotonic_ns or
                (self._block is not None and sim_time_s <= self._block[1])):
            self.counters['out_of_order_results'] += 1
            return False
        if self._block is not None:
            self.counters['superseded_blocks'] += 1
        self._block = (request_index, float(sim_time_s), return_ns,
                       actions, tuple(raw_flags))
        self._last_request_index = request_index
        self._last_return_monotonic_ns = return_ns
        self._last_handled_row = -1
        self._exhausted_reported = False
        self.counters['accepted_blocks'] += 1
        return True

    def choose(self, current_sim_time_s: float) -> Decision:
        """Return a row at most once, on its 50 ms interval, or a hold reason.

        This does not advance simulation. The caller invokes it once at each
        100 Hz control tick and calls PolicyExecutor.tick at every tick.
        """
        if (isinstance(current_sim_time_s, bool) or
                not isinstance(current_sim_time_s, (float, int)) or
                not math.isfinite(current_sim_time_s) or current_sim_time_s < 0):
            raise ValueError('current simulation time must be finite and nonnegative')
        now = float(current_sim_time_s)
        if now + 1e-8 < self._last_sim_time_s:
            raise ValueError('simulation time moved backwards; create a new scheduler after reset')
        self._last_sim_time_s = max(self._last_sim_time_s, now)
        if self._block is None:
            return Decision('no_block')
        request_index, obs_time, _return_ns, actions, flags = self._block
        elapsed = now - obs_time
        if elapsed < -1e-8:
            return Decision('observation_in_future', request_index,
                            observation_sim_time_s=obs_time)
        # 1 ns permits MuJoCo's accumulated float error at exact boundaries.
        index = max(0, math.floor((elapsed + 1e-9) / self.period_s))
        if index >= self.rows:
            if not self._exhausted_reported:
                self.counters['expired_rows'] += self.rows - self._last_handled_row - 1
                self.counters['exhausted_blocks'] += 1
                self._exhausted_reported = True
            return Decision('block_exhausted', request_index,
                            observation_sim_time_s=obs_time)
        if index <= self._last_handled_row:
            return Decision('same_row_already_handled', request_index, index,
                            observation_sim_time_s=obs_time)
        self.counters['expired_rows'] += index - self._last_handled_row - 1
        self._last_handled_row = index
        start = obs_time + index * self.period_s
        end = start + self.period_s
        if not flags[index]:
            self.counters['invalid_rows'] += 1
            return Decision('invalid_row', request_index, index,
                            observation_sim_time_s=obs_time,
                            nominal_start_sim_time_s=start,
                            nominal_end_sim_time_s=end)
        self.counters['offered_rows'] += 1
        return Decision('ready', request_index, index, actions[index],
                        obs_time, start, end)

    def snapshot(self) -> dict:
        """Small counters for bounded run reports."""
        return {'period_s': self.period_s, 'rows': self.rows,
                'last_request_index': self._last_request_index,
                'last_handled_row': self._last_handled_row,
                'counters': dict(self.counters)}
