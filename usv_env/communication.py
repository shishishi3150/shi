from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .types import ShipState


@dataclass(frozen=True)
class Packet:
    sender_index: int
    position: np.ndarray
    velocity: np.ndarray
    surfaced: bool
    send_step: int
    delivery_step: int


class CommunicationNetwork:
    """Directed links for delivered teammate positions and velocities."""

    def __init__(self, agent_count: int, config: Mapping[str, Any], seed: int, *, dt: float = .15) -> None:
        self.agent_count, self.config = int(agent_count), dict(config)
        self.peer_mode = str(self.config.get("peer_mode", "normal"))
        if self.peer_mode not in ("normal", "disabled", "delayed", "shuffled"):
            raise ValueError("peer_mode must be normal, disabled, delayed or shuffled")
        self.peer_extra_delay_steps = self.config.get("peer_extra_delay_steps", 10)
        if type(self.peer_extra_delay_steps) is not int or self.peer_extra_delay_steps < 0:
            raise ValueError("peer_extra_delay_steps must be a nonnegative integer")
        for key in ("enabled", "initial_sync"):
            if type(self.config.get(key, True)) is not bool:
                raise ValueError(f"communication.{key} must be boolean")
        self.enabled = self.config.get("enabled", True)
        delay = self.config.get("delay_steps", (0, 3))
        if len(delay) != 2 or any(type(x) is not int or x < 0 for x in delay) or delay[0] > delay[1]:
            raise ValueError("delay_steps must be ordered nonnegative integers")
        self.loss_rate = float(self.config["loss_rate"])
        if not 0 <= self.loss_rate < 1:
            raise ValueError("communication.loss_rate must be in [0, 1)")
        self.model = self.config["loss_model"]
        if self.model not in ("gilbert_elliott", "independent_bernoulli"):
            raise ValueError("unknown communication loss model")
        if not 0 < self.config["max_age_seconds"]:
            raise ValueError("communication.max_age_seconds must be positive")
        self.delay_range = tuple(delay)
        self.dt = dt
        self.max_age = self.config['max_age_seconds']
        self.bad_to_good = float(self.config["bad_to_good"])
        if not 0 < self.bad_to_good <= 1:
            raise ValueError("bad_to_good must be in (0, 1]")
        self.good_to_bad = self.loss_rate * self.bad_to_good / (1.0 - self.loss_rate)
        if self.model == "gilbert_elliott" and self.good_to_bad > 1:
            raise ValueError("requested GE stationary loss implies p_GB > 1")
        loss_seed, delay_seed = np.random.SeedSequence(seed).spawn(2)
        self.loss_rng = np.random.default_rng(loss_seed)
        self.delay_rng = np.random.default_rng(delay_seed)
        self.bad = np.zeros((agent_count, agent_count), dtype=bool)
        self.links = tuple((r, s) for r in range(agent_count) for s in range(agent_count) if r != s)
        self.active_mask = np.ones(self.agent_count, dtype=bool)
        self.queues = {link: [] for link in self.links}
        self.cache: dict[tuple[int, int], Packet] = {}
        self.fresh = np.zeros((agent_count, agent_count), dtype=bool)
        self.sent = self.dropped = self.delivered = self.out_of_order = 0
        self.delays: list[int] = []
        self.ages: list[int] = []
        self.current_burst = np.zeros((agent_count, agent_count), dtype=np.int64)
        self.bursts: list[int] = []

    @staticmethod
    def _packet(sender: int, state: ShipState, send: int, delivery: int) -> Packet:
        return Packet(sender, state.pos.copy(), state.velocity.copy(), state.surfaced, int(send), int(delivery))

    def _set_active_mask(self, active_mask) -> None:
        mask = np.asarray(active_mask)
        if mask.shape != (self.agent_count,) or not np.isin(mask, [0, 1]).all():
            raise ValueError("peer active_mask must be a binary agent_count vector")
        self.active_mask = mask.astype(bool, copy=True)
        for link in self.links:
            if not all(self.active_mask[i] for i in link):
                self.cache.pop(link, None)
                self.queues[link].clear()

    def reset(self, states: list[ShipState], step: int = 0, active_mask=None) -> None:
        self._set_active_mask(np.ones(self.agent_count) if active_mask is None else active_mask)
        self.cache.clear(); self.fresh.fill(False)
        self.bad.fill(False)
        self.current_burst.fill(0)
        self.sent = self.dropped = self.delivered = self.out_of_order = 0
        self.delays.clear(); self.ages.clear(); self.bursts.clear()
        for receiver, sender in self.links:
            self.queues[(receiver, sender)].clear()
            if (self.enabled and all(self.active_mask[i] for i in (receiver, sender))
                    and self.peer_mode != "disabled" and self.config.get("initial_sync", False)):
                self.cache[(receiver, sender)] = self._packet(sender, states[sender], step, step)

    def _is_drop(self, receiver: int, sender: int) -> bool:
        if self.model == "independent_bernoulli":
            return bool(self.loss_rng.random() < self.loss_rate)
        drop = bool(self.bad[receiver, sender])
        transition = self.bad_to_good if drop else self.good_to_bad
        if self.loss_rng.random() < transition:
            self.bad[receiver, sender] = not drop
        return drop

    def step(self, states: list[ShipState], step: int, active_mask=None) -> None:
        if active_mask is not None:
            self._set_active_mask(active_mask)
        self.fresh.fill(False)
        if not self.enabled or self.peer_mode == "disabled":
            self.cache.clear()
            return
        for receiver, sender in self.links:
            if not (self.active_mask[receiver] and self.active_mask[sender]):
                continue
            self.sent += 1
            if self._is_drop(receiver, sender):
                self.dropped += 1; self.current_burst[receiver, sender] += 1; continue
            burst = int(self.current_burst[receiver, sender])
            if burst: self.bursts.append(burst); self.current_burst[receiver, sender] = 0
            delay = int(self.delay_rng.integers(self.delay_range[0], self.delay_range[1] + 1))
            if self.peer_mode == "delayed" or (self.peer_mode == "shuffled" and step % 2 == 0):
                delay += self.peer_extra_delay_steps
            self.delays.append(delay)
            self.queues[(receiver, sender)].append(self._packet(sender, states[sender], step, step + delay))
        for link, queue in self.queues.items():
            for packet in queue:
                if packet.delivery_step > step or (step - packet.send_step) * self.dt > self.max_age:
                    continue
                if link not in self.cache or packet.send_step > self.cache[link].send_step:
                    self.cache[link] = packet
                    self.fresh[link] = True
                    self.delivered += 1
                else:
                    self.out_of_order += 1
            queue[:] = [p for p in queue if p.delivery_step > step and (step - p.send_step) * self.dt <= self.max_age]
            cached = self.cache.get(link)
            if cached is not None and (step - cached.send_step) * self.dt > self.max_age:
                del self.cache[link]
        self.ages.extend(max(step-p.send_step, 0) for p in self.cache.values())

    def statistics(self) -> dict[str, float | str]:
        bursts = self.bursts + [int(x) for x in self.current_burst.flat if x > 0]
        return {"peer_mode": self.peer_mode, "out_of_order_rejected": float(self.out_of_order),
                "configured_packet_loss": self.loss_rate,
                "realized_packet_loss": self.dropped / self.sent if self.sent else 0.0,
                "delay_mean_steps": float(np.mean(self.delays)) if self.delays else 0.0,
                "delay_p95_steps": float(np.percentile(self.delays, 95)) if self.delays else 0.0,
                "delay_max_steps": float(max(self.delays, default=0)),
                "message_age_mean_steps": float(np.mean(self.ages)) if self.ages else 0.0,
                "message_age_p95_steps": float(np.percentile(self.ages, 95)) if self.ages else 0.0,
                "message_age_max_steps": float(max(self.ages, default=0)),
                "fresh_message_fraction": self.delivered / self.sent if self.sent else 0.0,
                "burst_count": float(len(bursts)), "mean_burst_length": float(np.mean(bursts)) if bursts else 0.0,
                "max_burst_length": float(max(bursts, default=0))}
