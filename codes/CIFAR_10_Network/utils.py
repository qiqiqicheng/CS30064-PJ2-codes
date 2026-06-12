import logging
import sys
from collections.abc import Mapping
from typing import Optional

import torch
import torch.distributed as dist


def _get_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _rank_prefixed_message(msg: str, rank: int) -> str:
    return f"[Rank {rank}] {msg}"


def get_multi_step_scheduler(
    optimizer: torch.optim.Optimizer,
    batches_per_epoch: int,
    milestones: list[int] | tuple[int, ...] = (100, 150, 200),
    gamma: float = 0.1,
) -> torch.optim.lr_scheduler.MultiStepLR:
    return torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[milestone * batches_per_epoch for milestone in milestones],
        gamma=gamma,
    )


class RankedLogger(logging.LoggerAdapter):
    def __init__(
        self,
        name: str = __name__,
        rank_zero_only: bool = True,
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        logger = logging.getLogger(name)

        if not logger.handlers and not logging.getLogger().handlers:
            logger.setLevel(logging.INFO)
            console_handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter(
                fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
            logger.propagate = False
            
        super().__init__(logger=logger, extra=extra)
        self.rank_zero_only = rank_zero_only

    def use_root_handlers_if_configured(self) -> None:
        if logging.getLogger().handlers:
            self.logger.handlers.clear()
            self.logger.propagate = True

    def log(self, level: int, msg: str, rank: Optional[int] = None, *args, **kwargs) -> None:
        if self.isEnabledFor(level):
            msg, kwargs = self.process(msg, kwargs)
            current_rank = _get_rank()
            msg = _rank_prefixed_message(msg, current_rank)
            
            if self.rank_zero_only:
                if current_rank == 0:
                    self.logger.log(level, msg, *args, **kwargs)
            else:
                if rank is None or current_rank == rank:
                    self.logger.log(level, msg, *args, **kwargs)
