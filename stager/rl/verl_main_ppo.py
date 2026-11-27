"""Project entrypoint that installs narrow VeRL compatibility patches."""

import asyncio
import logging
import threading
from typing import Any

import ray

from stager.rl import verl_memory_patch as _verl_memory_patch  # noqa: F401
from verl.trainer import main_ppo as _main_ppo


_RUN_PPO_MARKER = "_giant_project_task_runner"
_WANDB_FINISH_MARKER = "_giant_wandb_finish_after_final_log"
logger = logging.getLogger(__name__)


def _finish_wandb_outside_running_loop(wandb_logger: Any) -> None:
    """Finish W&B without nesting its sync bridge in an active asyncio loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        wandb_logger.finish(exit_code=0)
        return

    errors: list[Exception] = []

    def finish() -> None:
        try:
            wandb_logger.finish(exit_code=0)
        except Exception as error:  # pragma: no cover - exercised via caller log
            errors.append(error)

    thread = threading.Thread(target=finish, name="giant-wandb-finish")
    thread.start()
    thread.join()
    if errors:
        raise errors[0]


def _finish_tracking_wandb(instance: Any) -> None:
    wandb_logger = getattr(instance, "logger", {}).pop("wandb", None)
    if wandb_logger is None:
        return
    try:
        _finish_wandb_outside_running_loop(wandb_logger)
    except Exception:
        logger.warning("Could not finish W&B cleanly", exc_info=True)


def _install_wandb_tracking_cleanup(tracking_class: Any = None) -> None:
    """Finish W&B after the final log, before Ray tears down data workers."""
    if tracking_class is None:
        from verl.utils.tracking import Tracking

        tracking_class = Tracking

    original_log = tracking_class.log
    if getattr(original_log, _WANDB_FINISH_MARKER, False):
        return
    original_init = tracking_class.__init__
    original_del = tracking_class.__del__

    def tracking_init(
        instance: Any,
        project_name: str,
        experiment_name: str,
        default_backend: str | list[str] = "console",
        config: Any = None,
    ) -> None:
        original_init(
            instance,
            project_name,
            experiment_name,
            default_backend=default_backend,
            config=config,
        )
        resolved_config = config or {}
        trainer_config = resolved_config.get("trainer", {})
        final_step = trainer_config.get("total_training_steps")
        if final_step is None:
            final_step = (
                resolved_config.get("actor_rollout_ref", {})
                .get("actor", {})
                .get("optim", {})
                .get("total_training_steps")
            )
        instance._giant_wandb_final_step = final_step
        instance._giant_wandb_finish_on_next_log = bool(
            trainer_config.get("val_only", False)
        )

    def tracking_log(
        instance: Any,
        data: Any,
        step: int,
        backend: Any = None,
    ) -> None:
        original_log(instance, data=data, step=step, backend=backend)
        final_step = getattr(instance, "_giant_wandb_final_step", None)
        is_final_training_log = (
            final_step is not None
            and step >= final_step
            and "training/global_step" in data
        )
        if getattr(instance, "_giant_wandb_finish_on_next_log", False) or (
            is_final_training_log
        ):
            instance._giant_wandb_finish_on_next_log = False
            _finish_tracking_wandb(instance)

    def tracking_del(instance: Any) -> None:
        _finish_tracking_wandb(instance)
        original_del(instance)

    setattr(tracking_log, _WANDB_FINISH_MARKER, True)
    tracking_class.__init__ = tracking_init
    tracking_class.log = tracking_log
    tracking_class.__del__ = tracking_del


_UPSTREAM_TASK_RUNNER = getattr(_main_ppo, "TaskRunner", None) or getattr(
    _main_ppo, "TaskRunnerV1"
)
_runner_metadata = getattr(_UPSTREAM_TASK_RUNNER, "__ray_metadata__", None)
_runner_modified_class = getattr(_runner_metadata, "modified_class", None)
_TASK_RUNNER_BASE = (
    _runner_modified_class.__mro__[1]
    if _runner_modified_class is not None
    else _UPSTREAM_TASK_RUNNER
)


class GiantTaskRunner(_TASK_RUNNER_BASE):
    """VeRL TaskRunner that installs project patches in its Ray process."""

    def run(self, config: Any) -> Any:
        from stager.rl import (
            verl_memory_patch,  # noqa: F401
            verl_vllm_ref_patch,  # noqa: F401
        )

        _install_wandb_tracking_cleanup()
        return super().run(config)


_original_run_ppo = _main_ppo.run_ppo


def run_ppo_with_project_task_runner(
    config: Any, task_runner_class: Any = None
) -> Any:
    if task_runner_class is None or task_runner_class is _UPSTREAM_TASK_RUNNER:
        task_runner_class = ray.remote(num_cpus=1)(GiantTaskRunner)
    return _original_run_ppo(config, task_runner_class=task_runner_class)


setattr(run_ppo_with_project_task_runner, _RUN_PPO_MARKER, True)
_main_ppo.run_ppo = run_ppo_with_project_task_runner
main = _main_ppo.main


if __name__ == "__main__":
    main()
