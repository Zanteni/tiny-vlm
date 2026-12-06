"""
Metric sinks. Every caller logs through the Logger interface; which sinks
are active is a config list (`loggers: [console, wandb]`). Non-main ranks
get a NullLogger, so no caller ever checks "am I rank 0?".

W&B on Kaggle: add a Kaggle Secret named WANDB_API_KEY (Add-ons -> Secrets);
scripts/kaggle_setup.py exports it before training.
"""

from abc import ABC, abstractmethod

from ..registry import Registry

LOGGERS: Registry[type["Logger"]] = Registry("logger")


class Logger(ABC):
    @abstractmethod
    def log(self, metrics: dict, step: int): ...

    @abstractmethod
    def log_table(self, name: str, columns: list[str], rows: list[tuple], step: int): ...

    def log_summary(self, metrics: dict):
        """Final scalars for the run (W&B summary); default: just log them."""
        self.log(metrics, step=None)

    def close(self):
        pass


class CompositeLogger(Logger):
    def __init__(self, loggers: list[Logger]):
        self.loggers = loggers

    def log(self, metrics, step):
        for lg in self.loggers:
            lg.log(metrics, step)

    def log_table(self, name, columns, rows, step):
        for lg in self.loggers:
            lg.log_table(name, columns, rows, step)

    def log_summary(self, metrics):
        for lg in self.loggers:
            lg.log_summary(metrics)

    def close(self):
        for lg in self.loggers:
            lg.close()


class NullLogger(CompositeLogger):
    def __init__(self):
        super().__init__([])


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


@LOGGERS.register("console")
class ConsoleLogger(Logger):
    def __init__(self, run_name: str = "", **_):
        self.prefix = f"[{run_name}]"

    def log(self, metrics, step):
        body = "  ".join(f"{k}={_fmt(v)}" for k, v in metrics.items())
        print(f"{self.prefix} step {step}: {body}", flush=True)

    def log_summary(self, metrics):
        print(f"{self.prefix} summary: " + "  ".join(f"{k}={_fmt(v)}" for k, v in metrics.items()), flush=True)

    def log_table(self, name, columns, rows, step):
        print(f"{self.prefix} step {step}: {name}")
        for row in rows:
            print("    " + "  |  ".join(map(str, row)))


@LOGGERS.register("wandb")
class WandbLogger(Logger):
    def __init__(
        self,
        run_name: str = "",
        project: str = "tiny-vlm",
        entity=None,
        config: dict | None = None,
        tags=(),
        job_type: str = "train",
        **_,
    ):
        import wandb  # imported lazily: optional dependency

        self.wandb = wandb
        self.run = wandb.init(
            project=project, entity=entity, name=run_name, config=config, tags=list(tags), job_type=job_type
        )
        self.run.define_metric("step")
        self.run.define_metric("*", step_metric="step")

    def log(self, metrics, step):
        self.run.log({**metrics, "step": step})

    def log_table(self, name, columns, rows, step):
        self.run.log({name: self.wandb.Table(columns=columns, data=[list(r) for r in rows]), "step": step})

    def log_summary(self, metrics):
        self.run.summary.update(metrics)

    def close(self):
        self.run.finish()


def build_logger(names: list[str], **kwargs) -> Logger:
    return CompositeLogger([LOGGERS.build(n, **kwargs) for n in names])
