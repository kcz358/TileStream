import os

from lmms_engine.utils.tracking import Tracking


class SwanLabTracking(Tracking):
    def __init__(self, project_name, experiment_name, default_backend="console", config=None):
        self._swanlab_run = None
        super().__init__(project_name, experiment_name, default_backend, config)

        import swanlab

        self._swanlab_run = swanlab.init(
            project=os.environ.get("SWANLAB_PROJECT", os.environ.get("SWANLAB_PROJ_NAME", config.project)),
            experiment_name=os.environ.get("SWANLAB_EXP_NAME", config.run_name),
            config=config.to_dict(),
        )

    def log(self, data, step=None):
        self._swanlab_run.log(
            {key: value for key, value in data.items() if not isinstance(value, str)},
            step=step if step is not None else data.get("global_step"),
        )
        super().log(data, step=step)

    def finish(self, state=None, error=None):
        if self._swanlab_run is not None:
            if state is None:
                self._swanlab_run.finish()
            else:
                self._swanlab_run.finish(state=state, error=error)
            self._swanlab_run = None
