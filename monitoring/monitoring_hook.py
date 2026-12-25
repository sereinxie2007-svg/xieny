from sweagent.agent.hooks.abstract import AbstractAgentHook
from monitoring.monitor import ExperimentMonitor

class MonitoringHook(AbstractAgentHook):
    def __init__(self, task_id="unknown", result_dir="results"):
        super().__init__()
        self.task_id = str(task_id)
        self.monitor = ExperimentMonitor(result_dir)
        self.agent = None
        self.previous_stats = None
        self.round_id = 0
        self.previous_llm_duration = 0.0
    def on_init(self, agent):
        self.agent = agent
        self.previous_stats = agent.model.stats.model_copy(deep=True)
        self.previous_llm_duration = getattr(agent.model,"_llm_duration",0.0)
    def on_run_start(self):
        self.round_id = 0
        self.previous_stats = self.agent.model.stats.model_copy(
            deep=True
        )
        self.previous_llm_duration = getattr(self.agent.model,"_llm_duration",0.0)
        self.monitor.start_task(
            task_id=self.task_id,
            metadata={
                "model": getattr(
                    self.agent.model.config,
                    "name",
                    "unknown"
                )
            }
        )
    def on_step_start(self):
        self.round_id += 1
    def on_step_done(self, step, info):
        current_stats = self.agent.model.stats
        stats_delta = current_stats - self.previous_stats
        delta = stats_delta.model_dump()
        api_calls = delta["api_calls"]
        prompt_tokens = delta["tokens_sent"]
        completion_tokens = delta["tokens_received"]
        model_name = getattr(
            self.agent.model.config,
            "name",
            "unknown"
        )
        current_llm_duration = getattr(self.agent.model,"_llm_duration",0.0)

        llm_duration_delta = (
            current_llm_duration - self.previous_llm_duration
        )

        if api_calls > 0 or llm_duration_delta > 0:
            self.monitor.record_llm_stats(
                api_calls=api_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model_name,
            duration=llm_duration_delta
            )

        self.previous_llm_duration = current_llm_duration
        self.previous_stats = current_stats.model_copy(
            deep=True
        )
        self.monitor.record_step(
            round_id=self.round_id,
            input_data=step.query,
            output_data=step.output,
            action=step.action,
            observation=step.observation
        )
    def on_action_executed(self, step):
        duration = getattr(
            step,
            "execution_time",
            0.0
        )
        self.monitor.record_tool_call(
            command=step.action,
            duration=duration,
            output=step.observation
        )
    def on_run_done(self, trajectory, info):
        self.monitor.end_task(success=None)
