import json
import time
import threading

from datetime import datetime
from pathlib import Path
class ExperimentMonitor:
    def __init__(self,result_dir="result"):
        self.result_dir = Path(result_dir)
        self.lock = threading.Lock()
    def reset(self):
        self.task_id = None
        self.task_dir = None
        self.trace_file = None
        self.start_time = None
        self.rounds = 0
        self.llm_calls = 0
        self.tool_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_duration = 0.0
        self.tool_duration = 0.0
        self.errors = 0
        self.finished = False
    @staticmethod
    def _timestamp():
        return datetime.now().astimezone().isoformat()
    def _write_event(self,event,**kwargs):
        if self.trace_file is None:
            raise RuntimeError("先调用start_task()")
        data = {
            "timestamp":self._timestamp(),
            "task_id": self.task_id,
            "event": event,
            **kwargs
        }
        with self.lock:
            with self.trace_file.open("a",encoding="utf_8") as f:
                json_data = json.dumps(
                    data,
                    ensure_ascii = False,
                    default = str
                )
                f.write(json_data+'\n')
    def start_task(self,task_id,metadata=None):
        self.reset()
        self.task_id = str(task_id)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.task_dir = self.result_dir/self.task_id/run_id
        self.task_dir.mkdir(parents=True, exist_ok=False)
        self.trace_file = self.task_dir/"traces.jsonl"
        self.start_time = time.perf_counter()
        self._write_event("task_start" , metadata = metadata if metadata is not None else {})
    def record_step(self,round_id,input_data=None,output_data=None,action=None,observation=None):
        self.rounds = max(self.rounds, int(round_id))
        self._write_event(
            "agent_step",
            round_id=round_id,
            input_data=input_data,
            output_data=output_data,
            action=action,
            observation=observation
        )    
    def record_llm_call(self,duration,prompt_tokens=0,completion_tokens=0,model=None,input_data=None,output_data=0):
        self.llm_calls +=1
        self.llm_duration += float(duration)
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        self._write_event("llm_call",model=model,duration=duration,prompt_tokens=prompt_tokens,completion_tokens=completion_tokens,input_data=input_data,output_data=output_data)
    def record_tool_call(self,command,duration,output=None,exit_code=None):
        self.tool_calls += 1
        self.tool_duration += float(duration)
        self._write_event("tool_call",command=command,duration=duration,output=output,exit_code=exit_code)
    def record_error(self,error,location=None):
        self.errors += 1
        error_type = type(error).__name__
        error_message = str(error)
        self._write_event("error",error_type=error_type ,error_message=error_message,location = location)
    def end_task(self,success=None):
        if self.start_time is None:
            raise RuntimeError("任务尚未启动，无法结束")
        if self.finished:
            raise RuntimeError("当前任务已结束")
        end_time = time.perf_counter()
        total_duration = end_time - self.start_time
        metrics = {
        "task_id": self.task_id,
        "rounds": self.rounds,
        "llm_calls": self.llm_calls,
        "prompt_tokens": self.prompt_tokens,
        "completion_tokens": self.completion_tokens,
        "llm_duration": self.llm_duration,
        "tool_calls": self.tool_calls,
        "tool_duration": self.tool_duration,
        "total_duration": total_duration,
        "errors": self.errors,
        "success": success
        }
        self._write_event("task_end",total_duration=total_duration,success=success)
        metrics_file = self.task_dir/"metrics.json"
        with self.lock:
            with metrics_file.open('w' , encoding="utf-8") as f:
                json.dump(metrics,f,ensure_ascii=False,indent=4)
        self.finished = True
        return metrics
    def record_llm_stats(self,api_calls, prompt_tokens,completion_tokens,model=None,duration=0.0):
        self.llm_calls += api_calls
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.llm_duration += duration
        self._write_event("llm_stats",api_calls=api_calls,prompt_tokens=prompt_tokens,completion_tokens=completion_tokens, model=model,duration=duration)

        
