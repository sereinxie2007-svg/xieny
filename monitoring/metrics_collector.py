import json
import csv
from pathlib import Path
class MetricsCollector:
    def __init__(self,result_dir='results'):
        self.result_dir = Path(result_dir)
    def load_metrics(self):
        all_metrics = []
        metrics_files = self.result_dir.rglob("metrics.json")
        for file_path in metrics_files:
            with file_path.open("r", encoding="utf-8") as f:
                metrics = json.load(f)
                all_metrics.append(metrics)
        return all_metrics
    def export_csv(self,output_file=None):
        all_metrics = self.load_metrics()
        if not all_metrics:
            print("无metrics.json文件")
            return None
        fieldnames = ["task_id" , "rounds" , "llm_calls" , "prompt_tokens" , "completion_tokens" , "llm_duration" , "tool_calls" , "tool_duration" ,"total_duration" , "errors","success"]
        if output_file is None:
            output_path = self.result_dir / "summary.csv"
        else:
            output_path = Path(output_file)
        output_path.parent.mkdir(parents=True,exist_ok = True)
        with output_path.open('w',encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_metrics)
        print(f"汇总完的路径在{output_path}")
        return output_path
    
