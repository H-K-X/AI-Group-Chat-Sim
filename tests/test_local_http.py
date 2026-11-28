"""Check the installed command with a process-external loopback provider."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread


ROOT = Path(__file__).resolve().parents[1]


def test_cli_can_run_a_frozen_model_with_a_local_http_provider(tmp_path):
    responses = [{"speaker_id": "lin"}, {"text": "小舟，介绍一下这个游戏？", "reply_expected": True},
                 {"text": "这个游戏需要几位成员合作达成目标。"}]
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            index = len(requests)
            requests.append((self.path, request, self.headers.get("Authorization")))
            if index >= len(responses):
                self.send_error(400)
                return
            body = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant",
                    "content": json.dumps(responses[index], ensure_ascii=False)}}]}
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            config = (ROOT / "experiment.example.toml").read_text(encoding="utf-8")
            config = config.replace("rounds = 20", "rounds = 1")
            config = config.replace("https://api.deepseek.com/chat/completions",
                                    f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
            config = config.replace('api_key_env = "GROUP_SIM_API_KEY"\n', "")
            config = config.replace('"models/B0.json"', json.dumps((ROOT / "models/B0.json").as_posix()))
            path = tmp_path / "simulation.toml"
            path.write_text(config, encoding="utf-8")
            output = tmp_path / "results"
            process = subprocess.run([sys.executable, "-X", "utf8", "-m", "group_chat_sim", "run",
                                      "--config", str(path), "--output", str(output)],
                                     cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                                     capture_output=True, text=True, encoding="utf-8", timeout=30)
            assert process.returncode == 0, process.stderr
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert len(requests) == 3
    assert all(path == "/v1/chat/completions" and authorization is None for path, _, authorization in requests)
    summary = json.loads(process.stdout)
    assert summary["tp"] == summary["experiment_messages"] == 1
    assert "这个游戏需要几位成员合作达成目标。" in (output / "transcript.md").read_text(encoding="utf-8")
