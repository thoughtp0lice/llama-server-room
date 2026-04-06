import atexit
import collections
import logging
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import fire
import huggingface_hub
import requests
from config.macros import Macros
from custom_logging.basic_logging import setup_logger_basic
from transformers import AutoTokenizer

from .base_llm import BaseLLM

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_PIPE_TAIL_LINES = 20


class ModelInfo(TypedDict):
    repo: str
    tokenizer: str
    file: list[str]
    model_type: NotRequired[str]
    end_thinking_token: NotRequired[str]
    model_tag: NotRequired[str]
    quant_type: NotRequired[str]
    thinking: NotRequired[bool]
    extra_tag: NotRequired[str]
    extra_server_args: NotRequired[str]


MODEL_MAP: dict[str, dict[str, dict[str, ModelInfo]]] = {
    "gpt-oss": {
        "120b": {
            "q8_0": {
                "repo": "bartowski/openai_gpt-oss-120b-GGUF",
                "tokenizer": "openai/gpt-oss-20b",
                "file": [
                    "openai_gpt-oss-120b-Q8_0/openai_gpt-oss-120b-Q8_0-00001-of-00002.gguf",
                    "openai_gpt-oss-120b-Q8_0/openai_gpt-oss-120b-Q8_0-00002-of-00002.gguf",
                ],
                "end_thinking_token": "<|channel|>final<|message|>",
            },
            "q4_k_m": {
                "repo": "bartowski/openai_gpt-oss-120b-GGUF",
                "tokenizer": "openai/gpt-oss-20b",
                "file": [
                    "openai_gpt-oss-120b-Q4_K_M/openai_gpt-oss-120b-Q4_K_M-00001-of-00002.gguf",
                    "openai_gpt-oss-120b-Q4_K_M/openai_gpt-oss-120b-Q4_K_M-00002-of-00002.gguf",
                ],
                "end_thinking_token": "<|channel|>final<|message|>",
            },
        },
        "20b": {
            "q8_0": {
                "repo": "bartowski/openai_gpt-oss-20b-GGUF",
                "tokenizer": "openai/gpt-oss-20b",
                "file": [
                    "openai_gpt-oss-20b-Q8_0.gguf",
                ],
                "end_thinking_token": "<|channel|>final<|message|>",
            },
            "q4_k_m": {
                "repo": "bartowski/openai_gpt-oss-20b-GGUF",
                "tokenizer": "openai/gpt-oss-20b",
                "file": [
                    "openai_gpt-oss-20b-Q4_K_M.gguf",
                ],
                "end_thinking_token": "<|channel|>final<|message|>",
            },
        },
    },
    "qwen3": {
        "32b": {
            "q8_0": {
                "repo": "Qwen/Qwen3-32B-GGUF",
                "tokenizer": "Qwen/Qwen3-0.6B",
                "file": ["Qwen3-32B-Q8_0.gguf"],
                "end_thinking_token": "</think>",
            },
            "q4_k_m": {
                "repo": "Qwen/Qwen3-32B-GGUF",
                "tokenizer": "Qwen/Qwen3-0.6B",
                "file": ["Qwen3-32B-Q4_K_M.gguf"],
                "end_thinking_token": "</think>",
            },
        },
        "14b": {
            "q8_0": {
                "repo": "Qwen/Qwen3-14B-GGUF",
                "tokenizer": "Qwen/Qwen3-0.6B",
                "file": ["Qwen3-14B-Q8_0.gguf"],
                "end_thinking_token": "</think>",
            },
            "q4_k_m": {
                "repo": "Qwen/Qwen3-14B-GGUF",
                "tokenizer": "Qwen/Qwen3-0.6B",
                "file": ["Qwen3-14B-Q4_K_M.gguf"],
                "end_thinking_token": "</think>",
            },
        },
        "8b": {
            "q8_0": {
                "repo": "Qwen/Qwen3-8B-GGUF",
                "tokenizer": "Qwen/Qwen3-0.6B",
                "file": ["Qwen3-8B-Q8_0.gguf"],
                "end_thinking_token": "</think>",
            },
            "q4_k_m": {
                "repo": "Qwen/Qwen3-8B-GGUF",
                "tokenizer": "Qwen/Qwen3-0.6B",
                "file": ["Qwen3-8B-Q4_K_M.gguf"],
                "end_thinking_token": "</think>",
            },
        },
        "0.6b": {
            "q8_0": {
                "repo": "Qwen/Qwen3-0.6B-GGUF",
                "tokenizer": "Qwen/Qwen3-0.6B",
                "file": ["Qwen3-0.6B-Q8_0.gguf"],
                "end_thinking_token": "</think>",
            },
        },
    },
    "qwen3.5": {
        "35b-a3b": {
            "q4_k_m": {
                "repo": "bartowski/Qwen_Qwen3.5-35B-A3B-GGUF",
                "tokenizer": "Qwen/Qwen3.5-35B-A3B",
                "file": ["Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf"],
                "end_thinking_token": "</think>",
            },
            "q8_0": {
                "repo": "bartowski/Qwen_Qwen3.5-35B-A3B-GGUF",
                "tokenizer": "Qwen/Qwen3.5-35B-A3B",
                "file": ["Qwen_Qwen3.5-35B-A3B-Q8_0.gguf"],
                "end_thinking_token": "</think>",
            },
        },
        "122b-a10b": {
            "q4_k_m": {
                "repo": "bartowski/Qwen_Qwen3.5-122B-A10B-GGUF",
                "tokenizer": "Qwen/Qwen3.5-35B-A3B",
                "file": [
                    "Qwen_Qwen3.5-122B-A10B-Q4_K_M/Qwen_Qwen3.5-122B-A10B-Q4_K_M-00001-of-00002.gguf",
                    "Qwen_Qwen3.5-122B-A10B-Q4_K_M/Qwen_Qwen3.5-122B-A10B-Q4_K_M-00002-of-00002.gguf",
                ],
                "end_thinking_token": "</think>",
            }
        },
        "27b": {
            "q4_k_m": {
                "repo": "bartowski/Qwen_Qwen3.5-27B-GGUF",
                "tokenizer": "Qwen/Qwen3.5-27B",
                "file": ["Qwen_Qwen3.5-27B-Q4_K_M.gguf"],
                "end_thinking_token": "</think>",
            },
        },
    },
    "phi4": {
        "14b": {
            "q8_0": {
                "repo": "microsoft/phi-4-gguf",
                "tokenizer": "microsoft/phi-4",
                "file": ["phi-4-Q8_0.gguf"],
            }
        }
    },
    "glm-4.7": {
        "flash": {
            "q8_0": {
                "repo": "bartowski/zai-org_GLM-4.7-Flash-GGUF",
                "tokenizer": "zai-org/GLM-4.7-Flash",
                "file": ["zai-org_GLM-4.7-Flash-Q8_0.gguf"],
            },
            "q4_k_m": {
                "repo": "bartowski/zai-org_GLM-4.7-Flash-GGUF",
                "tokenizer": "zai-org/GLM-4.7-Flash",
                "file": ["zai-org_GLM-4.7-Flash-Q4_K_M.gguf"],
            },
        },
    },
    "devstral-small-2": {
        "24b": {
            "q4_k_m": {
                "repo": "bartowski/mistralai_Devstral-Small-2-24B-Instruct-2512-GGUF",
                "tokenizer": "mistralai/Devstral-Small-2-24B-Instruct-2512",
                "file": ["mistralai_Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf"],
            },
            "q8_0": {
                "repo": "bartowski/mistralai_Devstral-Small-2-24B-Instruct-2512-GGUF",
                "tokenizer": "mistralai/Devstral-Small-2-24B-Instruct-2512",
                "file": ["mistralai_Devstral-Small-2-24B-Instruct-2512-Q8_0.gguf"],
            },
        }
    },
    "sera": {
        "32b": {
            "q4_k_m": {
                "repo": "mradermacher/SERA-32B-GGUF",
                "tokenizer": "allenai/SERA-8B",
                "file": ["SERA-32B.Q4_K_M.gguf"],
            },
            "q8_0": {
                "repo": "mradermacher/SERA-32B-GGUF",
                "tokenizer": "allenai/SERA-8B",
                "file": ["SERA-32B.Q8_0.gguf"],
            },
        },
        "14b": {
            "q4_k_m": {
                "repo": "n/a",
                "tokenizer": "allenai/SERA-14B",
                "file": ["n/a"],
            },
            "q8_0": {
                "repo": "n/a",
                "tokenizer": "allenai/SERA-14B",
                "file": ["n/a"],
            },
        },
    },
    "olmo3": {
        "7b": {
            "q8_0": {
                "repo": "unsloth/Olmo-3-7B-Instruct-GGUF",
                "tokenizer": "allenai/Olmo-3-7B-Instruct",
                "file": ["Olmo-3-7B-Instruct-Q8_0.gguf"],
                "extra_server_args": "--no-jinja --chat-template chatml",
            },
            "q4_k_m": {
                "repo": "unsloth/Olmo-3-7B-Instruct-GGUF",
                "tokenizer": "allenai/Olmo-3-7B-Instruct",
                "file": ["Olmo-3-7B-Instruct-Q4_K_M.gguf"],
                "extra_server_args": "--no-jinja --chat-template chatml",
            },
        }
    },
    "olmo3.1": {
        "32b.instruct.sft": {
            "q8_0": {
                "repo": "n/a",
                "tokenizer": "allenai/Olmo-3.1-32B-Instruct-SFT",
                "file": ["n/a"],
                "extra_server_args": "--no-jinja --chat-template chatml",
            },
            "q4_k_m": {
                "repo": "n/a",
                "tokenizer": "allenai/Olmo-3.1-32B-Instruct-SFT",
                "file": ["n/a"],
                "extra_server_args": "--no-jinja --chat-template chatml",
            },
        },
        "32b.instruct.dpo": {
            "q8_0": {
                "repo": "n/a",
                "tokenizer": "allenai/Olmo-3.1-32B-Instruct-DPO",
                "file": ["n/a"],
                "extra_server_args": "--no-jinja --chat-template chatml",
            },
            "q4_k_m": {
                "repo": "n/a",
                "tokenizer": "allenai/Olmo-3.1-32B-Instruct-DPO",
                "file": ["n/a"],
                "extra_server_args": "--no-jinja --chat-template chatml",
            },
        },
        "32b.instruct": {
            "q8_0": {
                "repo": "n/a",
                "tokenizer": "allenai/Olmo-3.1-32B-Instruct",
                "file": ["n/a"],
                "extra_server_args": "--no-jinja --chat-template chatml",
            },
            "q4_k_m": {
                "repo": "bartowski/allenai_Olmo-3.1-32B-Instruct-GGUF",
                "tokenizer": "allenai/Olmo-3.1-32B-Instruct",
                "file": ["allenai_Olmo-3.1-32B-Instruct-Q4_K_M.gguf"],
                "extra_server_args": "--no-jinja --chat-template chatml",
            },
        },
    },
    "nemotron-3-nano": {
        "30b": {
            "q4_k_m": {
                "repo": "unsloth/Nemotron-3-Nano-30B-A3B-GGUF",
                "tokenizer": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                "file": ["Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf"],
            }
        }
    },
    "granite-4.0": {
        "32b": {
            "q4_k_m": {
                "repo": "unsloth/granite-4.0-h-small-GGUF",
                "tokenizer": "ibm-granite/granite-4.0-h-small",
                "file": ["granite-4.0-h-small-Q4_K_M.gguf"],
            }
        }
    },
}


def _is_port_available(port: int) -> bool:
    """Check if a port is available for binding."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _find_available_port(start_port: int = 8080, max_attempts: int = 100) -> int:
    """Find an available port starting from start_port."""
    for port in range(start_port, start_port + max_attempts):
        if _is_port_available(port):
            return port
    raise RuntimeError(
        f"Could not find available port in range {start_port}-{start_port + max_attempts}"
    )


class LlamaCppLLM(BaseLLM):
    def __init__(
        self,
        model: str,
        gguf_dir: str,
        gpu_layers: int | None,
        context_size: int,
        reasoning_budget: int | None = None,
        extra_server_args: str | None = None,
    ):
        super().__init__(model)
        model_info = self.get_model_info(model)
        tokenizer_name = model_info["tokenizer"]
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        assert (
            hasattr(self._tokenizer, "apply_chat_template")
            and self._tokenizer.chat_template is not None
        ), f"{tokenizer_name} cannot apply chat template"
        assert "thinking" in model_info
        self._enable_thinking: bool = model_info["thinking"]
        self._end_thinking_token: str | None = model_info.get("end_thinking_token")
        self._reasoning_budget: int | None = reasoning_budget

        # llama server setup - find available port
        self._port = _find_available_port()
        logger.info(f"Using port {self._port} for llama-server")

        model_path = self.get_model_path(model, gguf_dir)
        llama_cmd = [
            "llama-server",
            "-m",
            str(model_path),
            "-c",
            str(context_size),
            "--port",
            str(self._port),
        ]
        if gpu_layers is not None:
            llama_cmd += ["-ngl", str(gpu_layers)]
        # Append model-specific extra args from MODEL_MAP
        if "extra_server_args" in model_info:
            llama_cmd += model_info["extra_server_args"].split()
        # Append extra args from constructor parameter
        if extra_server_args:
            llama_cmd += extra_server_args.split()
        logger.debug(llama_cmd)
        self._llama_cmd = llama_cmd
        self._base_url = f"http://localhost:{self._port}/"
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=_PIPE_TAIL_LINES)
        self._stdout_lines: collections.deque[str] = collections.deque(maxlen=_PIPE_TAIL_LINES)
        self._stderr_thread: threading.Thread | None = None
        self._stdout_thread: threading.Thread | None = None

        self._start_server()
        atexit.register(self._ensure_cleanup)

    def _drain_pipe(self, pipe: Any, buf: collections.deque) -> None:
        for raw_line in pipe:
            buf.append(raw_line.decode("utf-8", errors="replace").rstrip())

    def _start_server(self) -> None:
        self._stderr_lines.clear()
        self._stdout_lines.clear()
        self._proc = subprocess.Popen(
            self._llama_cmd,
            preexec_fn=os.setsid,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_pipe, args=(self._proc.stderr, self._stderr_lines), daemon=True
        )
        self._stdout_thread = threading.Thread(
            target=self._drain_pipe, args=(self._proc.stdout, self._stdout_lines), daemon=True
        )
        self._stderr_thread.start()
        self._stdout_thread.start()

        done = False
        while not done:
            time.sleep(5)
            self._proc.poll()
            if self._proc.returncode is not None:
                stderr_tail = "\n".join(self._stderr_lines)
                raise ChildProcessError(
                    f"llama-server exited unexpectedly (exit code {self._proc.returncode}):\n{stderr_tail}"
                )
            logger.info(f"waiting for model to load on port {self._port}")
            try:
                res = requests.get(f"{self._base_url}health", timeout=2)
                done = res.status_code == 200
            except requests.exceptions.RequestException:
                pass

    def _restart_server(self) -> None:
        logger.warning("Restarting llama-server...")
        self._kill_process()
        # Wait for drain threads to finish (pipe closed on process exit)
        if self._stderr_thread:
            self._stderr_thread.join(timeout=5)
        if self._stdout_thread:
            self._stdout_thread.join(timeout=5)
        self._start_server()

    def _post_completion_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                return self._post_completion(payload)
            except requests.exceptions.ConnectionError as e:
                last_exc = e
                stdout_tail = "\n".join(self._stdout_lines)
                stderr_tail = "\n".join(self._stderr_lines)
                logger.warning(
                    f"Connection error on attempt {attempt + 1}/{_MAX_RETRIES}: {e}\n"
                    f"stdout tail:\n{stdout_tail}\nstderr tail:\n{stderr_tail}"
                )
                if attempt < _MAX_RETRIES - 1:
                    self._restart_server()
        stdout_tail = "\n".join(self._stdout_lines)
        stderr_tail = "\n".join(self._stderr_lines)
        raise RuntimeError(
            f"llama-server failed after {_MAX_RETRIES} retries: {last_exc}\n"
            f"stdout tail:\n{stdout_tail}\nstderr tail:\n{stderr_tail}"
        ) from last_exc

    def _post_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(
            f"{self._base_url}completion",
            json=payload,
            headers={"Content-Type": "application/json"},
        )
        response.raise_for_status()
        return response.json()

    def _generate_with_reasoning_budget(
        self,
        prompt: str,
        base_payload: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Generate with a capped thinking phase.

        Runs generation with n_predict=reasoning_budget. If the end-thinking
        token is not present in the output, injects it and runs a second
        unconstrained generation to produce the answer.

        Returns (text, completion_probabilities) spanning both phases.
        """
        phase1_result = self._post_completion_with_retry(
            {**base_payload, "n_predict": self._reasoning_budget}
        )
        phase1_text = phase1_result["content"]
        phase1_probs = phase1_result["completion_probabilities"]

        generation_finished = phase1_result["stop_type"] != "limit"
        if generation_finished:
            return phase1_text, phase1_probs

        # Thinking was cut off by n_predict — inject end token and generate the answer
        end_thinking = (
            f"\n{self._end_thinking_token}"
            if self._end_thinking_token not in phase1_text
            else ""
        )
        phase2_payload = {
            **base_payload,
            "prompt": prompt + phase1_text + end_thinking,
        }
        phase2_payload.pop("n_predict", None)
        phase2_result = self._post_completion_with_retry(phase2_payload)
        phase2_text = phase2_result.get("content", "")
        phase2_probs = phase2_result["completion_probabilities"]
        return (
            phase1_text + end_thinking + phase2_text,
            phase1_probs + phase2_probs,
        )

    def query(
        self,
        chat: list[dict[str, str]],
        sample_size: int,
        options: dict[str, Any],
    ) -> tuple[list[str], dict[str, Any]]:
        prompt = self._apply_template(chat)
        base_payload = {
            "prompt": prompt,
            "cache_prompt": True,
            "n_probs": 1,
            "seed": 123,
            **options,
        }
        logger.debug(base_payload)
        completions = []
        perplexity = []
        for _ in range(sample_size):
            try:
                if (
                    self._reasoning_budget is not None
                    and self._end_thinking_token is not None
                ):
                    all_text, all_probs = self._generate_with_reasoning_budget(
                        prompt, base_payload
                    )
                else:
                    result = self._post_completion_with_retry(base_payload)
                    all_text = result.get("content", "")
                    all_probs = result["completion_probabilities"]

                local_perplexity_sum = sum(p["logprob"] for p in all_probs)
                perplexity.append(-local_perplexity_sum / len(all_probs))
                completions.append(all_text.strip())
            except requests.exceptions.HTTPError:
                completions.append("// failed")
                perplexity.append(404)

        return completions, {"perplexity": perplexity}

    def _apply_template(self, chat: list[dict[str, str]]):
        return self._tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self._enable_thinking,
        )

    def _ensure_cleanup(self) -> None:
        """
        Called by atexit to guarantee the subprocess is killed.
        """
        if self._proc and self._proc.poll() is None:
            self._kill_process()

    def _kill_process(self, timeout: float = 5.0) -> None:
        """
        Attempt a graceful shutdown; fall back to SIGKILL if it stalls.
        """
        if self._proc is None:
            return

        try:
            # Send SIGTERM to the process group
            os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            self._proc.wait(timeout=timeout)
            logger.info(f"[LlamaServer] Graceful shutdown (pid={self._proc.pid})")
        except subprocess.TimeoutExpired:
            # Force kill
            os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
            self._proc.wait()
            logger.info(f"[LlamaServer] Force‑killed (pid={self._proc.pid})")

        self._proc = None

    def close(self) -> None:
        """
        Stop the server and clean up resources.
        """
        self._ensure_cleanup()

    def __del__(self) -> None:  # pragma: no cover
        # __del__ is called at arbitrary times; the atexit handler covers most
        # cases, but we call close() anyway for immediate cleanup if the object
        # goes out of scope early.
        try:
            self.close()
        except Exception:
            # Suppress all exceptions; __del__ should never crash the interpreter.
            pass

    @staticmethod
    def perplexity(
        model_name: str, gguf_dir: str, chat_in: list[dict[str, str]], llm_out: str
    ) -> str:
        tokenizer_name = LlamaCppLLM.get_model_info(model_name)["tokenizer"]
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        prompt = tokenizer.apply_chat_template(
            chat_in, tokenize=False, add_generation_prompt=True
        )
        prompt += llm_out
        token_count = len(tokenizer(prompt)["input_ids"])
        with tempfile.NamedTemporaryFile("w", delete_on_close=False) as prompt_file:
            prompt_file.write(prompt)
            prompt_file.close()

            model_path = LlamaCppLLM.get_model_path(model_name, gguf_dir)
            perplexity_out = subprocess.run(
                [
                    "llama-perplexity",
                    "-m",
                    model_path,
                    "-f",
                    prompt_file.name,
                    "-c",
                    str(token_count // 2),
                ],
                capture_output=True,
            )
        return perplexity_out.stdout.decode() + perplexity_out.stderr.decode()

    @staticmethod
    def get_model_path(model_name: str, gguf_dir: str) -> Path:
        model_info_dict = LlamaCppLLM.get_model_info(model_name)
        assert (
            "model_tag" in model_info_dict
            and "quant_type" in model_info_dict
            and "model_type" in model_info_dict
        )
        file_name = f"{model_info_dict['model_type']}-{model_info_dict['model_tag']}-{model_info_dict['quant_type']}"
        if "extra_tag" in model_info_dict:
            file_name += file_name + f"@{model_info_dict['extra_tag']}"

        return (
            Path(gguf_dir)
            / model_info_dict["model_type"]
            / model_info_dict["model_tag"]
            / f"{file_name}.gguf"
        )

    @staticmethod
    def get_model_info(
        model_name: str,
    ) -> ModelInfo:
        model_name = model_name.split("$")[0]
        model_type = model_name.split(":")[0]
        thinking_type = False
        if model_type.endswith("-thinking"):
            thinking_type = True
            model_type = model_type[: -len("-thinking")]
        if "@" in model_name:
            quant_type, extra_tag = model_name.split("-")[-1].split("@")
        else:
            quant_type = model_name.split("-")[-1]
            extra_tag = None
        model_tag = model_name.split(":")[1][: -len(quant_type) - 1]
        model_info_dict: ModelInfo = MODEL_MAP[model_type][model_tag][quant_type]
        model_info_dict.update(
            {
                "model_type": model_type,
                "model_tag": model_tag,
                "quant_type": quant_type,
                "thinking": thinking_type,
            }
        )
        if extra_tag:
            model_info_dict.update({"extra_tag": extra_tag})

        return model_info_dict

    @staticmethod
    def download_model_gguf(model_name: str, gguf_dir: str):
        model_info_dict = LlamaCppLLM.get_model_info(model_name)
        save_path = LlamaCppLLM.get_model_path(model_name, gguf_dir)

        if not os.path.isfile(save_path):
            if len(model_info_dict["file"]) == 1:
                huggingface_hub.hf_hub_download(
                    repo_id=model_info_dict["repo"],
                    filename=model_info_dict["file"][0],
                    local_dir=save_path.parent,
                )
                shutil.move(save_path.parent / model_info_dict["file"][0], save_path)
            else:
                for file_name in model_info_dict["file"]:
                    huggingface_hub.hf_hub_download(
                        repo_id=model_info_dict["repo"],
                        filename=file_name,
                        local_dir=save_path.parent,
                    )
                subprocess.run(
                    [
                        "llama-gguf-split",
                        "--merge",
                        str(save_path.parent / model_info_dict["file"][0]),
                        str(save_path),
                    ],
                )
        else:
            logger.info(f"{save_path} exists")

    @staticmethod
    def have_model(model_name: str) -> bool:
        """Return True if model_name is in the LLM registry."""
        model_type = model_name.split(":")[0]
        if model_type.endswith("-thinking"):
            model_type = model_type[: -len("-thinking")]
        return model_type in MODEL_MAP

    @staticmethod
    def get_gguf_info(model_name: str, gguf_dir: str, field: str) -> str:
        """
        Return requested model info for shell script consumption.

        Args:
            model_name: Model identifier (e.g., "qwen3:14b-q8_0")
            gguf_dir: Directory to store GGUF files
            field: One of: model_type, model_tag, quant_type, output_path, has_repo
        """
        info = LlamaCppLLM.get_model_info(model_name)

        if field in info:
            return str(info[field])
        elif field == "output_path":
            return str(LlamaCppLLM.get_model_path(model_name, gguf_dir))
        elif field == "has_repo":
            has_repo = "repo" in info and info.get("repo") != "n/a"
            has_file = "file" in info and info.get("file")[0] != "n/a"
            return "true" if (has_repo and has_file) else "false"
        else:
            raise ValueError(
                f"Unknown field: {field}. Valid: model_type, model_tag, quant_type, output_path, has_repo"
            )


if __name__ == "__main__":
    setup_logger_basic(logging.DEBUG, Macros.work_dir / "log.txt")
    fire.Fire(LlamaCppLLM)
