import time
import logging
import re
import json
from typing import Dict, Any, List

import tiktoken
from haystack.components.generators import OpenAIGenerator
from haystack.utils import Secret
from haystack.dataclasses import ChatMessage, ChatRole
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.agents import Agent
from haystack_integrations.tools.mcp import MCPToolset, StreamableHttpServerInfo

LOGGER_FILE = f"logs/logs{time.strftime('%Y%m%d-%H%M%S')}.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGGER_FILE, mode='w'), # Logs to file
        logging.StreamHandler()                    # Logs to console
    ]
)

logger = logging.getLogger("direct-eval")

# ==========================================
# GLOBAL VARIABLES
# ==========================================
EVALUATION_RUNS = 1  # Set how many times to run each prompt per agent
OUTPUT_FILE = f'results/evaluation_results_{time.strftime("%Y%m%d-%H%M%S")}.json'

# ------------------------------------------
# 1. Agent Definition
# ------------------------------------------

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def maybe_load_mcp_tools(cfg: Dict[str, Any]) -> list:
    mcp_url = cfg.get("mcp_server")
    mcp_key = cfg.get("mcp_server_api_key")

    if not mcp_url:
        return []

    server_info_kwargs = {"url": mcp_url}
    if mcp_key:
        server_info_kwargs["token"] = Secret.from_token(mcp_key)

    mcp_toolset = MCPToolset(
        server_info=StreamableHttpServerInfo(**server_info_kwargs),
        eager_connect=True,
    )
    mcp_toolset.warm_up()
    return mcp_toolset.tools


class EvalAgent:
    def __init__(self, config_path: str):
        cfg = load_config(config_path)
        self.system_prompt = cfg.get("system_prompt", "You are a helpful AI assistant.")
        self.model_name = cfg["model"]

        tools = maybe_load_mcp_tools(cfg)

        self.generator = OpenAIChatGenerator(
            model=self.model_name,
            api_key=Secret.from_token(cfg["openai_api_key"]),
            timeout=180
        )

        self.agent = Agent(
            chat_generator=self.generator,
            tools=tools or None,
            max_agent_steps=int(cfg.get("max_agent_steps", 10)),
        )
        self.agent.warm_up()

    def run(self, user_message: str) -> Dict[str, Any]:
        messages = [
            ChatMessage.from_system(self.system_prompt),
            ChatMessage.from_user(user_message),
        ]

        result = self.agent.run(messages=messages)
        all_messages: List[ChatMessage] = result["messages"]
        final_text = (all_messages[-1].text or "").strip()

        new_messages = all_messages[len(messages):]
        agent_steps = 0
        tools_used = 0
        total_tokens = 0
        all_tools_called = []

        for msg in new_messages:
            if msg.is_from(role=ChatRole.ASSISTANT):
                agent_steps += 1
                if hasattr(msg, "meta") and "usage" in msg.meta and "total_tokens" in msg.meta["usage"]:
                    total_tokens += msg.meta["usage"]["total_tokens"]
            if msg.is_from(role=ChatRole.TOOL):
                tools_used += 1
                tool_results = msg.tool_call_results
                for tool in tool_results:
                    all_tools_called.append(tool.to_dict())

        return {
            "response": final_text,
            "total_tokens": total_tokens,
            "agent_steps": agent_steps,
            "tools_used": tools_used,
            "all_tools_called": all_tools_called,
        }


# ------------------------------------------
# 2. Evaluation Logic
# ------------------------------------------

def load_prompts(filepath: str) -> List[Dict[str, str]]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        return data.get("prompts", [])


def check_result_exact_match(result: str, expected_results) -> int:
    # Convert to list if it's a single string for backward compatibility
    if isinstance(expected_results, str):
        expected_results = [expected_results]

    clean_result = re.sub(r'\s+', '', result)

    # Loop through all possible acceptable answers
    for expected in expected_results:
        clean_expected = re.sub(r'\s+', '', expected)
        # If any of the expected paths match the result, return 1 (Success)
        if re.search(re.escape(clean_expected), clean_result, re.IGNORECASE):
            return 1

    return 0  # Returns 0 only if NONE of the expected answers match


def check_result_llm_judge(prompt: str, response: str, criteria: str, expected: str = "") -> int:
    judge_cfg = load_config("./config/llm_judge.json")
    judge_prompt = f"""
    You are an impartial evaluator. Evaluate the following AI Response based on the User Prompt and Criteria.

    User Prompt: {prompt}
    Expected Info (if any): {expected}
    Evaluation Criteria: {criteria}
    AI Response: {response}

    Does the AI response successfully fulfill the criteria? 
    Reply ONLY with '1' for Yes, or '0' for No.
    """

    judge_generator = OpenAIGenerator(
        model=judge_cfg.get("model"),
        api_key=Secret.from_token(judge_cfg["openai_api_key"]),
        timeout=180
    )
    try:
        result = judge_generator.run(judge_prompt)
        # Extract the 1 or 0 from the response
        score = int(re.search(r'\d+', result['replies'][0]).group())
        return 1 if score > 0 else 0
    except Exception as e:
        logger.error(f"LLM Judge failed: {e}")
        return 0


def check_result_check_tool(all_tools_called: List[Dict], required_tool: str, required_arg: str) -> int:
    for tool in all_tools_called:
        # Check if the correct tool was called
        if tool.get("origin").get("tool_name") == required_tool:
            # Check if the right arguments were passed
            if required_arg.lower() in str(tool.get("origin").get("arguments", {})).lower():
                return 1
    return 0


def check_result(eval_metrics: Dict, prompt_data: Dict) -> int:
    strategy = prompt_data.get("eval_strategy", "exact_match")
    response = eval_metrics.get("response", "")
    expected = prompt_data.get("expected_result", "")

    if strategy == "exact_match":
        return check_result_exact_match(response, expected)

    elif strategy == "llm_judge":
        return check_result_llm_judge(
            prompt_data.get("prompt", ""),
            response,
            prompt_data.get("eval_criteria", ""),
            expected
        )

    elif strategy == "tool_check":
        return check_result_check_tool(
            eval_metrics.get("all_tools_called", []),
            prompt_data.get("required_tool", ""),
            prompt_data.get("required_argument", "")
        )
    return 0


def calculate_overall_averages(json_data):
    configs = ["baseline", "heuristic", "model_driven"]
    totals = {
        config: {
            "avg_correctness": 0.0,
            "avg_latency_seconds": 0.0,
            "avg_total_tokens": 0.0,
            "avg_agent_steps": 0.0,
            "successful_request_count": 0.0,
            "count": 0
        } for config in configs
    }

    for prompt_data in json_data:
        results = prompt_data.get("results", {})

        for config in configs:
            if config in results:
                averages = results[config].get("averages", {})
                totals[config]["avg_correctness"] += averages.get("avg_correctness", 0.0)
                totals[config]["avg_latency_seconds"] += averages.get("avg_latency_seconds", 0.0)
                totals[config]["avg_total_tokens"] += averages.get("avg_total_tokens", 0.0)
                totals[config]["avg_agent_steps"] += averages.get("avg_agent_steps", 0.0)
                totals[config]["successful_request_count"] += averages.get("successful_request_count", 0.0)
                totals[config]["count"] += 1

    overall_averages = {}
    for config, data in totals.items():
        count = data["count"]
        if count > 0:
            overall_averages[config] = {
                "avg_correctness": data["avg_correctness"] / count,
                "avg_latency_seconds": data["avg_latency_seconds"] / count,
                "avg_total_tokens": data["avg_total_tokens"] / count,
                "avg_agent_steps": data["avg_agent_steps"] / count,
                "successful_request_count": data["successful_request_count"] / count
            }
        else:
            overall_averages[config] = None

    return overall_averages

def main():
    config_paths = {
        "baseline": "config/baseline.json",
        "heuristic": "config/heuristic.json",
        "model_driven": "config/model_driven.json"
    }

    # Initialize all agents
    agents: Dict[str, EvalAgent] = {}
    logger.info("Initializing agents (this includes MCP warm-up)...")
    for name, path in config_paths.items():
        agents[name] = EvalAgent(path)
        logger.info(f"Loaded {name} agent.")

    prompts = load_prompts("prompts/evaluation_prompts.json")
    logger.info(f"Loaded {len(prompts)} prompts. Will run each {EVALUATION_RUNS} times. Starting evaluation...\n")

    all_results = []

    for idx, prompt_data_input in enumerate(prompts, start=1):
        prompt_text = prompt_data_input.get("prompt", "")
        expected_result = prompt_data_input.get("expected_result", "")

        logger.info(f"========== Running Prompt {idx}/{len(prompts)} ==========")
        prompt_data = {
            "prompt_id": idx,
            "prompt_text": prompt_text,
            "results": {}
        }

        for agent_name, agent_instance in agents.items():
            logger.info(f"Evaluating Agent: '{agent_name}' ({EVALUATION_RUNS} runs)")
            agent_runs = []
            total_correctness = 0
            total_latency = 0.0
            total_tokens = 0
            total_steps = 0
            successful_request_count = 0

            for run_idx in range(1, EVALUATION_RUNS + 1):
                logger.info(f"  -> Starting Run {run_idx}/{EVALUATION_RUNS}...")
                start_time = time.perf_counter()

                try:
                    eval_metrics = agent_instance.run(prompt_text)
                    latency = time.perf_counter() - start_time

                    encoding = tiktoken.encoding_for_model("gpt-5-mini")
                    system_token_count = len(encoding.encode(agent_instance.system_prompt))
                    eval_metrics["total_tokens"] = eval_metrics["total_tokens"] - system_token_count
                    eval_metrics["expected_result"] = expected_result
                    eval_metrics["latency_seconds"] = round(latency, 3)
                    eval_metrics["run_id"] = run_idx
                    eval_metrics["response_correctness"] = check_result(eval_metrics, prompt_data_input)
                    agent_runs.append(eval_metrics)

                    # Accumulate for averages
                    total_correctness += eval_metrics["response_correctness"]
                    total_latency += latency
                    total_tokens += eval_metrics["total_tokens"]
                    total_steps += eval_metrics["agent_steps"]
                    successful_request_count += 1

                    logger.info(
                        f"  <- Run {run_idx} DONE in {latency:.2f}s | Steps: {eval_metrics['agent_steps']} | Tokens: {eval_metrics['total_tokens']}")

                except Exception as e:
                    latency = time.perf_counter() - start_time
                    logger.error(f"  <- Run {run_idx} FAILED in {latency:.2f}s | Error: {str(e)}")
                    agent_runs.append({
                        "run_id": run_idx,
                        "error": str(e),
                        "latency_seconds": round(latency, 3)
                    })

            # Calculate averages for this agent on this prompt
            averages = {}
            if successful_request_count > 0:
                averages = {
                    "avg_correctness": round(total_correctness / successful_request_count, 3),
                    "avg_latency_seconds": round(total_latency / successful_request_count, 3),
                    "avg_total_tokens": round(total_tokens / successful_request_count, 1),
                    "avg_agent_steps": round(total_steps / successful_request_count, 1),
                    "successful_request_count": round(successful_request_count / EVALUATION_RUNS, 2)
                }

            # Store the individual runs AND the computed averages in the final JSON
            prompt_data["results"][agent_name] = {
                "runs": agent_runs,
                "averages": averages
            }

        all_results.append(prompt_data)
    total_avg = calculate_overall_averages(all_results)
    file_results = {
        "prompt_results": all_results,
        "total_avg": total_avg
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(file_results, f, indent=4)

    logger.info(f"Evaluation complete. Results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
