import copy
import json
import logging
import time
from logging import exception

from contextengine.helpers import call_llm_robust, create_mcp_message, count_tokens
from contextengine.registry import AGENT_TOOLKIT
from simplemultiagent.core.context import planner


class ExecutionTrace:
    def __init__(self,goal:str):
        self.goal = goal
        self.plan = None
        self.steps = []
        self.status = "Initialized"
        self.final_output = None
        self.start_time = time.time()
        logging.info(f"已为目标初始化跟踪器: '{self.goal}'")

    def log_plan(self,plan):
        self.plan = plan
        logging.info(f"计划已记录到跟踪器中。")

    def log_step(self,step_num, agent, planned_input, mcp_output, resolved_input,tokens_in=0, tokens_out=0):
        self.steps.append({
            "step": step_num,
            "agent": agent,
            "planned_input": planned_input,
            "resolved_context": resolved_input,
            "output": mcp_output['content'],
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tokens_saved": max(0, tokens_in - tokens_out) if agent == "Summarizer" else 0
        })
        logging.info(f"步骤 {step_num} ({agent}) 已记录到跟踪器中.")

    def finalize(self, status, final_output=None):
        self.status = status
        self.final_output = final_output
        self.duration = time.time() - self.start_time
        logging.info(f"追踪已完成，状态 '{status}'. 持续时间: {self.duration:.2f}s")


def planer(goal, capabilities, client, generation_model):
    logging.info("规划器已激活。正在分析目标并生成执行计划...")
    system_prompts = f"""
    你是上下文引擎的战略核心。分析用户的高层目标，并制定一个逐步执行计划.

    可用功能
    ---
    {capabilities}
    ---
    结束能力
    
    说明：
    1. 输出必须是一个单一的 JSON 对象。
    2. 该 JSON 对象必须包含一个名为“plan”的键。
    3. “plan”键的值必须是对象列表，其中每个对象代表一个步骤。
    4. 要有策略性。将复杂目标分解为不同的步骤。
    5. 必须使用上下文链。如果某个步骤需要前一步的输入，请使用格式“$$STEP_N_OUTPUT$$”作为值。
    
    示例输出格式:
    {{
      "plan": [
        {{
          "step": 1,
          "agent": "AgentName1",
          "input": {{"param1": "value1"}}
        }},
        {{
          "step": 2,
          "agent": "AgentName2",
          "input": {{"param2": "$$STEP_1_OUTPUT$$"}}
        }}
      ]
    }}
    """
    try:
        plan_json = call_llm_robust(goal, system_prompts, client,generation_model)
        try:
            plan_data = json.loads(plan_json)
        except json.JSONDecodeError as e:
            logging.error(f"规划器解析JSON失败. 解析字符串: {plan_json}")
            raise ValueError(f"Invalid JSON returned by Planner: {e}")
        if isinstance(plan_data, dict) and "plan" in plan_data and isinstance(plan_data["plan"], list):
            plan = plan_data["plan"]
        else:
            logging.error(f"规划器返回的数据不是JSON. 返回: {plan_data}")
            raise ValueError("提取的JSON不符合预期 {{'plan': [...]}} structure.")
        if not plan:
            raise ValueError("生成的计划是空的.")
        logging.info("规划器生成任务成功.")
        return plan
    except exception as e:
        logging.error(e)

def resolve_dependencies(input_params, state):
    resolved_input = copy.deepcopy(input_params)
    def resolve(value):
        if isinstance(value, str) and value.startswith("$$") and value.endswith("$$"):
            key = value[2:-2]
            if key in state:
                logging.info(f"Executor resolved dependency '{key}'.")
                return state[key]
            else:
                raise ValueError(f"依赖错误：引用 {key} 在state中未找到.")
        elif isinstance(value,dict):
            return {k:resolve(v) for k,v in value.items()}
        elif isinstance(value,list):
            return [resolve(v) for v in value]
        return value
    return resolve(resolved_input)

def context_engine(goal, client, pc, index_name, generation_model, embedding_model, namespace_context, namespace_knowledge):
    logging.info(f"--- [Context Engine] 开始新任务 --- 目标: {goal}")
    trace = ExecutionTrace(goal)
    registry = AGENT_TOOLKIT
    try:
        index = pc.index(index_name)
    except Exception as e:
        logging.error(f"Failed to connect to Pinecone index '{index_name}': {e}")
        trace.finalize("Failed during Initialization (Pinecone Connection)")
        return None, trace

    try:
        capabilities = registry.get_capabilities_description()
        plan = planner(goal, capabilities, client=client, generation_model=generation_model)
        trace.log_plan(plan)
    except Exception as e:
        trace.finalize("在规划中产生失败")
        return None, trace

    state = {}

    for step in plan:
        step_num = step.get("step")
        agent_name = step.get("agent")
        planned_input = step.get("input")
        if not all([step_num, agent_name, planned_input is not None]):
            error_message = f"计划中的步骤结构无效: {step}"
            logging.error(f"--- 执行器：致命错误--- {error_message}")
            trace.finalize("执行失败（计划结构无效）")
            return None, trace

        logging.info(f"--- 执行器: 开始步骤 {step_num}: {agent_name} ---")

        try:
            handler = registry.get_handler(
                agent_name,
                client=client,
                index=index,
                generation_model=generation_model,
                embedding_model=embedding_model,
                namespace_context=namespace_context,
                namespace_knowledge=namespace_knowledge
            )
            resolved_input = resolve_dependencies(planned_input, state)
            t_in = count_tokens(str(resolved_input))
            mcp_resolved_input = create_mcp_message("Engine", resolved_input)
            mcp_output = handler(mcp_resolved_input)
            output_data = mcp_output["content"]
            state[f"STEP_{step_num}_OUTPUT"] = output_data
            t_out = count_tokens(str(output_data))
            trace.log_step(step_num, agent_name, planned_input, mcp_output, resolved_input,tokens_input=t_in,tokens_out=t_out)
            logging.info(f"--- Executor: Step {step_num} completed. ---")
        except Exception as e:
            error_message = f"Execution failed at step {step_num} ({agent_name}): {e}"
            logging.error(f"--- Executor: FATAL ERROR --- {error_message}")
            trace.finalize(f"Failed at Step {step_num}")
            return None, trace

    final_output = state.get(f"STEP_{len(plan)}_OUTPUT")
    trace.finalize("Success", final_output)
    logging.info("--- [Context Engine] Task Complete ---")
    return final_output, trace
