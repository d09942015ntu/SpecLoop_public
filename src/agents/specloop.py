import time
from copy import deepcopy
import os
import dataclasses
from typing import Any, Dict
from typing import List, Optional, Literal

import langchain
from langchain.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from .rtl2spec_prompt import rtl2spec_system_prompts, rtl2spec_verification_prompt
from .langchain_callback import  TokenUsageLogger, PromptResponseLogger, VerboseCallbackHandler, AgentDiagnosticsHandler
#from .langchain_openrouter import OpenRouterFunctionsAgent, OPENROUTER_FUNCTIONS
from .specloop_tools import  run_spec_verification, build_tool, EnumUseRAG, EnumAgent, EnumFeedback
from .spec_parser import parse_spec

langchain.debug = True

MessageRole = Literal["system", "user", "assistant"]


@dataclasses.dataclass()
class Message():
    role: MessageRole
    content: str



#logger = logging.getLogger("llm_tokens")
#logger.setLevel(logging.INFO)



class SpecLoopAgent():
    """
    TODO
    The `self.agent.invoke=usually take very long time.
    However, we are not sure how it is `dead` or it is still running.
    Please conduct the following things.
    First, analyze which part will be most likely dead.
    Second, create any profiling to show which part is currently running, for debugging purpose.
    Please show any diagnosis message as possible.
    Then, based on these message, an engineer could detect which part is dead and fix it.
    """

    def __init__(
            self,
            model_name: str,
            temperature: int = 0.4,
            memory_key: str = None,
            use_rag:  EnumUseRAG = EnumUseRAG.NO_RAG,
            use_agent:  EnumAgent = EnumAgent.NON_AGENTIC_LOOP,
            use_feedback:  EnumFeedback = EnumFeedback.NO_FEEDBACK,
            max_repetition: int=1,
            seed: int=0,
            loop_prompt: str = "2-multistep",
            max_tokens: int = 32000,
            log_dir: Optional[str] = None,
    ):
        if use_agent == EnumAgent.NON_AGENTIC_LOOP:
            assert use_rag == EnumUseRAG.NO_RAG, "you should not use RAG for non-agentic mode."

        assert loop_prompt in rtl2spec_verification_prompt, \
            f"Invalid verification_prompt_key: {loop_prompt}. " \
            f"Must be one of {list(rtl2spec_verification_prompt.keys())}"

        self.seed = seed
        self.use_rag = use_rag
        self.use_agent = use_agent
        self.use_feedback = use_feedback
        self.max_repetition = max_repetition
        self.loop_prompt = loop_prompt

        self.max_agent_iters = 15

        self.token_usage_logger = TokenUsageLogger("openrouter")
        self.prompt_response_logger = PromptResponseLogger("openrouter")
        self.verbose_callback = VerboseCallbackHandler()
        self.diagnostics_handler = AgentDiagnosticsHandler(log_dir=log_dir)

        self.llm = ChatOpenAI(model=model_name,
                              temperature=temperature,
                              max_tokens=max_tokens,
                              timeout=3600,
                              max_retries=3,
                              api_key=os.environ.get("OPENROUTER_API_KEY"),
                              base_url="https://openrouter.ai/api/v1",
                              callbacks=[self.token_usage_logger, self.prompt_response_logger, self.verbose_callback]
        )


        self.system_message = SystemMessage(content=rtl2spec_system_prompts["3-multistep"])
        self.tools, self.tool_manager = build_tool(use_rag, use_agent, use_feedback, model_name, max_tokens=max_tokens)

        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
        )

    def set_test_suite(self, test_suite):
        self.token_usage_logger.set_test_suite(test_suite)
        self.prompt_response_logger.set_test_suite(test_suite)
        self.tool_manager.set_test_suite(test_suite)


    def generate_or_update_chat_message(self, messages: list, message_info: dict) -> None:

        if self.use_feedback:
            prompt_for_verification_fails = rtl2spec_verification_prompt[self.loop_prompt]
        else:
            prompt_for_verification_fails = rtl2spec_verification_prompt["0-no-feedback"]


        if len(messages) == 0:
            if self.use_rag == EnumUseRAG.NO_RAG:
                rag_message = ""
            elif self.use_rag == EnumUseRAG.FORCED_RAG:
                rag_message = "Before generating the spec, always run the rag_query tool to retrieve similar RTL code examples and their specifications for reference.\n"
            elif self.use_rag == EnumUseRAG.CONFID_RAG:
                rag_message = "Before generating the spec, assess your confidence. If not confident in directly producing an accurate spec, run the rag_query tool to retrieve similar RTL code examples and their specifications for reference.\n"
            else:
                assert False, f"Invalid use_rag: {self.use_rag}"

            if self.use_agent == EnumAgent.FORCED_AGENTIC_LOOP:
                firstround_verification_message = \
f"""After generating the spec, 
always run the spec_verification tool to verify the correctness of spec via RTL reconstruction and equivalent checking. 
You may run spec_verification up to {self.max_repetition} times in total.\n

**Instructions for `spec_verification`**:

{prompt_for_verification_fails}
"""
            elif self.use_agent == EnumAgent.CONFD_AGENTIC_LOOP and self.use_feedback == EnumFeedback.FEEDBACK:
                    firstround_verification_message = \
f"""After generating the spec, 
assess your confidence. 
If not confident in directly producing an accurate spec, 
run the spec_verification tool to verify the correctness of spec via RTL reconstruction and equivalent checking. 
You may run spec_verification up to {self.max_repetition} times in total.\n

**Instructions for `spec_verification`**:

{prompt_for_verification_fails}
"""

            elif self.use_agent == EnumAgent.SCONFD_AGENTIC_LOOP and self.use_feedback == EnumFeedback.FEEDBACK:
                    firstround_verification_message = \
f"""After generating the spec, score your confidence (0–10) using these criteria:

1. **Completeness** (0–2): Does the spec cover all ports, registers, and wires?
2. **Behavioral Accuracy** (0–3): Are all logic blocks (combinational, sequential, FSMs) correctly described, including reset and edge cases?
3. **Timing & Control** (0–2): Are cycle-level timing, pipelines, handshaking, and state transitions correct?
4. **Reconstructability** (0–2): Could another engineer reconstruct equivalent RTL from this spec alone without guessing?
5. **Complexity Risk** (0–1): Is the design simple enough to be confident? Score 0 for complex designs unless very certain.

Sum the scores. If score == 10, output the final spec. 
Otherwise, run the spec_verification tool to verify the correctness of spec via RTL reconstruction and equivalent checking. 
You may run spec_verification up to {self.max_repetition} times in total.\n

**Instructions for `spec_verification`**:

{prompt_for_verification_fails}
"""
            else:
                firstround_verification_message = f"After the spec has been generated, output the final spec and terminate the iteration.\n"

            #end_agentic_msg = ""
            #if use_agentloop in [EnumUseAgentLoop.NO_LOOP_AGENTIC, EnumUseAgentLoop.LOOP_AGENTIC_NO_FEEDBACK, EnumUseAgentLoop.LOOP_AGENTIC_FEEDBACK]:
            #    end_agentic_msg += "all required tools have been run,"
            additional_message = f"\n{rag_message}\n{firstround_verification_message}\n"

            messages.append(self.system_message)
            messages.append(HumanMessage(
                content=f'\n[RTL_START]\n```verilog\n{message_info["rtl_input"]}\n```\n[RTL_END]\n',
            ))
            if self.use_agent != EnumAgent.NON_AGENTIC_LOOP:
                messages.append(SystemMessage(
                    content=additional_message,
                ))
        else:
            if self.use_agent == EnumAgent.NON_AGENTIC_LOOP: #and self.use_feedback == EnumFeedback.FEEDBACK:
                verification_report_message = \
f"""
[REPORT_START]
{message_info["verification_log"]}
[REPORT_END]
"""
                if len([message.type for message in messages if message.type =='system']) < 3:
                    messages.append(SystemMessage(
                        content=prompt_for_verification_fails,
                    ))

                messages.append(HumanMessage(
                    content=verification_report_message,
                ))

    def generate_chat_for_test_suite(self, test_suite: Dict):

        t_start = time.time()
        test_suite_new = deepcopy(test_suite)

        test_suite_new["stats"] = {
            "rag_usage": 0,
            "reconstruct_usage_inner": 0,
            "reconstruct_usage": 0,
            "reconstruct_usage_non_agentic": 0
        }
        self.set_test_suite(test_suite_new)


        message_info = {
            "rtl_input": test_suite_new['rtl'],
            "verification_log": ""
        }

        messages = []
        spec_generated = ""
        if self.use_agent == EnumAgent.NON_AGENTIC_LOOP:
            spec_prev_generated = ""

            for round_i in range(1+self.max_repetition):

                self.generate_or_update_chat_message(messages, message_info)
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        spec_generated = self.generate_chat_non_agentic(messages, self.seed*10+round_i)
                        break
                    except Exception as e:
                        print(f"Exception in generate_chat_non_agentic (attempt {attempt+1}/{max_retries}): {e}")
                        if attempt == max_retries - 1:
                            raise

                if round_i >= self.max_repetition or spec_generated == spec_prev_generated:
                    break

                if self.max_repetition >= 1:
                    reconstruct_result = run_spec_verification(test_suite_new, spec_generated, self.tool_manager.tool_llm, feedback=self.use_feedback)
                    message_info['verification_log'] = reconstruct_result

                if test_suite_new.get("reconstruct_success", 0) == 1 :
                    break
                spec_prev_generated = spec_generated


        elif self.use_agent != EnumAgent.NON_AGENTIC_LOOP:
            self.generate_or_update_chat_message(messages, message_info)
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    spec_generated = self.generate_chat_agentic(messages, self.seed)
                    break
                except Exception as e:
                    print(f"Exception in generate_chat_agentic (attempt {attempt + 1}/{max_retries}): {e}")
                    if attempt == max_retries - 1:
                        raise


        test_suite_new["runtime"] = time.time() - t_start
        test_suite_new["solution"] = spec_generated
        test_suite_new["messages"] = [dict(x) for x in messages]
        return test_suite_new

    def generate_chat_non_agentic(self, messages: List[Message], seed:int = 0) -> str :
        #messages = self.adapt(messages)
        prediction = self.llm.generate([messages], seed=seed)
        predicted_message = prediction.generations[-1][0].message

        # Filter AI messages from the prediction result (prefer explicit 'type' == 'ai')
        ai_messages = []
        if getattr(predicted_message, "type", None) == "ai":
            ai_messages.append(predicted_message)
        else:
            # Fallback checks for common attributes
            if getattr(predicted_message, "role", None) in ("assistant", "ai", "AI"):
                ai_messages.append(predicted_message)

        # If no ai message detected in the predicted_message object, treat it as AI output anyway
        if not ai_messages:
            ai_messages.append(predicted_message)

        print("*"*20)
        print(f"length of AI message:{len(ai_messages)}")
        print("*"*20)
        #assert len(ai_messages) == 1, f"Expected exactly one AI message, got {len(ai_messages)}."

        # Parse spec from AI messages using the spec parser
        spec_generated = None
        for m in reversed(ai_messages):
            content = getattr(m, "content", "") or ""
            try:
                spec_generated = parse_spec(content)
                break
            except ValueError:
                continue

        if spec_generated is None:
            raise ValueError(
                "No functional specification found in any AI message. "
                "Check the model output format."
            )

        messages.append(predicted_message)
        return spec_generated

    def generate_chat_agentic(self, messages: List[Message], seed:int=0) -> str :
        #messages = self.adapt(messages)

        t_start = time.time()
        print(
            f"[AGENTIC seed={seed}] agent.invoke() START at {time.strftime('%H:%M:%S')}, "
            f"num_input_messages={len(messages)}"
        )

        # Pass diagnostics_handler via config so it receives all events
        # (LLM calls, tool calls, chain steps) for the duration of this invoke.
        try:
            result: Dict[str, Any] = self.agent.invoke(
                {"messages": messages},
                config={
                    "configurable": {"seed": seed},
                    "callbacks": [self.diagnostics_handler],
                },
            )
        finally:
            self.diagnostics_handler.stop()
            elapsed = time.time() - t_start
            print(
                f"[AGENTIC seed={seed}] agent.invoke() END, "
                f"elapsed={elapsed:.1f}s at {time.strftime('%H:%M:%S')}"
            )

        messages.clear()
        messages.extend(result["messages"])

        # Filter messages whose message type is "ai"
        ai_messages = [message for message in messages if getattr(message, "type", None) == 'ai']

        # Fallback: if none found, try to accept assistant-role messages
        if not ai_messages:
            ai_messages = [m for m in messages if getattr(m, "role", None) in ("assistant", "ai", "AI")]

        # If still none, use the last message as the AI message
        if not ai_messages and len(messages) > 0:
            ai_messages = [messages[-1]]

        # Parse spec from AI messages using the spec parser
        spec_generated = None
        for m in reversed(ai_messages):
            content = getattr(m, "content", "") or ""
            try:
                spec_generated = parse_spec(content)
                break
            except ValueError:
                continue

        if spec_generated is None:
            raise ValueError(
                "No functional specification found in any AI message. "
                "Check the model output format."
            )

        return spec_generated

    def adapt(self, messages: List[Message]):
        output = []
        for i in messages:
            if i.role == "user":
                output.append(HumanMessage(content=i.content))
            elif i.role == "assistant":
                output.append(AIMessage(content=i.content))
            elif i.role == "system":
                output.append(SystemMessage(content=i.content))
        return output



def SpecWriter(agent_name: str, model_name: str, **kwargs):
    if "write" in agent_name:
        return SpecLoopAgent(model_name, **kwargs)
    else:
        assert 0, "Not implemented"
