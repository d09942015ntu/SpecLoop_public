from pathlib import Path
from typing import Dict, List, Union, Type, Any, Optional
from dataclasses import dataclass, field, asdict
from enum import IntEnum
import os

from langchain_openai import ChatOpenAI
from langchain.tools import tool
#from langchain.tools import Tool, BaseTool
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langchain.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage
)

from langchain_core.tools.base import ArgsSchema, BaseTool


from .utils import create_tempdir
from .tools.eqy.eqy_runner import run_eq_check
from .tools.eqy.eqy_log_parser import  eqy_log_parser
from .tools.verilog_compiler.vg_executor import iverlog_compile



class EnumAgent(IntEnum):
    """Agent mode for spec generation."""
    NON_AGENTIC_LOOP = 0
    FORCED_AGENTIC_LOOP = 1
    CONFD_AGENTIC_LOOP = 2
    SCONFD_AGENTIC_LOOP = 3


class EnumFeedback(IntEnum):
    """Feedback mode for spec generation."""
    NO_FEEDBACK = 0
    FEEDBACK = 1


class EnumUseRAG(IntEnum):
    """Feedback-loop mode for spec generation."""
    NO_RAG = 0
    FORCED_RAG = 1
    CONFID_RAG = 2

DEFAULT_RECONSTRUCT_REPEAT = 2


def parse_markdown_code_block(text: str, ext: str = 'verilog'):
    try:
        cleaned_output = text.strip()
        if f"```{ext}" in cleaned_output:
            _, cleaned_output = cleaned_output.split(f"```{ext}")
        if "```" in cleaned_output:
            cleaned_output, _ = cleaned_output.split("```")
        if cleaned_output.startswith(f"```{ext}"):
            cleaned_output = cleaned_output[len(f"```{ext}"):]
        if cleaned_output.startswith("```"):
            cleaned_output = cleaned_output[len("```"):]
        if cleaned_output.endswith("```"):
            cleaned_output = cleaned_output[: -len("```")]
        return cleaned_output.strip()
    except Exception:
        return text



class SPEC_VERIFICATION_SCHEMA(BaseModel):
    spec_text: str = Field(description="Specification of a given verilog module.")

class RAG_QUERY_SCHEMA(BaseModel):
    search_query: str = Field(description="query to the RAG database which contains RTL code and the corresponding spec.")



@dataclass
class Reconstruct_Inner_Result:
    rtl_reconstruct: str
    reconstruct_success: int
    #eq_log: str
    eq_log_parsed: str
    errors: dict
    e_key: tuple

@dataclass
class Reconstruct_Result:
    eqs_log_parsed: List[str] = field(default_factory=list)
    eqs_history : List[dict] = field(default_factory=list)
    spec_text : str = ""
    rtl_reconstruct : str = ""
    reconstruct_success : int = 0
    eq_log_parsed : str = ""
    error_reconstruct : str = ""
    return_str : str = ""






def run_spec_verification_inner(
        test_suite : dict,
        spec_text: str,
        llm: ChatOpenAI,
        repeat: int = DEFAULT_RECONSTRUCT_REPEAT,
        feedback: EnumFeedback = EnumFeedback.FEEDBACK,
        eq_depth: int = 10,
) -> tuple[int, str, list[Reconstruct_Inner_Result]]:

    reconstruction_prompt = """
You are an expert hardware engineer who designs clean and synthesizable Verilog RTL.
Task: Convert the following specification between [SPEC_START] and [SPEC_END] into a Verilog RTL module.
Rules:
- Enclose your code with [RTL_START] and [RTL_END]
- Output CODE ONLY
"""

    gold_rtl = str(test_suite['rtl'])
    return_data: List[Reconstruct_Inner_Result] = []
    eqcheck_success = 0

    messages = []
    messages.append(SystemMessage(content=reconstruction_prompt))
    messages.append(HumanMessage(content=f"specification:\n[SPEC_START]\n{spec_text}\n[SPEC_END]"))

    for r in range(repeat + 1):
        prediction = llm.generate([messages], seed=r)
        rtl_reconstruct = prediction.generations[-1][0].message.content.split("[RTL_START]")[-1].split("[RTL_END]")[0]
        rtl_reconstruct = rtl_reconstruct.replace("```verilog","").replace("```","")

        with create_tempdir():
            print(f"current directory:{os.getcwd()}")

            file_gold = Path("file_gold.v")
            file_dut = Path("file_dut.v")
            file_log = Path("file_log.txt")
            syntax_err = iverlog_compile(file_dut)

            if syntax_err and ("error" in syntax_err.lower() or "syntax" in syntax_err.lower()):
                # Syntax error detected - append feedback and continue to next iteration
                syntax_feedback = (
                    f"The generated RTL has syntax errors. Please fix them in the next attempt.\n"
                    f"Logs of Verilog Compiler(iverilog):\n{syntax_err}"
                )
                messages.append(AIMessage(content=rtl_reconstruct))
                messages.append(HumanMessage(content=syntax_feedback))

                errors = {"golden_errors": [], "syntax_errors": [syntax_err], "other_errors": [], "mismatches": []}
                e_key = tuple([len(errors[ei]) for ei in reversed(errors.keys())])

                return_data.append(
                    Reconstruct_Inner_Result(
                        rtl_reconstruct=rtl_reconstruct,
                        reconstruct_success=0,
                        eq_log_parsed=f"Syntax error detected by iverilog:\n{syntax_err}",
                        errors=errors,
                        e_key=e_key,  # Prioritize syntax errors
                    ))
                break

            file_gold.write_text(test_suite.get('tb_config',"") + "\n\n" + gold_rtl)
            file_dut.write_text(test_suite.get('tb_config',"") + "\n\n" + rtl_reconstruct)
            eqcheck_success = int(run_eq_check(str(file_gold), str(file_dut), str(file_log), test_suite, depth=eq_depth))
            eq_log = file_log.read_text()
            errors, eq_log_parsed = eqy_log_parser(eq_log)
            e_key = tuple([len(errors[ei]) for ei in reversed(errors.keys())])
            assert len(errors["golden_errors"]) == 0, f"Error in Original RTL:{eq_log_parsed}"
            return_data.append(
                Reconstruct_Inner_Result(
                    rtl_reconstruct=rtl_reconstruct,
                    reconstruct_success=eqcheck_success,
                    eq_log_parsed=eq_log_parsed,
                    errors=errors,
                    e_key=e_key,
                ))
            if eqcheck_success:
                break

            #if len(errors.get("syntax_errors", [])) > 0:
            #    syntax_feedback = (
            #        f"The generated RTL has syntax errors. Please fix them in the next attempt.\n"
            #        f"Error details:\n{eq_log_parsed}"
            #    )
            #    messages.append(AIMessage(content=rtl_reconstruct))
            #    messages.append(HumanMessage(content=syntax_feedback))

    if eqcheck_success:
        return_str = f"Spec Verification pass."
    else:
        return_data = sorted(return_data, key=lambda x: x.e_key)
        if feedback:
            return_str = (
                f"Spec Verification fail. \n "
                #f"# Input Spec:\n{spec_text}\n"
                f"# Reconstruction RTL:\n```verilog\n{return_data[-1].rtl_reconstruct}\n```\n"
                f"# Logs of equivalent checking tool:\n{return_data[-1].eq_log_parsed}\n"
            )
        else:
            return_str = f"Spec Verification fail. \n "
    return eqcheck_success, return_str, return_data


def run_spec_verification(test_suite:dict, spec_text: str, llm:ChatOpenAI, repeat:int = DEFAULT_RECONSTRUCT_REPEAT, feedback:EnumFeedback = EnumFeedback.FEEDBACK) -> str:
    print("Run specification verification tool START")
    assert test_suite is not None, "test_suite should not be None"
    test_suite['reconstruct_usage'] = test_suite.get('reconstruct_usage', 0) + 1
    test_suite['reconstruct_history'] = test_suite.get('reconstruct_history',[])
    error_str = ""

    try:
        reconstruct_success, return_str, return_data = (
            run_spec_verification_inner(
                                        test_suite,
                                        spec_text=spec_text,
                                        llm=llm,
                                        repeat=repeat,
                                        feedback=feedback,
                                        ))

        reconstruct_result = Reconstruct_Result(
            spec_text = spec_text,
            rtl_reconstruct = return_data[-1].rtl_reconstruct,
            reconstruct_success= return_data[-1].reconstruct_success,
            eq_log_parsed = return_data[-1].eq_log_parsed,
            eqs_log_parsed = [x.eq_log_parsed for x in return_data],
            eqs_history = [asdict(x) for x in return_data],
            error_reconstruct="",
            return_str=return_str,
        )

        test_suite['reconstruct_usage_inner'] = test_suite.get('reconstruct_usage_inner',0) + len(return_data)

    except Exception as e:
        print(f"Spec Verification Halt, Error message: {str(e)}")
        error_str = f"Spec Verification fail. \n Error of Inconclusive failures (from Python exception), message: {str(e)}"
        if feedback:
            return_str = error_str
        else:
            return_str = f"Spec Verification fail. \n"

        reconstruct_result = Reconstruct_Result(
            spec_text = spec_text,
            reconstruct_success = 0,
            error_reconstruct = error_str,
            return_str = return_str
        )

    finally:
        test_suite['reconstruct_history'].append(reconstruct_result)
        test_suite['rtl_reconstruct'] = test_suite['reconstruct_history'][-1].rtl_reconstruct
        test_suite['reconstruct_success'] = test_suite['reconstruct_history'][-1].reconstruct_success
        test_suite['error_reconstruct'] = error_str
        print("Run specification verification tool END")

        return return_str





class ToolManager(object):
    def __init__(self,
                 use_rag: EnumUseRAG,
                 use_agent: EnumAgent,
                 use_feedback: EnumFeedback,
                 model_name: str,
                 test_suite:dict = None,
                 max_tokens: int = 32000,
                 ):

        self.tools = []
        self.rag_pipeline = None
        self.reconstruct_feedback = (use_feedback == EnumFeedback.FEEDBACK)

        tool_llm = ChatOpenAI(
            model=model_name,
            temperature=0.4,
            max_tokens=max_tokens,
            timeout=1200,
            max_retries=3,
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )
        self.tool_llm = tool_llm
        self.test_suite = test_suite
        self.rag_top_k = 3

    def set_test_suite(self, test_suite:dict):
        self.test_suite = test_suite


def build_tool(use_rag: EnumUseRAG, use_agent: EnumAgent, use_feedback: EnumFeedback, model_name: str, max_tokens: int = 32000):

    tool_manager = ToolManager(use_rag, use_agent, use_feedback, model_name, max_tokens=max_tokens)

    @tool(description="""Verify the correctness of the specificatino via reconstruction of RTL code from specification, and evaluate the reconstruction result via equivalent checking with original RTL code.""",
          args_schema=SPEC_VERIFICATION_SCHEMA)
    def spec_verification(spec_text: str) -> str:
        return run_spec_verification(tool_manager.test_suite,
                                     spec_text,
                                     tool_manager.tool_llm,
                                     DEFAULT_RECONSTRUCT_REPEAT,
                                     tool_manager.reconstruct_feedback)

    tools = []

    if use_rag in [EnumUseRAG.FORCED_RAG, EnumUseRAG.CONFID_RAG]:
        assert "RAG not implemented"
    if use_agent != EnumAgent.NON_AGENTIC_LOOP:
        tools.append(spec_verification)

    return tools, tool_manager