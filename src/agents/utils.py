import os
import gzip
import json
import re
import openai
import jsonlines
import subprocess

from langchain_openai import ChatOpenAI
from dataclasses import asdict, is_dataclass
from langchain_core.messages import SystemMessage, HumanMessage
import contextlib
import tempfile

from typing import List
from pathlib import Path

openai.api_key = os.getenv("OPENAI_API_KEY")


def make_printv(verbose: bool):
    def print_v(*args, **kwargs):
        if verbose:
            kwargs["flush"] = True
            print(*args, **kwargs)
        else:
            pass
    return print_v



def verilog_compile_has_error(log: str):
    log = log.lower()
    if 'error' in log or 'give up' in log:
        return True
    return False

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
        return


@contextlib.contextmanager
def chdir(root):
    if root == ".":
        yield
        return
    cwd = os.getcwd()
    os.chdir(root)
    try:
        yield
    except BaseException as exc:
        raise exc
    finally:
        os.chdir(cwd)

@contextlib.contextmanager
def create_tempdir():
    with tempfile.TemporaryDirectory() as dirname:
        with chdir(dirname):
            yield dirname

def run_rtl_to_spec(spec_text: str, llm: ChatOpenAI, seed: int = 0) -> str:

    reconstruction_prompt = """
You are an expert hardware engineer who designs clean and synthesizable Verilog RTL.
Task: Convert the following specification between [SPEC_START] and [SPEC_END] into a Verilog RTL module.
Rules:
- Enclose your code with [RTL_START] and [RTL_END]
- Output CODE ONLY
"""
    messages = []
    messages.append(SystemMessage(content=reconstruction_prompt))
    messages.append(HumanMessage(content=f"specification:\n[SPEC_START]\n{spec_text}\n[SPEC_END]"))
    prediction = llm.generate([messages], seed=seed)
    rtl_reconstruct = prediction.generations[-1][0].message.content.split("[RTL_START]")[-1].split("[RTL_END]")[0]
    rtl_reconstruct = rtl_reconstruct.replace("```verilog", "").replace("```", "")

    return rtl_reconstruct
