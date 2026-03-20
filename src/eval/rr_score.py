import glob as glob_mod
import os
import subprocess
from pathlib import Path
import re
from typing import Tuple


from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from agents.utils import create_tempdir

def process_verilogeval_testbench(original_txt: str):
    pattern = re.compile(
        r"(?:.*)(initial begin.*?end)\s*?(wire tb_match;\s*?\/\/ Verification\s*?wire tb_mismatch = ~tb_match;)",
        flags=re.DOTALL | re.MULTILINE
    )
    
    match = pattern.search(original_txt)
    if not match:
        return original_txt

    first_part, second_part = match.group(1), match.group(2)
    
    # Swap the two parts in the file
    swapped_txt = (
            original_txt[:match.start(1)]  # everything up to the start of group(1)
            + second_part  # put group(2) first
            + original_txt[match.end(1):match.start(2)]  # anything between group(1) and group(2)
            + first_part  # then group(1)
            + original_txt[match.end(2):]  # everything after group(2)
    )
    
    return swapped_txt

def run_rtl_to_spec(spec_text: str, llm: ChatOpenAI) -> str:
    print(f"run rr score using:{llm.model_name}")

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
    prediction = llm.generate([messages])
    rtl_reconstruct = ""
    reconstruct_error = ""
    try:
        rtl_reconstruct = prediction.generations[-1][0].message.content[-1]['text'].split("[RTL_START]")[-1].split("[RTL_END]")[0]
        rtl_reconstruct = rtl_reconstruct.replace("```verilog","").replace("```","")
    except Exception as e:
        reconstruct_error = str(e)
    return rtl_reconstruct, reconstruct_error


def run_test(
    testbench: str | dict,
    generated_rtl: str,
    ref_rtl: str,
    datatype: str,
    simv_file: str = 'temp_vvp',
    timeout_sec: int = 1200,
    test_suite: dict = None,
) -> Tuple[bool, str]:


    with create_tempdir():

        if datatype == "verilogeval":
            assert isinstance(testbench, str)
            ref_rtl =  ref_rtl.replace("TopModule", "RefModule")
            testbench = process_verilogeval_testbench(testbench)
            compile_cmd = ["iverilog", "-g2012", "-o", simv_file, "testbench_file.v", "ref_file.v", "generated_file.v"]
        elif datatype == "realbench":
            assert isinstance(testbench, str)
            # testbench is a plain SV string containing the testbench, ref, and
            # stimulus_gen modules concatenated together.

            # Extract design_name from the ref module declaration: module ref_<design_name>
            m_design = re.search(r'\bmodule\s+ref_(\w+)', testbench)
            design_name = m_design.group(1) if m_design else ""

            # Extract top_module from the testbench module declaration: module tb[_<suffix>]
            m_top = re.search(r'^\s*module\s+(tb\w*)\s*[(;]', testbench, re.MULTILINE)
            top_module = m_top.group(1) if m_top else "tb"

            Path("testbench.sv").write_text(testbench)


            # Write the generated (or golden) RTL as the DUT top module file.
            Path(f"dut_{design_name}.sv").write_text(generated_rtl)

            # Extract child modules / defines from ref_rtl (everything after
            # the first "endmodule" which terminates the top module).
            end_idx = ref_rtl.lower().find("endmodule")
            if end_idx != -1:
                child_deps = ref_rtl[end_idx + len("endmodule"):]
                if child_deps.strip():
                    Path(f"dut_{design_name}_deps.sv").write_text(child_deps)

            # Compile directly with Verilator (no Makefile needed).
            all_dut_sv = sorted(glob_mod.glob("dut_*.sv"))
            all_dut_v  = sorted(glob_mod.glob("dut_*.v"))
            verilator_flags = [
                "-cc", "--exe", "--binary", "--trace", "--assert",
                "--coverage-line", "-fno-table",
                "-Wno-ALWNEVER",
                "-Wno-TIMESCALEMOD",
                "-Wno-INITIALDLY",
                "-Wno-CASEOVERLAP",
                "-Wno-LATCH",
                "-Wno-UNOPTFLAT",
                "-Wno-MULTIDRIVEN",
                "-Wno-WIDTHEXPAND",
                "-Wno-ASCRANGE",
                "-Wno-IMPLICIT",
                "-Wno-CASEINCOMPLETE",
                "-Wno-PINMISSING",
                "-Wno-WIDTHTRUNC",
                "-Wno-EOFNEWLINE",
                "-Wno-DECLFILENAME",
                "-j", "4", "--timing",
                "--top", top_module,
            ]
            compile_cmd = ["verilator"] + verilator_flags + ["testbench.sv"] + all_dut_sv + all_dut_v
            try:
                comp = subprocess.run(
                    compile_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout_sec,
                )
                if comp.returncode != 0:
                    return False, comp.stderr

                sim = subprocess.run(
                    [f"./obj_dir/V{top_module}"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout_sec,
                )
            except subprocess.TimeoutExpired:
                print("Timeout exceeded")
                return False, "Timeout exceeded"

            combined = sim.stdout + sim.stderr
            pass_condition = "Total mismatched samples is 0" in combined
            return pass_condition, "" if pass_condition else combined
        else:
            assert 0, "Unrecognized data type:" + datatype

        if datatype in ['verilogeval']:
            sim_cmd = ["vvp", simv_file]

            Path("testbench_file.v").write_text(testbench)
            Path("ref_file.v").write_text(ref_rtl)
            Path("generated_file.v").write_text(generated_rtl)



            try:

                if test_suite["task_id"] in ['Prob038_radix2_div', 'Prob040_ring_counter']:
                    print(os.getcwd())


                comp = subprocess.run(
                    compile_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if comp.returncode != 0:
                    return False, comp.stderr

                sim = subprocess.run(
                    sim_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout_sec,
                )




            except subprocess.TimeoutExpired:
                print("Timeout exceeded")
                return False, "Timeout exceeded"

            if sim.returncode != 0:
                return False, "Unknown error"

            if datatype == "verilogeval":
                pass_condition = "Total mismatched samples is 0" in sim.stdout # VerilogEval
            if pass_condition:
                return pass_condition, ""
            else:
                return pass_condition, sim.stdout

        else:
            pass_condition = False
            assert 0, "Unrecognized data type:" + datatype


def run_rr_score(spec: str, rtl_golden:str, datatype:str, testbench: str, llm:ChatOpenAI, test_suite:dict = None):
    rtl_reconstruct, reconstruct_error = run_rtl_to_spec(spec_text=spec, llm=llm)
    rr_score_bool, simulation_error = run_test(testbench, rtl_reconstruct, rtl_golden, datatype, test_suite)
    error_obj = {
        "reconstruct_error":reconstruct_error,
        "simulation_error":simulation_error
    }
    return rr_score_bool, rtl_reconstruct, error_obj


