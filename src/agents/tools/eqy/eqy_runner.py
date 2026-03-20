import os
import json
import re
import time
import openai
import jsonlines
import subprocess

from pathlib import Path

class TimeoutException(Exception):
    pass

def get_top_name(rtl_filename):
    with open(rtl_filename, "r", encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//.*?$", "", text, flags=re.MULTILINE)
    module_pattern = re.compile(
        r"\bmodule\s+([a-zA-Z_][a-zA-Z0-9_]*)\b",
        re.MULTILINE
    )
    module_names =  module_pattern.findall(text)
    if len(module_names) == 0:
        assert False, f"No module name found in {rtl_filename}"
    #if len(module_names) > 1:
    #    assert False, f"Multiple module names found in {rtl_filename}, is currently not supported"
    return module_names[0]

def get_top_name_by_datatype(test_suite):
    datatype = test_suite['datatype']
    if datatype == "verilogeval":
        return "TopModule","TopModule"
    elif datatype == "realbench":
        module_name = "_".join(test_suite["task_id"].split("_")[1:])
        return module_name, module_name
    else:
        assert False, f"Datatype {datatype} not supported"



def parse_vcd_to_json(vcd_path):
    """Parse a VCD file into a JSON-serializable dict with header, variables, and waveforms."""
    text = Path(vcd_path).read_text()
    result = {"filename": str(vcd_path), "header": {}, "variables": {}, "waveforms": {}}

    # Parse header keyword blocks
    for keyword in ["date", "version", "comment", "timescale"]:
        m = re.search(rf"\${keyword}(.*?)\$end", text, re.DOTALL)
        if m:
            result["header"][keyword] = m.group(1).strip()

    # Parse variable declarations: $var <type> <width> <id> <name> $end
    for m in re.finditer(r"\$var\s+(\w+)\s+(\d+)\s+(\S+)\s+(\S+)\s+\$end", text):
        var_type, width, identifier, name = m.groups()
        result["variables"][identifier] = {"type": var_type, "width": int(width), "name": name}

    # Build id->name lookup for resolving waveform entries
    id_to_name = {vid: info["name"] for vid, info in result["variables"].items()}

    # Parse waveforms by scanning lines after $enddefinitions
    current_time = None
    in_body = False
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if "$enddefinitions" in line or "$dumpvars" in line:
            in_body = True
            continue
        if not in_body:
            continue
        if line.startswith("#"):
            try:
                current_time = str(int(line[1:]))
                result["waveforms"].setdefault(current_time, {})
            except ValueError:
                pass
        elif current_time is not None:
            if line.lower().startswith("b"):
                # Multi-bit: "b<value> <id>"
                parts = line.split()
                if len(parts) == 2:
                    name = id_to_name.get(parts[1], parts[1])
                    result["waveforms"][current_time][name] = parts[0][1:]
            elif len(line) >= 2 and line[0] in "01xXzZ":
                # Single-bit: "<value><id>"
                name = id_to_name.get(line[1:], line[1:])
                result["waveforms"][current_time][name] = line[0]

    return result


def run_eq_check(sv_file_gold, sv_file_dut, log_file, test_suite=None, timeout=36000, depth=10):
    if test_suite is not None:
        top_name_gold, top_name_dut = get_top_name_by_datatype(test_suite)
    else:
        top_name_gold = get_top_name(sv_file_gold)
        top_name_dut = get_top_name(sv_file_dut)

    eqy_template = f"""
[gold]
read_verilog -sv {sv_file_gold} 
prep -top {top_name_gold}
memory_map

[gate]
read_verilog -sv {sv_file_dut}
prep -top {top_name_dut}
memory_map

[strategy simple]
use sat
depth {depth}
    """

    log_filepath = Path(log_file)
    log_filepath.parent.mkdir(parents=True, exist_ok=True)

    script_filepath = log_filepath.parent / "temp_script.spy"
    script_filepath.write_text(eqy_template)

    try:
        t1 = time.time()
        print(f"Run eqy START, current_dir:{os.getcwd()}")
        result = subprocess.run(
            ['eqy', '-f', str(script_filepath)],
            stdout=subprocess.PIPE,
            cwd=str(log_filepath.parent),
            timeout=timeout
        )
        t2 = time.time()
        print(f"Run eqy END, current_dir:{os.getcwd()}, runtime:{t2-t1}")
        log_filepath.write_text(result.stdout.decode("utf-8"))
    except subprocess.TimeoutExpired:
        raise TimeoutException(f"The equivalent checking process timed out after {timeout} seconds")

    solver_logs = (list(log_filepath.parent.glob(f"temp_script/strategies/*/*/*/*.vcd")) +
                   list(log_filepath.parent.glob(f"temp_script/strategies/*/*/*.vcd")) +
                   list(log_filepath.parent.glob(f"temp_script/strategies/*/*.vcd")) +
                   list(log_filepath.parent.glob(f"temp_script/strategies/*.vcd")))
    #print(solver_log)
    if len(solver_logs) > 0:
        vcd_data = [parse_vcd_to_json(log) for log in solver_logs]
        with log_filepath.open('a') as f:
            for i, vcd_item in enumerate(vcd_data):
                f.write(f"\n========[Solver VCD JSON ITEM [{i}] START]========\n")
                f.write(json.dumps(vcd_item, indent=2))
                f.write(f"\n========[Solver VCD JSON ITEM [{i}] END]========\n")

    if result.returncode != 0:
        return 0
    else:
        return 1

