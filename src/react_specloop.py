from collections import defaultdict
import copy
from copy import deepcopy
import json
import os.path
from typing import List, Union, Optional, Literal

import numpy as np
from langchain_openai.chat_models import ChatOpenAI
#from executors.executor_utils import simple_syntax_fixer #, no_syntax_fixer

from agents.specloop_tools import  run_spec_verification
from eval.utils import enumerate_resume, enumerate_all, write_jsonl

from agents.specloop import (
    SpecLoopAgent,
    EnumUseRAG,
    EnumAgent,
    EnumFeedback,
)


def react_specloop(
        dataset: List[dict],
        model_name: str,
        log_path: str,
        max_repetition: int = 1,
        use_rag: EnumUseRAG = EnumUseRAG.NO_RAG,
        use_agent: EnumAgent = EnumAgent.NON_AGENTIC_LOOP,
        use_feedback: EnumFeedback = EnumFeedback.NO_FEEDBACK,
        seed: int = 0,
        loop_prompt: str = "2-multistep",
        max_tokens: int = 32000,
    ) -> None:

    print(f"Run SpecLoop, use_rag: {use_rag}, use_agent: {use_agent}, use_feedback: {use_feedback}, max_repetition: {max_repetition}, seed: {seed}")

    log_dir = os.path.dirname(log_path)
    spec_agent = SpecLoopAgent(model_name=model_name, use_rag=use_rag, use_agent=use_agent, use_feedback=use_feedback, max_repetition=max_repetition, seed=seed, loop_prompt=loop_prompt, max_tokens=max_tokens, log_dir=log_dir)

    llm_judge = ChatOpenAI(
                          #model="qwen/qwen3.5-397b-a17b",
                          model="qwen/qwen3-coder-next",
                          temperature=0.4,
                          max_tokens=32000,
                          api_key=os.environ.get("OPENROUTER_API_KEY"),
                          base_url="https://openrouter.ai/api/v1",
                          timeout=1200,
                          max_retries=3,
                          )


    stats_all = defaultdict(list)

    for i, org_item in enumerate_all(dataset, log_path):
        print(f"sample i={i}")

        item = deepcopy(org_item)


        print("Run Inner Loop")

        item_is_new = False
        print(f"----------i={i}, code_agent generate_chat start----------")
        if "solution" not in item.keys():
            item_is_new = True
            item_new = spec_agent.generate_chat_for_test_suite(item)
        else:
            item_new = copy.deepcopy(item)


        if "rr_score" not in item_new["stats"].keys():
            item_new_for_verification = copy.deepcopy(item_new)
            run_spec_verification(
                    test_suite=item_new_for_verification,
                    spec_text=item_new_for_verification["solution"],
                    llm=llm_judge
                    )
            item_new["stats"]["rr_score"]     =  int(item_new_for_verification["reconstruct_history"][-1].reconstruct_success)
            item_new['v_rtl_reconstruct']     =  item_new_for_verification['reconstruct_history']
            item_new['v_rtl_reconstruct']     =  item_new_for_verification['rtl_reconstruct']
            item_new['v_reconstruct_success'] =  item_new_for_verification['reconstruct_success']
            item_new['v_error_reconstruct']   =  item_new_for_verification['error_reconstruct']


        for skey in item_new["stats"].keys():
            stats_all[skey].append(item_new["stats"][skey])

        print(f"----------i={i}, code_agent generate_chat end----------")

        print(f"----------i={i}, code_agent verilog start----------")
        print(item_new["solution"])
        print(f"----------i={i}, code_agent verilog end----------")


        assert isinstance(item_new["solution"], str)
        print(f"task_id:{item_new['task_id']}, item_is_new:{item_is_new}")

        if item_is_new:
            write_jsonl(log_path, [item_new], append=True)


    print("-"*20)
    print("Statistics")
    stats_all_keys = list(stats_all.keys())
    for stat in stats_all_keys:
        stats_all[stat+"_avg"] = np.mean(stats_all[stat])
    stats_all_file = os.path.join(os.path.dirname(log_path) ,"stats_all.json")
    json.dump(stats_all, open(stats_all_file, "w"), indent=4)
