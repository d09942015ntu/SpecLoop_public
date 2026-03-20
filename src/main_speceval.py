import argparse
import copy
from collections import defaultdict
import json
import os.path
from typing import List, Union, Optional, Literal

from langchain_openai.chat_models import ChatOpenAI
import numpy as np

from eval.utils import enumerate_resume, enumerate_all, write_jsonl, read_jsonl
from eval.rr_score import run_rr_score



def eval_specwriter(
        dataset: List[dict],
        model_gscore: str,
        model_rrscore: str,
        log_path: str,
    ) -> None:

    llm_rrt0 = ChatOpenAI(model=model_rrscore,
                        temperature=0,
                        max_tokens=32000,
                        api_key=os.environ.get("OPENROUTER_API_KEY"),
                        base_url="https://openrouter.ai/api/v1",
                        timeout=1200,
                        max_retries=3,
                        )

    stats_all = defaultdict(list)

    for i, org_item in enumerate_all(dataset, log_path):
        item = copy.deepcopy(org_item)

        item_is_new = False
        print(f"----------i={i}, code_agent eval start----------")

        if "rr_score_gpt0" not in item["stats"].keys():
            item_is_new = True

            rr_score_gpt, rtl_reconstruct_gpt, error_obj = \
                run_rr_score(spec=item["solution"],
                             rtl_golden=item["rtl"],
                             datatype=item["datatype"],
                             testbench=item["testbench"],
                             llm=llm_rrt0,
                             test_suite=item,
                             )

            item["stats"]["rr_score_gpt0"] = float(rr_score_gpt)
            item["gpt0_rtl_reconstruct"] = rtl_reconstruct_gpt
            item["gpt0_rtl_reconstruct_error"] = error_obj
        print(f"----------i={i}, code_agent eval end----------")
        print(f"item is new:{item_is_new}")

        for skey in item["stats"].keys():
            stats_all[skey].append(item["stats"][skey])

        if item_is_new:
            write_jsonl(log_path, [item], append=True)



    print("-"*20)
    print("Statistics")
    stats_all_keys = list(stats_all.keys())
    for stat in stats_all_keys:
        stats_all[stat+"_avg"] = np.mean(stats_all[stat])
    stats_all_file = os.path.join(os.path.dirname(log_path) ,"stats_all.json")
    json.dump(stats_all, open(stats_all_file, "w"), indent=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, help="The path to the benchmark dataset",
                        default="../temp/results.jsonl")
    parser.add_argument("--model_rrscore", type=str, help="OpenAI models only for now. For best results, use GPT-4",
                        default="openai/gpt-5-codex"
                        )
    parser.add_argument("--log_dir", type=str, help="To print live logs",
                        default="../temp/"
                        )
    args = parser.parse_args()


    log_dir = args.log_dir

    log_path = os.path.join(
        log_dir, f"results_eval.jsonl")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # print starting message
    print(f"""
Starting run with the following parameters:
args: {str(args)}
""")

    # load the dataset
    print(f'Loading the dataset...')
    dataset = read_jsonl(args.dataset_path)

    print(f"Loaded {len(dataset)} examples")


    eval_specwriter(
        dataset=dataset,
        model_gscore=args.model_gscore,
        model_rrscore=args.model_rrscore,
        log_path=log_path,
    )


if __name__ == '__main__':
    main()