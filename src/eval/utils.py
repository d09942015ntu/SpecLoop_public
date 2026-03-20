
import os
import gzip
import json
import openai
import jsonlines
from dataclasses import asdict, is_dataclass

from typing import List


VALID_DATA_DYPE = ["verilogeval", "realbench"]

EXCLUDE_LIST = {
    "verilogeval":[
        "Prob095_review2015_fsmshift",
        "Prob096_review2015_fsmseq",
        "Prob137_fsm_serial",
        "Prob146_fsm_serialdata",
        "Prob151_review2015_fsm",
        "Prob152_lemmings3",
        "Prob155_lemmings4",
        "Prob156_review2015_fancytimer",
    ]
}


def read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File `{path}` does not exist.")
    elif not path.endswith(".jsonl"):
        raise ValueError(f"File `{path}` is not a jsonl file.")
    items = []
    with jsonlines.open(path) as reader:
        for item in reader:
            items += [item]
    return items


def write_jsonl(path: str, data: List[dict], append: bool = False):
    def _to_jsonable(obj):
        # Convert dataclasses (possibly nested inside dict/list structures)
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        if isinstance(obj, dict):
            return {k: _to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_jsonable(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_to_jsonable(v) for v in obj)
        return obj

    with jsonlines.open(path, mode="a" if append else "w") as writer:
        for item in data:
            writer.write(_to_jsonable(item))


def read_jsonl_gz(path: str) -> List[dict]:
    if not path.endswith(".jsonl.gz"):
        raise ValueError(f"File `{path}` is not a jsonl.gz file.")
    with gzip.open(path, "rt") as f:
        data = [json.loads(line) for line in f]
    return data


def data_excluder(dataset, dataset_path ):
    dataset_new = []
    valid_data = False

    exclude_list = []
    for datatype in VALID_DATA_DYPE:
        if datatype in dataset_path:
            valid_data = True
            exclude_list = EXCLUDE_LIST[datatype]
    if not valid_data:
        assert 0, "Unknown dataset"
    for item in dataset:
        print(f"dataset_path:{dataset_path}")
        if item['task_id'] in exclude_list and "-split-9" not in dataset_path and "_d9_" not in dataset_path:
            continue
        dataset_new.append(item)
    return dataset_new


# generator that returns the item and the index in the dataset.
# if the results_path exists, it will skip all items that have been processed
# before.
def enumerate_resume(dataset, results_path):
    if not os.path.exists(results_path):
        for i, item in enumerate(dataset):
            yield i, item
    else:
        count = 0
        with jsonlines.open(results_path) as reader:
            for item in reader:
                count += 1

        tested_task = set()
        with jsonlines.open(results_path) as reader:
            for item in reader:
                tested_task.add(item['task_id'])
        count = len(tested_task)

        for i, item in enumerate(dataset):
            # skip items that have been processed before
            if i < count:
                continue
            if item['task_id'] in tested_task:
                continue
            yield i, item


# generator that returns the item and the index in the dataset.
# if the results_path exists, it will skip all items that have been processed
# before.
def enumerate_all(dataset, results_path):
    if not os.path.exists(results_path):
        for i, item in enumerate(dataset):
            item["from_logdir"] = 0
            yield i, item
    else:
        tested_task = dict()
        with jsonlines.open(results_path) as reader:
            for item in reader:
                tested_task[item['task_id']] = item
        print("----tested_task:----")
        print(tested_task.keys())

        for i, item in enumerate(dataset):
            # skip items that have been processed before
            if item['task_id'] in tested_task.keys():
                tested_task[item['task_id']]["from_logdir"] = 1
                yield i, tested_task[item['task_id']]
            else:
                item["from_logdir"] = 0
                yield i, item


def resume_success_count(dataset) -> int:
    count = 0
    for item in dataset:
        if "is_solved" in item and item["is_solved"]:
            count += 1
    return count


def clean_golden_prefix(spec_golden_text, datatype):
    if datatype == "verilogeval":
        spec_golden_text = spec_golden_text.replace("I would like you to implement", "")
    elif datatype == "realbench":
        pass
    else:
        assert 0, f"datatype not supported: {datatype}"
    return spec_golden_text
