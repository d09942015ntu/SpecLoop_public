import argparse
import os


from agents.rtl2spec_prompt import rtl2spec_verification_prompt
from agents.specloop_tools import EnumAgent, EnumFeedback, EnumUseRAG
from eval.utils import read_jsonl, read_jsonl_gz, data_excluder
from react_specloop import react_specloop

#NO_LOOP_NON_AGENTIC = 0
#NO_LOOP_AGENTIC = 1
#LOOP_NON_AGENTIC_NO_FEEDBACK = 2
#LOOP_NON_AGENTIC_FEEDBACK = 3
#LOOP_AGENTIC_NO_FEEDBACK = 4
#LOOP_AGENTIC_FEEDBACK = 5

#NO_RAG = 0
#FORCED_RAG = 1
#CONFIDENCE_AWARE_RAG = 2




def get_args():
    # NO_LOOP_NON_AGENTIC = 0
    # NO_LOOP_AGENTIC = 1
    # LOOP_NON_AGENTIC_NO_FEEDBACK = 2
    # LOOP_NON_AGENTIC_FEEDBACK = 3
    # LOOP_AGENTIC_NO_FEEDBACK = 4
    # LOOP_AGENTIC_FEEDBACK = 5

    # NO_RAG = 0
    # FORCED_RAG = 1
    # CONFIDENCE_AWARE_RAG = 2

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, help="The path to the benchmark dataset")
    parser.add_argument("--task", type=str, help="Task: `react_fix_compile`, `react_fix_simulate`, `oneshot_fix_compile`")
    parser.add_argument("--model", type=str, help="OpenAI models only for now. For best results, use GPT-4")
    parser.add_argument("--max_repetition", type=int, default=1, help="To print live logs")
    parser.add_argument("--seed", type=int, default=0, help="To print live logs")
    parser.add_argument("--log_dir", type=str, default="", help="To print live logs")
    parser.add_argument("--use_rag", type=int, default=0,
                        choices=[EnumUseRAG.NO_RAG,
                                 EnumUseRAG.FORCED_RAG,
                                 EnumUseRAG.CONFID_RAG],
                        help="0:NO_RAG, "
                             "1:FORCED_RAG, "
                             "2:CONFIDENCE_AWARE_RAG"
                        )
    parser.add_argument("--use_agent", type=int, default=0,
                        choices=[EnumAgent.NON_AGENTIC_LOOP,
                                 EnumAgent.FORCED_AGENTIC_LOOP,
                                 EnumAgent.CONFD_AGENTIC_LOOP,
                                 EnumAgent.SCONFD_AGENTIC_LOOP,
                                 ],
                        help="0:NON_AGENTIC_LOOP, "
                             "1:FORCED_AGENTIC_LOOP, "
                             "2:CONFD_AGENTIC_LOOP,"
                             "3:SCONFD_AGENTIC_LOOP,"
                        )
    parser.add_argument("--use_feedback", type=int, default=0,
                        choices=[EnumFeedback.NO_FEEDBACK,
                                 EnumFeedback.FEEDBACK,
                                 ],
                        help="0:NO_FEEDBACK, "
                             "1:FEEDBACK"
                        )
    parser.add_argument("--loop_prompt", type=str, default="2-multistep",
                        choices=list(rtl2spec_verification_prompt.keys()),
                        help="Key for the verification prompt template "
                        )
    parser.add_argument("--max_tokens", type=int, default=32000,
                        help="Max tokens for LLM generation (applied to all LLMs)")
    args = parser.parse_args()
    return args


def main(args):
    # check if the root dir exists and create it if not

    # get the dataset name
    dataset_name = os.path.basename(args.dataset_path).replace("jsonl", "")

    log_dir = args.log_dir

    log_path = os.path.join(
        log_dir, f"results.jsonl")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # print starting message
    print(f"""
Starting run with the following parameters:
args: {str(args)}
""")

    # load the dataset
    print(f'Loading the dataset...')
    if args.dataset_path.endswith(".jsonl"):
        dataset = read_jsonl(args.dataset_path)
    elif args.dataset_path.endswith(".jsonl.gz"):
        dataset = read_jsonl_gz(args.dataset_path)
    else:
        raise ValueError(
            f"Dataset path `{args.dataset_path}` is not supported")

    print(f"Loaded {len(dataset)} examples")

    dataset = data_excluder(dataset, args.dataset_path)

    # start the run
    react_specloop(
        dataset=dataset,
        model_name=args.model,
        log_path=log_path,
        max_repetition=args.max_repetition,
        use_rag=EnumUseRAG(args.use_rag),
        use_agent=EnumAgent(args.use_agent),
        use_feedback=EnumFeedback(args.use_feedback),
        seed=args.seed,
        loop_prompt=args.loop_prompt,
        max_tokens=args.max_tokens,
    )

    print(f"Done! Check out the logs in `{log_path}`")
    


if __name__ == "__main__":
    args = get_args()
    main(args)
