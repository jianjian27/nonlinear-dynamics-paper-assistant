import argparse
import sys
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent_tools.paper_tools import ListPapersTool
from agent_tools.retrieval_tools import SearchPaperEvidenceTool
from framework_agent.model_factory import create_aliyun_langchain_model
from framework_agent.research_answer import ResearchAnswerNode
from framework_agent.research_evidence import ResearchEvidenceNode
from framework_agent.research_nodes import ResearchScopeNodes
from framework_agent.research_workflow import create_research_workflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_DATABASE = PROJECT_ROOT / "data" / "papers.db"
CHECKPOINT_DATABASE = PROJECT_ROOT / "data" / "research_checkpoints.db"
VECTOR_CACHE = PROJECT_ROOT / "data" / "vector_indexes"


def create_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="启动或恢复多论文研究任务。",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Embedding设备，例如cuda或cpu。",
    )

    commands = parser.add_subparsers(
        dest="action",
        required=True,
    )

    start = commands.add_parser(
        "start",
        help="创建研究任务。",
    )
    start.add_argument("question", help="研究问题。")

    resume = commands.add_parser(
        "resume",
        help="确认范围并恢复研究任务。",
    )
    resume.add_argument("thread_id", help="启动时打印的任务ID。")

    decision = resume.add_mutually_exclusive_group(
        required=True,
    )
    decision.add_argument(
        "--paper-id",
        action="append",
        dest="paper_ids",
        help="选择的论文ID；选择多篇时重复使用。",
    )
    decision.add_argument(
        "--cancel",
        action="store_true",
        help="取消任务。",
    )

    return parser


def build_workflow(saver, device):
    scope_nodes = ResearchScopeNodes(
        ListPapersTool(database_path=PAPER_DATABASE)
    )

    evidence_node = ResearchEvidenceNode(
        SearchPaperEvidenceTool(
            database_path=PAPER_DATABASE,
            vector_cache_directory=VECTOR_CACHE,
            device=device,
        ),
        top_k_per_paper=3,
    )

    answer_node = ResearchAnswerNode(
        create_aliyun_langchain_model()
    )

    return create_research_workflow(
        scope_nodes,
        evidence_node,
        answer_node,
        checkpointer=saver,
    )


def print_result(result, thread_id):
    pending = result.get("__interrupt__", ())

    if pending:
        payload = pending[0].value

        print("=== 等待确认研究范围 ===")
        print("研究问题：", payload["question"])
        print("任务ID：", thread_id)

        for paper in payload["candidate_papers"]:
            print(f"- {paper['title']}")
            print(f"  ID：{paper['paper_id']}")

        print("请使用resume命令选择至少两篇论文，或取消任务。")
        return

    for item in result.get("evidence_results", []):
        if item["error"] is not None:
            print(f"检索失败：{item['paper_id']}，{item['error']}")

    print(result.get("message", "流程已结束。"))

    if result.get("answer"):
        print("\n=== 多论文研究回答 ===")
        print(result["answer"])


def main(arguments=None) -> int:
    parser = create_argument_parser()
    options = parser.parse_args(arguments)

    if options.action == "start":
        question = options.question.strip()

        if not question:
            print("错误：研究问题不能为空。", file=sys.stderr)
            return 1

        if not PAPER_DATABASE.is_file():
            print("错误：论文数据库不存在，请先导入论文。", file=sys.stderr)
            return 1

        thread_id = str(uuid4())

    else:
        thread_id = options.thread_id.strip()

        if not thread_id:
            print("错误：任务ID不能为空。", file=sys.stderr)
            return 1

        if not CHECKPOINT_DATABASE.is_file():
            print("错误：检查点数据库不存在。", file=sys.stderr)
            return 1

    config = {
        "configurable": {
            "thread_id": thread_id,
        },
    }

    try:
        CHECKPOINT_DATABASE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with SqliteSaver.from_conn_string(
            str(CHECKPOINT_DATABASE)
        ) as saver:
            workflow = build_workflow(saver, options.device)

            if options.action == "start":
                print("任务ID：", thread_id)

                result = workflow.invoke(
                    {"question": question},
                    config=config,
                )

            else:
                snapshot = workflow.get_state(config)

                if not any(
                    task.interrupts
                    for task in snapshot.tasks
                ):
                    print(
                        "错误：该任务不存在，或没有等待确认的中断。",
                        file=sys.stderr,
                    )
                    return 1

                result = workflow.invoke(
                    Command(resume={
                        "approved": not options.cancel,
                        "selected_paper_ids": options.paper_ids or [],
                    }),
                    config=config,
                )

            print_result(result, thread_id)

    except Exception as exc:
        print(
            f"研究任务失败：{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        print("任务ID：", thread_id, file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())