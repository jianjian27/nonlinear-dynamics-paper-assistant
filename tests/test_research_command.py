import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.sqlite import SqliteSaver

from agent_tools.paper_tools import ListPapersTool
from agent_tools.retrieval_tools import SearchPaperEvidenceTool
from scripts import research_papers


class TestResearchCommand(unittest.TestCase):
    def test_resumes_saved_task_after_reopening_database(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "checkpoints.db"

            list_tool = Mock(spec=ListPapersTool)
            list_tool.invoke.return_value = {
                "database_available": True,
                "total": 2,
                "papers": [
                    {
                        "paper_id": "paper-001",
                        "title": "论文A",
                        "chunk_count": 3,
                    },
                    {
                        "paper_id": "paper-002",
                        "title": "论文B",
                        "chunk_count": 4,
                    },
                ],
            }

            search_tool = Mock(spec=SearchPaperEvidenceTool)
            model = Mock(spec=BaseChatModel)

            thread_id = str(uuid4())
            config = {
                "configurable": {
                    "thread_id": thread_id,
                },
            }

            with (
                patch.object(
                    research_papers,
                    "CHECKPOINT_DATABASE",
                    checkpoint_path,
                ),
                patch.object(
                    research_papers,
                    "ListPapersTool",
                    return_value=list_tool,
                ),
                patch.object(
                    research_papers,
                    "SearchPaperEvidenceTool",
                    return_value=search_tool,
                ),
                patch.object(
                    research_papers,
                    "create_aliyun_langchain_model",
                    return_value=model,
                ),
            ):
                # 第一次打开数据库，启动并暂停。
                with SqliteSaver.from_conn_string(
                    str(checkpoint_path)
                ) as saver:
                    first_workflow = research_papers.build_workflow(
                        saver,
                        device=None,
                    )

                    result = first_workflow.invoke(
                        {"question": "比较两篇论文"},
                        config=config,
                    )

                    self.assertIn("__interrupt__", result)

                # 此时第一个SQLite连接已经关闭。
                # main会重新创建保存器和工作流，再恢复原任务。
                output = io.StringIO()

                with redirect_stdout(output):
                    exit_code = research_papers.main([
                        "resume",
                        thread_id,
                        "--cancel",
                    ])

                self.assertEqual(exit_code, 0)
                self.assertIn("已取消本次研究", output.getvalue())

                # 恢复确认节点，不应再次查询候选列表。
                list_tool.invoke.assert_called_once_with({})
                search_tool.invoke.assert_not_called()
                model.invoke.assert_not_called()

                # 第三次打开，确认结束状态也被持久化。
                with SqliteSaver.from_conn_string(
                    str(checkpoint_path)
                ) as saver:
                    workflow = research_papers.build_workflow(
                        saver,
                        device=None,
                    )
                    snapshot = workflow.get_state(config)

                    self.assertEqual(snapshot.next, ())
                    self.assertFalse(snapshot.values["approved"])


if __name__ == "__main__":
    unittest.main()