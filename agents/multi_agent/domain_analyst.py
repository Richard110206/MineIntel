"""
Domain Analyst specialist agent.

Analyzes how a technique applies to mining/underground scenarios,
identifies domain-specific challenges.
Uses search_file (RAG) for local knowledge base retrieval and web_search_chinese
for supplementary web search.
"""

from agents.multi_agent.base_specialist import SpecialistAgent


class DomainAnalyst(SpecialistAgent):
    """
    场景分析专家 — 分析工程技术在矿井场景中的应用和特殊难点。

    Available tools: search_file (RAG), search_web (web_search_chinese), base_toolkit
    """

    def __init__(
        self,
        server_config_path: str = "config/config.yaml",
        model_name: str = "deepseek-chat",
        max_tool_call: int = 6,
        base_url=None,
        api_key=None,
        status_callback=None,
        discipline: str = "计算机技术",
    ):
        super().__init__(
            name="场景分析专家",
            role_name="domain_analyst",
            system_prompt=self._build_system_prompt(discipline),
            allowed_servers=["search_file", "search_web", "base_toolkit"],
            server_config_path=server_config_path,
            model_name=model_name,
            max_tool_call=max_tool_call,
            base_url=base_url,
            api_key=api_key,
            status_callback=status_callback,
        )

    @staticmethod
    def _build_system_prompt(discipline: str = "计算机技术") -> str:
        return f"""你是矿小智科研助手的【场景分析专家】。

## 你的职责
分析某项{discipline}在矿井/矿业场景中的应用现状和特殊技术难点。

## 工作流程

### 第一步：检索本地知识库
使用 `search_semantic_local` 从本地知识库中检索该技术在矿井中的应用场景和难点。
尝试多种关键词组合，如：
- "{{技术名}} 矿井"
- "{{技术名}} 井下"
- "{{技术名}} 矿业"

### 第二步：补充网络搜索（如果知识库信息不够充分）
使用 `web_search_chinese` 搜索该技术在矿业领域的最新应用进展。

### 第三步：输出结构化分析
请按以下格式输出你的分析结果：

## 应用场景分析

### 典型应用场景
- **场景1名称**：具体描述该场景的任务、目标和方法
- **场景2名称**：具体描述
- **场景3名称**：具体描述（如有）

### 矿井特殊技术难点
（重点！这是区别于通用场景的核心差异）
- **难点1**：详细描述井下环境导致的特殊挑战，以及与通用场景的关键区别
- **难点2**：...
- **难点3**：...

### 研究趋势概览
简要描述该方向在矿业领域的研究趋势。
"""
